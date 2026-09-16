"""Successful-rollout calibration of feature novelty and action spread."""

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


def conformal_threshold(scores, alpha=0.05):
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or not 0 < alpha < 1:
        raise ValueError("Calibration requires finite scores and a valid error level.")
    rank = math.ceil((len(values)+1)*(1-alpha))
    return float(np.sort(values)[rank-1]) if rank <= len(values) else math.inf


def action_spread(chunks):
    chunks = np.asarray(chunks, dtype=np.float64)
    return float(np.mean(np.var(chunks, axis=0)))


class FeatureDensity(nn.Module):
    def __init__(self, policy, mean, scale):
        super().__init__()
        self.policy = policy
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, observation):
        features = self.policy.features(observation)
        return ((features-self.mean)/self.scale).square().mean(-1)


class RollingMonitor:
    def __init__(self, thresholds=None, window=5, rule="both"):
        self.thresholds = np.asarray(thresholds if thresholds is not None else [math.inf, math.inf])
        if rule not in {"both", "either"}:
            raise ValueError("Unknown alarm rule.")
        self.rule = rule
        self.values = deque(maxlen=window)

    def reset(self):
        self.values.clear()

    def update(self, novelty, spread):
        self.values.append([novelty, spread])
        averaged = np.mean(self.values, axis=0)
        ratios = averaged / np.maximum(self.thresholds, 1e-12)
        return {"novelty": float(averaged[0]), "spread": float(averaged[1]),
                "score": float(min(ratios) if self.rule == "both" else max(ratios)),
                "alarm": bool(np.all(ratios > 1) if self.rule == "both" else np.any(ratios > 1)),
                "raw_novelty": float(novelty), "raw_spread": float(spread)}


def fit_density(policy, observations):
    features = []
    with torch.inference_mode():
        for batch in observations.split(1024):
            features.append(policy.features(batch))
    features = torch.cat(features)
    return FeatureDensity(policy, features.mean(0), features.std(0).clamp_min(0.05)).eval()


def monitored_rollout(env, policy, density, seed, training_seed, thresholds=None,
                      steps=8, execute=4, window=5, record=False, rule="both"):
    from .metrics import jerk
    observation = env.reset(seed)
    previous = observation.copy()
    primary = torch.Generator().manual_seed(seed+training_seed*100000)
    auxiliary = torch.Generator().manual_seed(seed+training_seed*100000+50000000)
    monitor = RollingMonitor(thresholds, window, rule)
    queue, scores, positions, actions = deque(), [], [env.tip], []
    peak_force, first_alarm = 0.0, None
    began = time.perf_counter()
    with torch.inference_mode():
        while True:
            if not queue:
                history = torch.from_numpy(np.r_[previous, observation])[None]
                base = torch.randn(1, policy.config.horizon, 3, generator=primary)
                extra = torch.randn(3, policy.config.horizon, 3, generator=auxiliary)
                noise = torch.cat([base, extra])
                chunks = policy.sample(history.repeat(4, 1), noise, steps=steps).numpy()
                queue.extend(chunks[0, :execute])
                row = monitor.update(float(density(history)[0]), action_spread(chunks))
                row["seconds"] = env.steps*env.spec.control_dt
                scores.append(row)
                if row["alarm"] and first_alarm is None:
                    first_alarm = row["seconds"]
            action = queue.popleft()
            previous = observation
            observation, success, truncated, info = env.step(action)
            positions.append(env.tip)
            if record:
                actions.append(action.tolist())
            peak_force = max(peak_force, info["peak_contact_force"])
            if success or truncated:
                break
    seconds = env.steps*env.spec.control_dt
    row = {"seed": seed, "success": success, "steps": env.steps, "seconds": seconds,
           "success_seconds": seconds if success else None, "jerk": jerk(positions, env.spec.control_dt),
           "peak_contact_force": peak_force, "alarm_seconds": first_alarm,
           "failure_seconds": None if success else seconds,
           "caught": bool(not success and first_alarm is not None and first_alarm < seconds),
           "lead_seconds": seconds-first_alarm if not success and first_alarm is not None else None,
           "false_alarm": bool(success and first_alarm is not None), "scores": scores,
           "wall_seconds": time.perf_counter()-began}
    if record:
        row |= {"positions": [p.tolist() for p in positions], "actions": actions}
    return row


def calibrate(checkpoint_path, output, episodes=200, alpha=0.05, split="calibration", window=5, rule="both", offset=0):
    from .env import ManipulationEnv
    from .reproducibility import verify_splits
    from .training import load_policy, load_trajectories, seed_everything
    verify_splits(Path("configs"))
    seed_everything(7301)
    policy, checkpoint = load_policy(checkpoint_path)
    cfg = checkpoint["run_config"]
    if policy.config.family not in {"flow", "diffusion"} or checkpoint.get("vision"):
        raise ValueError("Calibration requires a state-input generative policy.")
    obs, _ = load_trajectories(cfg["task"], cfg["count"])
    density = fit_density(policy, obs)
    seeds = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))[split][offset:offset+episodes]
    if len(seeds) != episodes or split not in {"calibration", "validation"}:
        raise ValueError("Invalid calibration split or episode count.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    code_hash = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
        ["monitoring.py", "env.py", "tasks.py", "policies.py", "solvers.py"])).hexdigest()
    data_hash = hashlib.sha256((Path("data/raw") / cfg["task"] / "manifest.json").read_bytes()).hexdigest()
    document = {"monitor_code_sha256": code_hash, "data_manifest_sha256": data_hash,
                "checkpoint_sha256": checkpoint_hash, "training": cfg, "alpha": alpha,
                "split": split, "window": window, "rule": rule, "episode_offset": offset, "samples": 4, "solver_steps": 8, "execute": 4,
                "feature_mean": density.mean.tolist(), "feature_scale": density.scale.tolist(),
                "episodes": []}
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        for name in ["monitor_code_sha256", "data_manifest_sha256", "checkpoint_sha256", "alpha", "split", "window", "rule", "episode_offset", "samples", "solver_steps", "execute"]:
            if existing[name] != document[name]:
                raise ValueError("Calibration settings changed.")
        document = existing
    env = ManipulationEnv(cfg["task"])
    try:
        for seed in seeds[len(document["episodes"]):]:
            row = monitored_rollout(env, policy, density, seed, cfg["seed"], window=window, rule=rule)
            document["episodes"].append(row)
            temporary = output.with_suffix(".partial")
            temporary.write_text(json.dumps(document, indent=2)+"\n", encoding="utf-8")
            temporary.replace(output)
            print(f"Calibration: {len(document['episodes'])}/{episodes}", flush=True)
    finally:
        env.close()
    successful = [row for row in document["episodes"] if row["success"]]
    thresholds = [conformal_threshold([max(s[field] for s in row["scores"]) for row in successful], alpha/2 if rule == "either" else alpha)
                  for field in ["novelty", "spread"]] if successful else [math.inf, math.inf]
    document["successful_episodes"] = len(successful)
    document["thresholds"] = [x if math.isfinite(x) else None for x in thresholds]
    output.write_text(json.dumps(document, indent=2)+"\n", encoding="utf-8")
    return document


def load_monitor(checkpoint_path, calibration_path):
    from .training import load_policy
    policy, source = load_policy(checkpoint_path)
    calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    if hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest() != calibration["checkpoint_sha256"]:
        raise ValueError("Monitor belongs to a different policy checkpoint.")
    density = FeatureDensity(policy, calibration["feature_mean"], calibration["feature_scale"]).eval()
    thresholds = [math.inf if x is None else x for x in calibration["thresholds"]]
    return policy, density, thresholds, source, calibration


def export_monitor(checkpoint_path, calibration_path, output):
    from .export import clean_model, session
    policy, density, thresholds, source, calibration = load_monitor(checkpoint_path, calibration_path)
    if not all(math.isfinite(x) for x in thresholds):
        raise ValueError("Too few successful calibration episodes for a finite threshold.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(density, torch.zeros(1, policy.config.observation_dim), str(output),
                      input_names=["observation"], output_names=["novelty"], opset_version=17, dynamo=False)
    clean_model(output)
    engine = session(output)
    rng = np.random.default_rng(7301)
    errors = []
    for _ in range(32):
        obs = (rng.normal(size=(1, policy.config.observation_dim))*policy.observation_scale.numpy()
               +policy.observation_mean.numpy()).astype(np.float32)
        with torch.no_grad():
            expected = density(torch.from_numpy(obs)).numpy()
        actual = engine.run(None, {"observation": obs})[0]
        errors.append(float(np.abs(actual-expected).max()))
    if max(errors)>2e-5:
        raise ValueError("Monitor export parity tolerance exceeded.")
    report = {"thresholds": thresholds, "window": calibration["window"], "samples": calibration["samples"],
              "alpha": calibration["alpha"], "rule": calibration.get("rule", "both"), "episode_offset": calibration.get("episode_offset", 0), "successful_episodes": calibration["successful_episodes"],
              "calibration_split": calibration["split"], "max_absolute_error": max(errors),
              "checked_inputs": len(errors), "checkpoint_sha256": calibration["checkpoint_sha256"],
              "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report
