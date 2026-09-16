"""Rollouts on explicit validation or frozen evaluation seeds."""

from collections import deque
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .datasets import source_hash
from .env import ManipulationEnv
from .metrics import jerk
from .reproducibility import verify_splits
from .training import load_policy, seed_everything


def rollout_policy(env, policy, seed, training_seed, steps=8, solver="euler", execute=4, record=False,
                   scheme=None, delay_ms=0, image_encoder=None):
    observation = env.reset(seed)
    def encode(state):
        if image_encoder is None:
            return state
        with torch.inference_mode():
            return image_encoder(torch.from_numpy(env.render())[None], torch.from_numpy(state)[None])[0].numpy()
    observation = encode(observation)
    previous = observation.copy()
    generator = torch.Generator(device="cpu").manual_seed(seed + training_seed * 100000)
    queue = deque()
    scheduler, realtime = None, None
    if scheme is not None:
        from .execution import ActionScheduler
        scheduler = ActionScheduler(scheme, policy.config.horizon, execute)
        if scheme == "rtc":
            from .realtime import RealtimePolicy
            realtime = RealtimePolicy(policy, steps)
    delay_ticks = int(np.ceil(delay_ms / (1000 * env.spec.control_dt)))
    positions = [env.tip]
    actions, scores = [], []
    peak_force = 0.0
    begin = time.perf_counter()
    with torch.inference_mode():
        while True:
            history = torch.from_numpy(np.r_[previous, observation]).unsqueeze(0)
            if scheduler is not None:
                scheduler.advance(env.steps)
                if scheduler.needs_request(env.steps):
                    ticket = scheduler.begin(env.steps, delay_ticks)
                    noise = torch.randn(1, policy.config.horizon, 3, generator=generator)
                    if realtime is not None:
                        chunk = realtime(history, noise,
                            torch.from_numpy(ticket.previous.astype(np.float32))[None],
                            torch.from_numpy(ticket.weights.astype(np.float32))[None],
                            torch.from_numpy(ticket.frozen)[None])[0].numpy()
                    else:
                        chunk = policy.sample(history, noise=noise, steps=steps, solver=solver)[0].numpy()
                        if len(chunk) == 1:
                            chunk = np.repeat(chunk, policy.config.horizon, axis=0)
                    scheduler.complete(ticket, chunk)
                action = scheduler.action(env.steps)
            elif not queue:
                noise = torch.randn(1, policy.config.horizon, 3, generator=generator)
                chunk = policy.sample(history, noise=noise, steps=steps, solver=solver)[0].numpy()
                queue.extend(chunk[:execute])
            if scheduler is None:
                action = queue.popleft()
            previous = observation
            observation, success, truncated, info = env.step(action)
            observation = encode(observation)
            positions.append(env.tip)
            if record:
                actions.append(action.tolist())
            peak_force = max(peak_force, info["peak_contact_force"])
            if success or truncated:
                break
    row = {"seed": seed, "success": success, "steps": env.steps,
           "seconds": env.steps * env.spec.control_dt,
           "success_seconds": env.steps * env.spec.control_dt if success else None,
           "jerk": jerk(positions, env.spec.control_dt), "peak_contact_force": peak_force,
           "wall_seconds": time.perf_counter() - begin,
           "final_position": env.object_position.tolist(), "final_yaw": env.object_yaw}
    if scheduler is not None:
        row["queue_underflows"] = scheduler.underflows
    if record:
        row |= {"positions": [p.tolist() for p in positions], "actions": actions, "scores": scores}
    return row


def evaluate(checkpoint_path, split="validation", episodes=20, steps=8, solver="euler",
             execute=4, output=None, record=False, scheme=None, delay_ms=0):
    verify_splits(Path("configs"))
    seed_everything(7301)
    policy, checkpoint = load_policy(checkpoint_path)
    config = checkpoint["run_config"]
    image_encoder = None
    if checkpoint.get("vision_weights") is not None:
        from .vision import ImageEncoder
        image_encoder = ImageEncoder().eval()
        image_encoder.load_state_dict(checkpoint["vision_weights"])
    seeds = json.loads(Path("configs/seeds.json").read_text())[split][:episodes]
    if len(seeds) != episodes:
        raise ValueError("Requested more episodes than the frozen seed pool contains.")
    output = Path(output or f"runs/{split}/{config['task']}-{config['family']}-{config['count']}-{config['seed']}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    settings = {"split": split, "episodes": episodes, "solver": solver, "steps": steps,
                "execute": execute, "record": record, "scheme": scheme, "delay_ms": delay_ms}
    evaluation_hash=hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
        ["evaluation.py","env.py","tasks.py","policies.py","solvers.py","execution.py","realtime.py","vision.py"])).hexdigest()
    result = {"training": config, "settings": settings, "evaluation_code_sha256": evaluation_hash,
              "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
              "source_hash": source_hash(), "vision": checkpoint.get("vision"), "episodes": []}
    if output.exists():
        existing = json.loads(output.read_text())
        if any(existing[k] != result[k] for k in ("training", "settings", "checkpoint_sha256", "evaluation_code_sha256")):
            raise ValueError("Existing evaluation differs from the requested run.")
        result = existing
    env = ManipulationEnv(config["task"])
    try:
        for seed in seeds[len(result["episodes"]):]:
            row = rollout_policy(env, policy, seed, config["seed"], steps, solver, execute, record, scheme, delay_ms, image_encoder)
            result["episodes"].append(row)
            temporary = output.with_suffix(".partial")
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(output)
            print(f"{config['task']} {config['family']}: {len(result['episodes'])}/{episodes}", flush=True)
    finally:
        env.close()
    return result
