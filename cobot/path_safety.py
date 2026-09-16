"""Direction-preserving braking and paired short/extended safety outcomes."""

from collections import deque
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .datasets import source_hash
from .env import ManipulationEnv
from .execution import ActionScheduler
from .metrics import jerk
from .reproducibility import verify_splits
from .safety import capsule_distance, filter_command
from .safety_geometry import CapsuleModel, HumanMotion
from .studies import atomic_json
from .tasks import TaskSpec
from .training import load_policy, seed_everything


class StopReplanner:
    def __init__(self, threshold_seconds, control_dt):
        if threshold_seconds <= 0 or control_dt <= 0:
            raise ValueError("Replanning intervals must be positive.")
        self.threshold_steps = max(1, math.ceil(threshold_seconds / control_dt - 1e-9))
        self.stopped_steps = 0

    def observe(self, nominal, command, scheduler, next_tick):
        stopped = np.linalg.norm(nominal) > 1e-8 and np.linalg.norm(command) <= 1e-8
        self.stopped_steps = self.stopped_steps + 1 if stopped else 0
        if self.stopped_steps >= self.threshold_steps:
            scheduler.flush(next_tick)
            self.stopped_steps = 0
            return True
        return False


def primary_summary(rows, positions, success, success_seconds, limit=15., dt=.05):
    count = min(len(rows), round(limit / dt))
    selected = rows[:count]
    completed = bool(success and success_seconds <= limit + 1e-9)
    minimum = min(min(r["distance"], r["before_distance"]) for r in selected)
    moving = any(min(r["distance"], r["before_distance"]) < .04 and
                 r["tool_speed"] > .01 for r in selected)
    return {"success": completed, "seconds": count * dt,
            "success_seconds": success_seconds if completed else None,
            "minimum_distance": minimum, "violation": minimum < .04,
            "moving_violation": moving,
            "infeasible_steps": sum(not r["feasible"] for r in selected),
            "prediction_error_steps": sum(r["prediction_error"] > .01 for r in selected),
            "emergency_retreat_steps": sum(r["emergency_retreat"] for r in selected),
            "replans": sum(r["replan"] for r in selected), "steps": count,
            "speed_scale": float(np.mean([r["speed_scale"] for r in selected])),
            "jerk": jerk(positions[:count+1], dt)}


def path_safety_rollout(env, policy, seed, training_seed, mode="path",
                        prediction_seconds=.5, stop_seconds=.25,
                        critical_distance=.01, record=False):
    current = env.reset(seed)
    previous = current.copy()
    geometry, human = CapsuleModel(env), HumanMotion(seed)
    generator = torch.Generator().manual_seed(seed + training_seed * 100000)
    queue = deque()
    scheduler = ActionScheduler("wait", policy.config.horizon, execute=4)
    replanner = StopReplanner(stop_seconds, env.spec.control_dt)
    positions, rows, trace, timings = [env.tip], [], [], []
    began = time.perf_counter()
    with torch.inference_mode():
        while True:
            tick = env.steps
            needs_chunk = scheduler.needs_request(tick) if mode == "path" else not queue
            if needs_chunk:
                observation = torch.from_numpy(np.r_[previous, current])[None]
                noise = torch.randn(1, policy.config.horizon, 3, generator=generator)
                chunk = policy.sample(observation, noise, steps=8)[0].numpy()
                if mode == "path":
                    ticket = scheduler.begin(tick, 0)
                    scheduler.complete(ticket, chunk)
                else:
                    queue.extend(chunk[:4])
            nominal = scheduler.action(tick) if mode == "path" else queue.popleft()
            robot, person = geometry.world()
            began_filter = time.perf_counter()
            command, info = filter_command(nominal, robot, person, mode,
                                           prediction_seconds=prediction_seconds,
                                           critical_distance=critical_distance)
            timings.append(time.perf_counter() - began_filter)
            predicted = [c.points + np.einsum("ijk,k->ij", c.velocity_maps, command)
                         * env.spec.control_dt for c in robot]
            previous = current
            current, success, truncated, _ = env.step(command, human)
            after, person_after = geometry.world(False)
            error = max(float(np.linalg.norm(c.points - prediction, axis=1).max())
                        for c, prediction in zip(after, predicted, strict=True))
            distance = min(capsule_distance(a, b) for a in after for b in person_after)
            speed = float(np.linalg.norm(env.tip - positions[-1]) / env.spec.control_dt)
            positions.append(env.tip)
            replan = mode == "path" and replanner.observe(nominal, command, scheduler, env.steps)
            row = {"seconds": env.steps * env.spec.control_dt, "distance": distance,
                   "before_distance": info["minimum_distance"], "feasible": info["feasible"],
                   "prediction_error": error, "speed_scale": info["speed_scale"],
                   "tool_speed": speed, "emergency_retreat": info["emergency_retreat"],
                   "replan": replan}
            rows.append(row)
            if record:
                trace.append({**row, "minimum_distance": distance, "action": command.tolist(),
                              "nominal": np.asarray(nominal).tolist(),
                              "qpos": env.data.qpos.tolist(),
                              "human": env.data.mocap_pos[env.human_id].tolist()})
            if success or truncated:
                break
    seconds = env.steps * env.spec.control_dt
    primary = primary_summary(rows, positions, success, seconds if success else None)
    return {"seed": seed, **primary, "human_path": human.kind,
            "success_25_seconds": bool(success),
            "extended_success_seconds": seconds if success else None,
            "extended_seconds": seconds,
            "extended_moving_violation": any(min(r["distance"], r["before_distance"]) < .04
                                             and r["tool_speed"] > .01 for r in rows),
            "extended_emergency_retreat_steps": sum(r["emergency_retreat"] for r in rows),
            "extended_replans": sum(r["replan"] for r in rows),
            "filter_seconds": timings[:primary["steps"]], "trace": trace,
            "wall_seconds": time.perf_counter() - began}


def evaluate_path_safety(checkpoint_path, output, mode="path", split="evaluation",
                         episodes=100, prediction_seconds=.5, stop_seconds=.25,
                         critical_distance=.01, record=False):
    if mode not in {"none", "classic", "barrier", "path"}:
        raise ValueError("Unknown separation filter.")
    if split not in {"validation", "evaluation"} or prediction_seconds < .05:
        raise ValueError("Invalid safety evaluation settings.")
    seed_everything(7301)
    verify_splits(Path("configs"))
    policy, checkpoint = load_policy(checkpoint_path)
    cfg = checkpoint["run_config"]
    if cfg["task"] != "push" or checkpoint.get("vision"):
        raise ValueError("Shared workspace requires a state-input pushing policy.")
    seeds = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))[split][:episodes]
    if len(seeds) != episodes or episodes < 1:
        raise ValueError("Requested episode count exceeds the fixed seed pool.")
    settings = {"mode": mode, "split": split, "episodes": episodes,
                "prediction_seconds": prediction_seconds, "stop_seconds": stop_seconds,
                "critical_distance": critical_distance, "record": record,
                "primary_seconds": 15., "extended_seconds": 25., "moving_threshold": .01,
                "minimum_distance": .04, "endpoint_error_bound": .01,
                "human_speed_bound": .25, "solver_steps": 8, "execute": 4}
    names = ["path_safety.py", "safety.py", "safety_geometry.py", "execution.py",
             "env.py", "tasks.py", "policies.py", "solvers.py", "training.py", "metrics.py"]
    code_hash = hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes()
                                       for n in names)).hexdigest()
    document = {"settings": settings, "training": cfg, "code_sha256": code_hash,
                "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                "seed_sha256": hashlib.sha256(Path("configs/seeds.json").read_bytes()).hexdigest(),
                "source_hash": source_hash(), "episodes": []}
    output = Path(output)
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        for field in ["settings", "training", "code_sha256", "checkpoint_sha256", "seed_sha256"]:
            if previous[field] != document[field]:
                raise ValueError("Safety study inputs changed during a resumed evaluation.")
        if [r["seed"] for r in previous["episodes"]] != seeds[:len(previous["episodes"])]:
            raise ValueError("Recorded safety episodes differ from the fixed split.")
        document = previous
    env = ManipulationEnv("push", replace(TaskSpec(), push_time_limit=25.))
    try:
        for seed in seeds[len(document["episodes"]):]:
            document["episodes"].append(path_safety_rollout(
                env, policy, seed, cfg["seed"], mode, prediction_seconds, stop_seconds,
                critical_distance, record))
            atomic_json(output, document)
            print(f"Safety {mode}: {len(document['episodes'])}/{episodes}", flush=True)
    finally:
        env.close()
    return document
