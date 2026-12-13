"""Expert corrections at states reached under perturbed commands."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .datasets import nested_subsets, source_hash
from .env import ManipulationEnv
from .experts import ScriptedExpert
from .reproducibility import verify_splits
from .studies import atomic_json


def rollout_noisy_expert(env, seed, noise_std):
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Command noise must be finite and nonnegative.")
    observation = env.reset(seed)
    expert = ScriptedExpert(env, seed)
    rng = np.random.default_rng(seed + 1700000)
    observations, labels, applied, positions = [], [], [], []
    began = time.perf_counter()
    peak_force = 0.0
    while True:
        intended = expert.action()
        command = np.clip(intended + rng.normal(0, noise_std, 3), -1, 1)
        observations.append(observation.copy())
        labels.append(intended.copy())
        applied.append(command.copy())
        positions.append(env.tip.copy())
        observation, success, truncated, info = env.step(command)
        peak_force = max(peak_force, info["peak_contact_force"])
        if success or truncated:
            break
    return {"seed": seed, "success": success, "steps": env.steps, "side": expert.side,
            "seconds": env.steps * env.spec.control_dt,
            "wall_seconds": time.perf_counter() - began, "peak_contact_force": peak_force,
            "final_position": env.object_position.tolist(), "final_yaw": env.object_yaw,
            "goal": env.goal.tolist(), "observations": np.asarray(observations),
            "actions": np.asarray(labels), "applied_actions": np.asarray(applied),
            "positions": np.asarray(positions)}


def generate_noisy_experts(noise_std, count=200, root=Path("data/noisy")):
    verify_splits(Path("configs"))
    if count < 1 or not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Invalid trajectory count or command noise.")
    seeds_path = Path("configs/seeds.json")
    seeds = json.loads(seeds_path.read_text())["data"]
    folder = Path(root) / "push"
    folder.mkdir(parents=True, exist_ok=True)
    code = ["noisy_experts.py", "experts.py", "env.py", "tasks.py"]
    signature = {"command_noise_std": noise_std, "task": "push", "split": "data",
                 "noise": "independent isotropic Gaussian at each control interval, clipped command",
                 "labels": "expert command before added noise",
                 "seed_file_sha256": hashlib.sha256(seeds_path.read_bytes()).hexdigest(),
                 "code_sha256": hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in code)).hexdigest()}
    state_path = folder / "attempts.json"
    state = {"signature": signature, "attempts": []}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["signature"] != signature:
            raise ValueError("Noisy trajectory inputs changed.")
        if [row["seed"] for row in state["attempts"]] != seeds[:len(state["attempts"])]:
            raise ValueError("Trajectory attempts differ from the training split.")
    successful = [row["seed"] for row in state["attempts"] if row["success"]]
    for row in state["attempts"]:
        if row["success"]:
            path = folder / f"episode-{row['seed']:06d}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Stored noisy trajectory changed.")
    env = ManipulationEnv("push")
    try:
        for seed in seeds[len(state["attempts"]):]:
            if len(successful) >= count:
                break
            episode = rollout_noisy_expert(env, seed, noise_std)
            arrays = {key: episode.pop(key) for key in tuple(episode)
                      if isinstance(episode[key], np.ndarray)}
            if episode["success"]:
                path = folder / f"episode-{seed:06d}.npz"
                temporary = path.with_suffix(".partial.npz")
                np.savez_compressed(temporary, **arrays)
                temporary.replace(path)
                episode["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                successful.append(seed)
            state["attempts"].append(episode)
            atomic_json(state_path, state)
            print(f"Noisy expert {noise_std}: {len(successful)}/{count}", flush=True)
    finally:
        env.close()
    if len(successful) < count:
        raise RuntimeError("Training seed pool exhausted before the requested count.")
    manifest = {"task": "push", "split": "data", "images": False, "seeds": successful,
                "subsets": nested_subsets(successful), "attempts": len(state["attempts"]),
                "successes": len(successful), "discarded": len(state["attempts"]) - len(successful),
                "source_hash": source_hash(), "noise_injection": signature,
                "episodes": {str(row["seed"]): row["sha256"] for row in state["attempts"] if row["success"]}}
    atomic_json(folder / "manifest.json", manifest)
    return manifest
