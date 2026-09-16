"""Conditional lateral action diversity at a controlled approach state."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .env import ManipulationEnv
from .studies import atomic_json
from .training import load_policy, seed_everything


def lateral_choices(chunks, yaw, dt=.05, speed=.15, threshold=.002):
    chunks = np.asarray(chunks)
    normal = np.array([-np.sin(yaw), np.cos(yaw)])
    displacement = chunks[:, :, :2].sum(axis=1) * dt * speed
    lateral = displacement @ normal
    return np.where(lateral > threshold, 1, np.where(lateral < -threshold, -1, 0))


def measure_modes(checkpoint, output, steps=8, config_path="configs/mode_coverage.json"):
    seed_everything(7301)
    configuration = Path(config_path)
    settings = json.loads(configuration.read_text(encoding="utf-8"))
    policy, source = load_policy(checkpoint)
    if source["run_config"]["task"] != "push":
        raise ValueError("Lateral approach choices are defined for pushing.")
    seeds = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))[settings["split"]][:settings["episodes"]]
    document = {"training": source["run_config"], "config_sha256": hashlib.sha256(configuration.read_bytes()).hexdigest(),
                "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "steps": steps, "episodes": []}
    output = Path(output)
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in document.items() if key != "episodes"):
            raise ValueError("Action diversity settings changed.")
        document = previous
    environment = ManipulationEnv("push")
    try:
        for seed in seeds[len(document["episodes"]):]:
            environment.reset(seed)
            yaw = environment.object_yaw
            direction = np.array([np.cos(yaw), np.sin(yaw)])
            target = np.r_[environment.object_position[:2]-direction*settings["approach_behind_m"], settings["approach_height_m"]]
            environment.data.qpos[:7] = environment.inverse_kinematics(target, iterations=150)
            environment.data.qvel[:] = 0
            environment.data.ctrl[:7] = environment.data.qpos[:7]
            mujoco.mj_forward(environment.model, environment.data)
            observation = environment.observe()
            history = torch.from_numpy(np.r_[observation, observation])[None].repeat(settings["samples_per_pose"], 1)
            generator = torch.Generator().manual_seed(seed + source["run_config"]["seed"]*100000)
            noise = torch.randn(settings["samples_per_pose"], policy.config.horizon, 3, generator=generator)
            with torch.no_grad():
                chunks = policy.sample(history, noise, steps=steps).numpy()
            sides = lateral_choices(chunks, yaw, threshold=settings["lateral_threshold_m"])
            left, right, neutral = [int(np.sum(sides == value)) for value in [1, -1, 0]]
            row = {"seed": seed, "left": left, "right": right, "neutral": neutral,
                   "both_sides": bool(left and right), "minority_share": min(left, right)/len(sides),
                   "uncommitted_share": neutral/len(sides)}
            if seed == seeds[0]:
                row["commanded_paths"] = [(np.vstack([np.zeros(3), np.cumsum(chunk, axis=0)])*.0075+environment.tip).tolist() for chunk in chunks[:8]]
                row["object_position"] = environment.object_position.tolist()
                row["object_yaw"] = yaw
            document["episodes"].append(row)
            atomic_json(output, document)
    finally:
        environment.close()
    return document
