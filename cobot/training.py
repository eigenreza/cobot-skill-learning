"""Seeded minibatch training with restartable optimizer checkpoints."""

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .datasets import chunk_indices, source_hash
from .policies import Policy, PolicyConfig
from .reproducibility import verify_splits


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def load_trajectories(task, count, root=Path("data/raw"), horizon=8):
    folder = Path(root) / task
    manifest = json.loads((folder / "manifest.json").read_text())
    if len(manifest["seeds"]) < count:
        raise ValueError("Not enough trajectories.")
    observations, actions, ends = [], [], []
    total = 0
    for seed in manifest["seeds"][:count]:
        file = folder / f"episode-{seed:06d}.npz"
        if hashlib.sha256(file.read_bytes()).hexdigest() != manifest["episodes"][str(seed)]:
            raise ValueError("Trajectory hash mismatch.")
        with np.load(file) as data:
            obs = data["observations"].astype(np.float32)
            history = np.concatenate([np.concatenate([obs[:1], obs[:-1]]), obs], axis=-1)
            observations.append(history)
            actions.append(data["actions"].astype(np.float32))
            total += len(obs)
            ends.append(total)
    action = np.concatenate(actions)
    chunks = action[chunk_indices(ends, horizon)]
    return torch.from_numpy(np.concatenate(observations)), torch.from_numpy(chunks)


def load_policy(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    policy = Policy(PolicyConfig(**checkpoint["policy_config"]))
    policy.load_state_dict(checkpoint["weights"])
    return policy.to(device).eval(), checkpoint


def train(task, family, count=50, seed=401, steps=10000, device="cpu", output=None,
          root=Path("data/raw"), batch_size=128, horizon=8):
    verify_splits(Path("configs"))
    seed_everything(seed)
    target = Path(output or f"checkpoints/{task}/{family}-{count}-{seed}")
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(root) / task / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    code_hash = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes()
                                      for name in ["training.py", "policies.py", "solvers.py"])).hexdigest()
    run_source_hash = source_hash()
    vision_weights = None
    if "vision" in manifest:
        vision_path = manifest_path.parent / "encoder.pt"
        if hashlib.sha256(vision_path.read_bytes()).hexdigest() != manifest["vision"]["encoder_sha256"]:
            raise ValueError("Image encoder hash mismatch.")
        vision_weights = torch.load(vision_path, map_location="cpu", weights_only=True)
    obs, actions = load_trajectories(task, count, root, horizon)
    obs, actions = obs.to(device), actions.to(device)
    config = PolicyConfig(family=family, observation_dim=obs.shape[1], horizon=horizon)
    policy = Policy(config).to(device)
    policy.observation_mean.copy_(obs.mean(0))
    policy.observation_scale.copy_(obs.std(0).clamp_min(0.01))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0005, weight_decay=0.0001)
    averaged = copy.deepcopy(policy)
    checkpoint_path = target / "last.pt"
    first = 0
    losses, timings = [], []
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        expected = {"task": task, "family": family, "count": count, "seed": seed,
                    "batch_size": batch_size}
        if horizon != 8:
            expected["horizon"] = horizon
        if checkpoint["run_config"] != expected:
            raise ValueError("Existing checkpoint has a different configuration.")
        if checkpoint.get("data_manifest_sha256", data_hash) != data_hash:
            raise ValueError("Training data changed since the checkpoint.")
        if checkpoint.get("training_code_sha256", code_hash) != code_hash:
            raise ValueError("Training code changed since the checkpoint.")
        policy.load_state_dict(checkpoint["training_weights"])
        averaged.load_state_dict(checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu())
        first = checkpoint["step"]
        losses, timings = checkpoint["losses"], checkpoint["timings"]
    began = time.perf_counter()
    run_config = {"task": task, "family": family, "count": count,
                  "seed": seed, "batch_size": batch_size}
    if horizon != 8:
        run_config["horizon"] = horizon
    for step in range(first, steps):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        indices = torch.randint(len(obs), (batch_size,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = policy.loss(obs[indices], actions[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        with torch.no_grad():
            for average, current in zip(averaged.parameters(), policy.parameters(), strict=True):
                average.lerp_(current, 0.02 if step < 500 else 0.005)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        losses.append(float(loss.detach()))
        if (step + 1) % 500 == 0 or step + 1 == steps:
            weights = averaged.state_dict() if family in {"flow", "diffusion"} else policy.state_dict()
            checkpoint = {"policy_config": config.to_dict(), "run_config": run_config,
                          "weights": weights, "training_weights": policy.state_dict(),
                          "optimizer": optimizer.state_dict(), "step": step + 1,
                          "losses": losses, "timings": timings, "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                          "source_hash": run_source_hash, "training_code_sha256": code_hash,
                          "data_manifest_sha256": data_hash, "vision": manifest.get("vision"),
                          "vision_weights": vision_weights,
                          "optimizer_config": {"lr": 0.0005, "weight_decay": 0.0001,
                                               "gradient_limit": 10.0}}
            temporary = target / "partial.pt"
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
            summary = {"config": run_config, "policy": config.to_dict(), "steps": step + 1,
                       "loss": float(np.mean(losses[-100:])),
                       "training_seconds": float(sum(timings)),
                       "step_seconds_p50": float(np.median(timings[20:] or timings)),
                       "step_seconds_p99": float(np.quantile(timings[20:] or timings, 0.99)),
                       "parameters": sum(p.numel() for p in policy.parameters()),
                       "device": device, "hardware": torch.cuda.get_device_name() if device.startswith("cuda")
                       else "Intel Core i7-1165G7", "source_hash": checkpoint["source_hash"]}
            (target / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"{task} {family} {count} seed {seed}: step {step + 1}, loss {summary['loss']:.6f}", flush=True)
    return {"checkpoint": checkpoint_path, "wall_seconds": time.perf_counter() - began}
