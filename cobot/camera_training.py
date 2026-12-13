"""Restartable end-to-end training and evaluation of camera-conditioned Flow."""

from collections import deque
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .camera_recipe import ReferenceImageEncoder, ema_decay, learning_rate_factor, paired_crops
from .metrics import jerk
from .policies import Policy, PolicyConfig
from .reproducibility import verify_splits
from .studies import atomic_json
from .training import seed_everything
from .vision_training import image_training_data


def recipe_code_hash():
    names = ["camera_recipe.py", "camera_training.py", "vision_training.py", "policies.py", "solvers.py"]
    return hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in names)).hexdigest()


def train_camera(output, config_path, seed=401, device="cuda", max_steps=None, root=Path("data/raw/push")):
    verify_splits(Path("configs"))
    settings = json.loads(Path(config_path).read_text())
    seed_everything(seed)
    images, states, actions, previous = image_training_data(settings["count"], Path(root))
    batch_size = settings["batch_size"]
    steps_per_epoch = math.ceil(len(images) / batch_size)
    total_steps = steps_per_epoch * settings["epochs"]
    target_steps = min(total_steps, max_steps) if max_steps is not None else total_steps
    milestones = {epoch * steps_per_epoch for epoch in settings["checkpoint_epochs"]}
    signature = {"settings": settings, "seed": seed, "code_sha256": recipe_code_hash(),
                 "data_sha256": hashlib.sha256((Path(root) / "manifest.json").read_bytes()).hexdigest(),
                 "frames": len(images), "steps_per_epoch": steps_per_epoch,
                 "software": {"python": ".".join(platform.python_version_tuple()[:2]), "torch": str(torch.__version__)}}
    encoder = ReferenceImageEncoder().to(device).train()
    encoder.state_mean.copy_(states[:, 11:28].mean(0).to(device))
    encoder.state_scale.copy_(states[:, 11:28].std(0).clamp_min(.01).to(device))
    policy = Policy(PolicyConfig(family="flow", observation_dim=encoder.output_dim * 2)).to(device).train()
    parameters = list(policy.parameters()) + list(encoder.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"], betas=(.95, .999), weight_decay=1e-6)
    use_amp = bool(settings.get("mixed_precision", False) and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    average_policy, average_encoder = copy.deepcopy(policy), copy.deepcopy(encoder)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    first, losses, timings, skipped, permutation = 0, [], [], 0, torch.empty(0, dtype=torch.long)
    segments = []
    saved_path = output / "last.pt"
    if saved_path.exists():
        saved = torch.load(saved_path, map_location=device, weights_only=False)
        if saved["signature"] != signature:
            raise ValueError("Camera training inputs or software changed.")
        policy.load_state_dict(saved["training_weights"])
        encoder.load_state_dict(saved["training_vision_weights"])
        average_policy.load_state_dict(saved["weights"])
        average_encoder.load_state_dict(saved["vision_weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        skipped = saved["skipped_steps"]
        segments = saved["segments"]
        first, losses, timings = saved["step"], saved["losses"], saved["timings"]
        permutation = saved["permutation"].cpu()
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "platform": platform.system(), "device": device,
                   "hardware": torch.cuda.get_device_name() if device.startswith("cuda") else "Intel Core i7-1165G7"}
    if not segments or segments[-1]["environment"] != environment:
        segments.append({"start_step": first, "environment": environment})
    def summary(number):
        return {"signature": signature, "segments": segments, "steps": number, "epochs": number / steps_per_epoch, "skipped_steps": skipped,
                "loss": float(np.mean(losses[-100:])) if losses else None,
                "training_seconds": sum(timings), "step_seconds_p50": float(np.median(timings[20:] or timings)) if timings else None,
                "step_seconds_p90": float(np.quantile(timings[20:] or timings, .9)) if timings else None,
                "device": device, "hardware": torch.cuda.get_device_name() if device.startswith("cuda") else "Intel Core i7-1165G7",
                "parameters": sum(p.numel() for p in parameters)}
    def save(number):
        common = {"signature": signature, "segments": segments, "policy_config": policy.config.to_dict(),
                  "run_config": {"task": "push", "family": "flow", "count": settings["count"], "seed": seed},
                  "weights": average_policy.state_dict(), "vision_weights": average_encoder.state_dict(),
                  "vision": {"recipe": "resnet18-groupnorm-spatial-keypoints", "crop": 84,
                             "frames": 2, "keypoints": 32, "proprioception_indices": list(range(11, 28))},
                  "step": number, "epochs": number / steps_per_epoch}
        full = {**common, "training_weights": policy.state_dict(), "training_vision_weights": encoder.state_dict(),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "skipped_steps": skipped, "permutation": permutation,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                "losses": losses, "timings": timings}
        temporary = output / "partial.pt"
        torch.save(full, temporary)
        temporary.replace(saved_path)
        if number in milestones:
            target = output / f"epoch-{number // steps_per_epoch}.pt"
            if not target.exists():
                torch.save(common, temporary)
                temporary.replace(target)
        atomic_json(output / "metrics.json", summary(number))
    for step in range(first, target_steps):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        began = time.perf_counter()
        position = step % steps_per_epoch
        if position == 0:
            permutation = torch.randperm(len(images))
        index = permutation[position * batch_size:(position + 1) * batch_size]
        pair = torch.stack([previous[index], index], 1)
        frames = paired_crops(images[pair].to(device)).flatten(0, 1)
        rate = settings["learning_rate"] * learning_rate_factor(step, total_steps, settings["warmup_steps"])
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            features = encoder(frames, states[pair].flatten(0, 1).to(device)).reshape(len(index), -1)
            loss = policy.loss(features, actions[index].to(device))
        if not torch.isfinite(loss):
            raise ValueError("Camera loss is not finite.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 10.)
        prior_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        applied = scaler.get_scale() >= prior_scale
        skipped += int(not applied)
        with torch.no_grad():
            amount = 1 - ema_decay(step + 1) if applied else 0.
            for average, current in zip(average_policy.parameters(), policy.parameters(), strict=True):
                average.lerp_(current, amount)
            for average, current in zip(average_encoder.parameters(), encoder.parameters(), strict=True):
                average.lerp_(current, amount)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - began)
        losses.append(float(loss.detach()))
        if (step + 1) % settings["checkpoint_steps"] == 0 or step + 1 in milestones or step + 1 == target_steps:
            save(step + 1)
            print(f"Camera seed {seed}: {step + 1}/{total_steps}, loss {np.mean(losses[-100:]):.6f}", flush=True)
    report = summary(max(first, target_steps))
    atomic_json(output / "metrics.json", report)
    return report


def load_camera(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    policy = Policy(PolicyConfig(**saved["policy_config"]))
    policy.load_state_dict(saved["weights"])
    encoder = ReferenceImageEncoder()
    encoder.load_state_dict(saved["vision_weights"])
    return policy.to(device).eval(), encoder.to(device).eval(), saved


def camera_rollout(env, policy, encoder, seed, training_seed, steps=8, execute=4, record=False):
    state = env.reset(seed)
    previous_state = state.copy()
    current_frame = env.render()
    previous_frame = current_frame.copy()
    generator = torch.Generator().manual_seed(seed + training_seed * 100000)
    device = next(policy.parameters()).device
    queue = deque()
    positions, commands = [env.tip.copy()], []
    peak_force = 0.
    began = time.perf_counter()
    with torch.inference_mode():
        while True:
            if not queue:
                frames = torch.from_numpy(np.stack([previous_frame, current_frame])).to(device)
                states = torch.from_numpy(np.stack([previous_state, state])).to(device)
                history = encoder(frames, states).reshape(1, -1)
                noise = torch.randn(1, policy.config.horizon, 3, generator=generator).to(device)
                queue.extend(policy.sample(history, noise, steps=steps)[0, :execute].cpu().numpy())
            command = queue.popleft()
            previous_state = state.copy()
            previous_frame = current_frame
            state, success, truncated, info = env.step(command)
            current_frame = env.render()
            positions.append(env.tip.copy())
            peak_force = max(peak_force, info["peak_contact_force"])
            if record:
                commands.append(command.tolist())
            if success or truncated:
                break
    result = {"seed": seed, "success": success, "steps": env.steps,
              "seconds": env.steps * env.spec.control_dt,
              "success_seconds": env.steps * env.spec.control_dt if success else None,
              "jerk": jerk(positions, env.spec.control_dt), "peak_contact_force": peak_force,
              "wall_seconds": time.perf_counter() - began,
              "final_position": env.object_position.tolist(), "final_yaw": env.object_yaw}
    if record:
        result.update(positions=[p.tolist() for p in positions], actions=commands)
    return result


def evaluate_camera(checkpoint_path, output, split="validation", episodes=30, shift=0., device="cpu", record=False):
    from .perturbations import PerturbedEnv
    verify_splits(Path("configs"))
    seed_everything(7301)
    if split not in {"validation", "evaluation"}:
        raise ValueError("Camera evaluation requires a reserved split.")
    policy, encoder, source = load_camera(checkpoint_path, device)
    seeds = json.loads(Path("configs/seeds.json").read_text())[split][:episodes]
    if len(seeds) != episodes or episodes < 1:
        raise ValueError("Requested count exceeds the reserved split.")
    settings = {"split": split, "episodes": episodes, "camera_shift_m": shift,
                "steps": 8, "execute": 4, "record": record}
    document = {"training": source["run_config"], "settings": settings, "vision": source["vision"],
                "epochs": source["epochs"], "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                "code_sha256": hashlib.sha256(recipe_code_hash().encode() + b"".join(
                    Path(__file__).with_name(n).read_bytes() for n in
                    ["env.py", "tasks.py", "perturbations.py", "metrics.py"])).hexdigest(), "episodes": []}
    output = Path(output)
    if output.exists():
        old = json.loads(output.read_text())
        if any(old[key] != value for key, value in document.items() if key != "episodes"):
            raise ValueError("Camera evaluation inputs changed.")
        if [row["seed"] for row in old["episodes"]] != seeds[:len(old["episodes"])]:
            raise ValueError("Camera episodes differ from the reserved split.")
        document = old
    env = PerturbedEnv("push", {"camera_shift_m": shift})
    try:
        for seed in seeds[len(document["episodes"]):]:
            document["episodes"].append(camera_rollout(env, policy, encoder, seed, source["run_config"]["seed"], record=record))
            atomic_json(output, document)
            print(f"Camera evaluation: {len(document['episodes'])}/{episodes}", flush=True)
    finally:
        env.close()
    return document
