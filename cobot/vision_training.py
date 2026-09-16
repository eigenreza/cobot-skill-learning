"""Matched image-policy updates with a frozen or trainable camera encoder."""

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .datasets import chunk_indices, source_hash
from .training import load_policy, seed_everything
from .vision import ImageEncoder


def image_training_data(count, root=Path("data/raw/push")):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    images, states, actions, previous, ends = [], [], [], [], []
    total = 0
    for seed in manifest["seeds"][:count]:
        path = root/f"episode-{seed:06d}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["episodes"][str(seed)]:
            raise ValueError("Image trajectory hash mismatch.")
        with np.load(path) as data:
            n = len(data["actions"])
            images.append(data["images"])
            states.append(data["observations"].astype(np.float32))
            actions.append(data["actions"].astype(np.float32))
            previous.extend([total]+list(range(total, total+n-1)))
            total += n
            ends.append(total)
    return (torch.from_numpy(np.concatenate(images)), torch.from_numpy(np.concatenate(states)),
            torch.from_numpy(np.concatenate(actions)[chunk_indices(ends, 8)]),
            torch.tensor(previous))


def augment_pairs(images, translation=2, brightness=.1, contrast=.1):
    """Apply the same image transform to both frames of each observation."""
    pairs = images.reshape(-1, 2, *images.shape[1:]).float()
    batch, _, height, width, _ = pairs.shape
    if translation:
        padded = torch.nn.functional.pad(pairs.flatten(0, 1).permute(0, 3, 1, 2),
                                         (translation,)*4, mode="replicate")
        padded = padded.permute(0, 2, 3, 1).reshape(batch, 2, height+2*translation, width+2*translation, 3)
        offsets = torch.randint(2*translation+1, (batch, 2), device=images.device)
        row = torch.arange(height, device=images.device)[None, None, :, None] + offsets[:, 0, None, None, None]
        column = torch.arange(width, device=images.device)[None, None, None, :] + offsets[:, 1, None, None, None]
        pairs = padded[torch.arange(batch, device=images.device)[:, None, None, None],
                       torch.arange(2, device=images.device)[None, :, None, None], row, column]
    gain = 1 + (torch.rand(batch, 1, 1, 1, 1, device=images.device)*2-1)*contrast
    offset = (torch.rand(batch, 1, 1, 1, 1, device=images.device)*2-1)*brightness*255
    return ((pairs-127.5)*gain+127.5+offset).clamp(0, 255).flatten(0, 1)


def refine_images(checkpoint_path, output, steps=2000, device="cuda", train_encoder=True,
                  batch_size=32, augmentation=False, encoder_learning_rate=.00001):
    if steps < 1:
        raise ValueError("Training steps must be positive.")
    policy, initial = load_policy(checkpoint_path, device)
    cfg = initial["run_config"]
    if cfg["task"] != "push" or not initial.get("vision"):
        raise ValueError("Image refinement requires a camera-input pushing checkpoint.")
    seed_everything(cfg["seed"])
    encoder = ImageEncoder().to(device).eval()
    encoder.load_state_dict(initial["vision_weights"])
    encoder.requires_grad_(train_encoder)
    policy.train()
    groups = [{"params": policy.parameters(), "lr": 0.0001}]
    if train_encoder:
        groups.append({"params": encoder.parameters(), "lr": encoder_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0001)
    averaged_policy, averaged_encoder = copy.deepcopy(policy), copy.deepcopy(encoder)
    images, states, actions, previous = [x.to(device) for x in image_training_data(cfg["count"])]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = {"train_encoder": train_encoder, "batch_size": batch_size,
                "policy_learning_rate": 0.0001, "encoder_learning_rate": encoder_learning_rate,
                "augmentation": {"translation_pixels": 2, "brightness": .1, "contrast": .1} if augmentation else None,
                "initial_checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    first, losses, timings = 0, [], []
    if (output/"last.pt").exists():
        saved = torch.load(output/"last.pt", map_location=device, weights_only=False)
        if saved["refinement"] != settings:
            raise ValueError("Image refinement settings changed.")
        policy.load_state_dict(saved["training_weights"])
        encoder.load_state_dict(saved["training_vision_weights"])
        averaged_policy.load_state_dict(saved["weights"])
        averaged_encoder.load_state_dict(saved["vision_weights"])
        optimizer.load_state_dict(saved["optimizer"])
        first, losses, timings = saved["refinement_step"], saved["losses"], saved["timings"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    origin = source_hash()
    for step in range(first, steps):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        began = time.perf_counter()
        index = torch.randint(len(images), (batch_size,), device=device)
        pair = torch.stack([previous[index], index], 1).flatten()
        frames = augment_pairs(images[pair]) if augmentation else images[pair]
        features = encoder(frames, states[pair]).reshape(batch_size, -1)
        optimizer.zero_grad(set_to_none=True)
        loss = policy.loss(features, actions[index])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(policy.parameters())+list(encoder.parameters()), 10.0)
        optimizer.step()
        with torch.no_grad():
            for average, current in zip(averaged_policy.parameters(), policy.parameters(), strict=True):
                average.lerp_(current, 0.02)
            for average, current in zip(averaged_encoder.parameters(), encoder.parameters(), strict=True):
                average.lerp_(current, 0.02)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        timings.append(time.perf_counter()-began)
        losses.append(float(loss.detach()))
        if (step+1)%250 == 0 or step+1 == steps:
            saved = {"policy_config": initial["policy_config"], "run_config": cfg,
                     "weights": averaged_policy.state_dict(), "training_weights": policy.state_dict(),
                     "vision_weights": averaged_encoder.state_dict(), "training_vision_weights": encoder.state_dict(),
                     "vision": initial["vision"] | {"trainable": train_encoder},
                     "refinement": settings, "refinement_step": step+1,
                     "step": initial["step"]+step+1, "optimizer": optimizer.state_dict(),
                     "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                     "losses": losses, "timings": timings, "source_hash": origin,
                     "data_manifest_sha256": initial["data_manifest_sha256"]}
            torch.save(saved, output/"partial.pt")
            (output/"partial.pt").replace(output/"last.pt")
            report = {"config": cfg, "refinement": settings, "steps": step+1,
                      "training_seconds": sum(timings), "step_seconds_p50": float(np.median(timings[20:] or timings)),
                      "loss": float(np.mean(losses[-100:])), "device": device}
            (output/"metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
            print(f"Image refinement {step+1}/{steps}: {report['loss']:.6f}", flush=True)
    report = {"config": cfg, "refinement": settings, "steps": saved["refinement_step"],
              "training_seconds": sum(timings), "step_seconds_p50": float(np.median(timings[20:] or timings)),
              "loss": float(np.mean(losses[-100:])), "device": device}
    (output/"metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report
