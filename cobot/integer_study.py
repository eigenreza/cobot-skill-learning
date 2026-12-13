"""Training-only calibration, fixed refinement and reserved-seed integer evaluation."""

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .integer_graph import FloatGraph
from .integer_runtime import IntegerPolicy
from .reproducibility import verify_splits
from .studies import atomic_json
from .training import load_policy, load_trajectories, seed_everything


def integer_code_hash():
    names = ["integer_graph.py", "integer_runtime.py", "integer_study.py", "policies.py", "solvers.py"]
    return hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in names)).hexdigest()


def calibrate_integer(checkpoint_path, output, samples=1024):
    verify_splits(Path("configs"))
    seed_everything(7301)
    policy, source = load_policy(checkpoint_path)
    cfg = source["run_config"]
    observations, _ = load_trajectories(cfg["task"], cfg["count"])
    generator = torch.Generator().manual_seed(7301)
    indices = torch.randperm(len(observations), generator=generator)[:samples]
    graph = FloatGraph(policy)
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            batch = observations[indices[start:start + 64]]
            noise = torch.randn(len(batch), policy.config.horizon, 3, generator=generator)
            graph.sample(batch, noise, steps=2)
    report = {"training": cfg, "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
              "calibration": {"samples": len(indices), "indices_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
                              "source": "training histories", "seed": 7301},
              "scales": graph.scales(), "code_sha256": integer_code_hash()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for bits in [8, 6, 4]:
        compiled = IntegerPolicy(policy, graph, bits)
        compiled.run(observations[:1].numpy(), np.zeros((1, policy.config.horizon, 3), dtype=np.float32))
        path = output / f"weights-{bits}.npz"
        metadata = compiled.save(path)
        atomic_json(output / f"weights-{bits}.json", {**report, "precision": metadata,
                    "integer_model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "refinement": False})
    atomic_json(output / "calibration.json", report)
    return report


def refine_integer(checkpoint_path, calibration_path, output, config_path="configs/integer_arithmetic.json", device="cpu", max_steps=None):
    settings = json.loads(Path(config_path).read_text())["refinement"]
    policy, source = load_policy(checkpoint_path, device)
    cfg = source["run_config"]
    seed_everything(cfg["seed"])
    teacher = copy.deepcopy(policy).eval().requires_grad_(False)
    observations, _ = load_trajectories(cfg["task"], cfg["count"])
    observations = observations.to(device)
    calibration = json.loads(Path(calibration_path).read_text())
    signature = {"settings": settings, "code_sha256": integer_code_hash(),
                 "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                 "calibration_sha256": hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest()}
    if calibration["checkpoint_sha256"] != signature["checkpoint_sha256"]:
        raise ValueError("Integer calibration belongs to another base policy.")
    graph = FloatGraph(policy, calibration["scales"], bits=4)
    optimizer = torch.optim.Adam(policy.parameters(), lr=settings["learning_rate"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    first, losses, timings = 0, [], []
    target_steps = settings["steps"] if max_steps is None else min(max_steps, settings["steps"])
    if (output / "last.pt").exists():
        saved = torch.load(output / "last.pt", map_location=device, weights_only=False)
        if saved["signature"] != signature:
            raise ValueError("Integer refinement inputs changed.")
        policy.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        first, losses, timings = saved["step"], saved["losses"], saved["timings"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    for step in range(first, target_steps):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        began = time.perf_counter()
        batch = observations[torch.randint(len(observations), (settings["batch_size"],), device=device)]
        noise = torch.randn(len(batch), policy.config.horizon, 3, device=device)
        with torch.no_grad():
            target = teacher.sample(batch, noise, steps=2)
        optimizer.zero_grad(set_to_none=True)
        prediction = graph.sample(batch, noise, steps=2)
        loss = torch.nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise ValueError("Integer refinement loss is not finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), settings["gradient_limit"])
        optimizer.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - began)
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0 or step + 1 == target_steps:
            saved = {"signature": signature, "policy_config": policy.config.to_dict(), "run_config": cfg,
                     "weights": policy.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1,
                     "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                     "losses": losses, "timings": timings}
            torch.save(saved, output / "partial.pt")
            (output / "partial.pt").replace(output / "last.pt")
            atomic_json(output / "metrics.json", {"training": cfg, "signature": signature, "steps": step + 1,
                        "loss": float(np.mean(losses[-100:])), "training_seconds": sum(timings)})
            print(f"Integer refinement: {step + 1}/{target_steps}", flush=True)
    if target_steps >= settings["steps"]:
        policy = policy.cpu().eval()
        shape = FloatGraph(policy)
        with torch.no_grad():
            shape.sample(observations[:1].cpu(), torch.zeros(1, policy.config.horizon, 3))
        # Preserve the pre-refinement activation ranges rather than recalibrating on outcomes.
        shape.maximums = {name: scale * (255 if name.endswith("probability") else 127)
                          for name, scale in calibration["scales"].items()}
        compiled = IntegerPolicy(policy, shape, 4)
        compiled.run(observations[:1].cpu().numpy(), np.zeros((1, policy.config.horizon, 3)))
        path = output / "weights-4.npz"
        metadata = compiled.save(path)
        atomic_json(output / "weights-4.json", {"training": cfg, "precision": metadata, "refinement": True,
                    "signature": signature, "checkpoint_sha256": signature["checkpoint_sha256"],
                    "integer_model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return {"steps": max(first, target_steps), "training_seconds": sum(timings)}


def evaluate_integer(model_path, metadata_path, output, split="validation", episodes=30):
    from .env import ManipulationEnv
    from .evaluation import rollout_policy
    verify_splits(Path("configs"))
    seed_everything(7301)
    if split not in {"validation", "evaluation"}:
        raise ValueError("Integer evaluation requires a reserved split.")
    metadata = json.loads(Path(metadata_path).read_text())
    model_hash = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    if metadata["integer_model_sha256"] != model_hash:
        raise ValueError("Packed integer model changed.")
    policy = IntegerPolicy.load(model_path)
    seeds = json.loads(Path("configs/seeds.json").read_text())[split][:episodes]
    if len(seeds) != episodes or episodes < 1:
        raise ValueError("Requested count exceeds the reserved split.")
    settings = {"split": split, "episodes": episodes, "weight_bits": policy.bits, "activation_bits": 8,
                "steps": 2 if policy.config.family == "flow" else 8, "execute": 4,
                "refinement": metadata["refinement"]}
    names = ["env.py", "tasks.py", "evaluation.py", "metrics.py"]
    document = {"training": metadata["training"], "settings": settings, "integer_model_sha256": model_hash,
                "checkpoint_sha256": metadata["checkpoint_sha256"], "precision": metadata["precision"],
                "code_sha256": hashlib.sha256(integer_code_hash().encode() + b"".join(Path(__file__).with_name(n).read_bytes() for n in names)).hexdigest(),
                "episodes": []}
    output = Path(output)
    if output.exists():
        old = json.loads(output.read_text())
        if any(old[key] != value for key, value in document.items() if key != "episodes"):
            raise ValueError("Integer evaluation inputs changed.")
        if [row["seed"] for row in old["episodes"]] != seeds[:len(old["episodes"])]:
            raise ValueError("Integer records differ from the reserved split.")
        document = old
    env = ManipulationEnv(metadata["training"]["task"])
    try:
        for seed in seeds[len(document["episodes"]):]:
            document["episodes"].append(rollout_policy(env, policy, seed, metadata["training"]["seed"], steps=settings["steps"]))
            atomic_json(output, document)
            print(f"Integer evaluation: {len(document['episodes'])}/{episodes}", flush=True)
    finally:
        env.close()
    return document
