"""Export the bounded noise actor independently from the frozen generator."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .export import clean_model, session
from .noise_practice import NoiseSteeredPolicy, load_noise_practiced
from .reporting import write_json
from .training import load_trajectories, seed_everything


class NoiseActorExport(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.actor = policy.actor
        self.register_buffer("mean", policy.base.observation_mean.clone())
        self.register_buffer("scale", policy.base.observation_scale.clone())
        self.bound = policy.bound
        self.horizon = policy.config.horizon

    def forward(self, observation):
        normalized = ((observation - self.mean) / self.scale).clamp(-10, 10)
        return (self.bound * self.actor.mean_action(normalized)).reshape(-1, self.horizon, 3)


def export_noise_actor(checkpoint, output):
    seed_everything(7301)
    policy, source = load_noise_practiced(checkpoint)
    if not isinstance(policy, NoiseSteeredPolicy):
        raise ValueError("The base checkpoint has no learned noise actor.")
    wrapper = NoiseActorExport(policy).cpu().eval()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, (torch.zeros(1, policy.config.observation_dim),), str(output),
                      input_names=["observation"], output_names=["noise"], opset_version=17, dynamo=False)
    clean_model(output)
    observations, _ = load_trajectories(source["run_config"]["task"], source["run_config"]["count"])
    generator = torch.Generator().manual_seed(7301)
    chosen = torch.randperm(len(observations), generator=generator)[:64]
    engine = session(output)
    errors = []
    with torch.inference_mode():
        for index in chosen:
            sample = observations[index:index + 1]
            expected = wrapper(sample).numpy()
            actual = engine.run(None, {"observation": sample.numpy()})[0]
            errors.append(float(np.abs(actual - expected).max()))
            if np.abs(actual).max() > policy.bound + 1e-6:
                raise ValueError("Exported noise actor exceeded its action bound.")
    if max(errors) > 2e-5:
        raise ValueError("Noise actor export exceeded its parity tolerance.")
    report = {"training": source["run_config"], "practice_episodes": len(source["practice_episodes"]),
              "practice_method": "noise-space SAC", "noise_bound": policy.bound,
              "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
              "base_checkpoint_sha256": source["signature"]["base_sha256"],
              "checked_inputs": len(errors), "max_absolute_error": max(errors), "opset": 17,
              "bytes": output.stat().st_size, "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    write_json(output.with_suffix(".json"), report)
    return report
