"""Camera features with robot joint measurements and no object-state inputs."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import timm
from safetensors.torch import load_file


ENCODER_ID = "timm/mobilenetv3_small_100.lamb_in1k"
ENCODER_REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"


class ImageEncoder(nn.Module):
    output_dim = 449

    def __init__(self, pretrained=False, cache=Path("data/work/vision-cache")):
        super().__init__()
        model = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False)
        if pretrained:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(ENCODER_ID, "model.safetensors", revision=ENCODER_REVISION,
                                   cache_dir=cache, token=False)
            model.load_state_dict(load_file(path), strict=True)
        self.network = nn.Sequential(model.conv_stem, model.bn1, *list(model.blocks[:4]),
                                     nn.AvgPool2d(2), nn.Flatten())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("scale", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, images, state):
        images = images.permute(0, 3, 1, 2).float() / 255
        features = self.network((images-self.mean)/self.scale)
        return torch.cat([features, state[:, 11:28].to(features.dtype)], -1)


def prepare_features(count=200, device="cuda", root=Path("data/raw/push"),
                     destination=Path("data/work/vision/push")):
    from .training import seed_everything
    seed_everything(7301)
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    encoder = ImageEncoder(pretrained=True).to(device).eval()
    encoder_path = destination / "encoder.pt"
    if not encoder_path.exists():
        torch.save(encoder.cpu().state_dict(), encoder_path)
        encoder.to(device)
    else:
        encoder.load_state_dict(torch.load(encoder_path, weights_only=True, map_location=device))
    manifest = {"task": "push", "seeds": [], "episodes": {}, "vision": {
        "id": ENCODER_ID, "revision": ENCODER_REVISION, "license": "Apache-2.0",
        "encoder_sha256": hashlib.sha256(encoder_path.read_bytes()).hexdigest(),
        "image_size": 96, "proprioception_indices": list(range(11, 28))},
        "source_manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()}
    began = time.perf_counter()
    for seed in source["seeds"][:count]:
        original = root / f"episode-{seed:06d}.npz"
        path = destination / original.name
        if hashlib.sha256(original.read_bytes()).hexdigest() != source["episodes"][str(seed)]:
            raise ValueError("Image trajectory hash mismatch.")
        if not path.exists():
            with np.load(original) as data:
                state, images, actions = data["observations"], data["images"], data["actions"]
                features = []
                with torch.inference_mode():
                    for start in range(0, len(state), 64):
                        values = encoder(torch.from_numpy(images[start:start+64]).to(device),
                                         torch.from_numpy(state[start:start+64]).to(device))
                        features.append(values.cpu().numpy())
                np.savez_compressed(path, observations=np.concatenate(features), actions=actions)
        manifest["seeds"].append(seed)
        manifest["episodes"][str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        print(f"Image features: {len(manifest['seeds'])}/{count}", flush=True)
    result = {"episodes": count, "wall_seconds": time.perf_counter()-began,
              "device": device, "encoder": manifest["vision"]}
    return result
