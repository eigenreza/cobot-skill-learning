"""Spatial camera features and paired crops for an image-conditioned Flow policy."""

import torch
from torch import nn
from torchvision.models import resnet18


def paired_crops(images, size=84, random=True):
    """Use one crop offset for both temporal frames of each sample."""
    batch, frames, height, width, channels = images.shape
    if frames != 2 or channels != 3 or size > min(height, width):
        raise ValueError("Expected two RGB frames large enough for the crop.")
    if random:
        y = torch.randint(height - size + 1, (batch,), device=images.device)
        x = torch.randint(width - size + 1, (batch,), device=images.device)
    else:
        y = torch.full((batch,), (height - size) // 2, device=images.device)
        x = torch.full((batch,), (width - size) // 2, device=images.device)
    rows = y[:, None, None, None] + torch.arange(size, device=images.device)[None, None, :, None]
    columns = x[:, None, None, None] + torch.arange(size, device=images.device)[None, None, None, :]
    return images[torch.arange(batch, device=images.device)[:, None, None, None],
                  torch.arange(frames, device=images.device)[None, :, None, None], rows, columns]


class SpatialKeypoints(nn.Module):
    def __init__(self, channels=512, keypoints=32):
        super().__init__()
        self.projection = nn.Conv2d(channels, keypoints, 1)

    def forward(self, feature_map):
        values = self.projection(feature_map)
        height, width = values.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=values.device, dtype=values.dtype),
                              torch.linspace(-1, 1, width, device=values.device, dtype=values.dtype), indexing="ij")
        coordinates = torch.stack([x.flatten(), y.flatten()], dim=-1)
        return values.flatten(2).softmax(-1) @ coordinates


class ReferenceImageEncoder(nn.Module):
    output_dim = 81

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=None, norm_layer=lambda channels: nn.GroupNorm(channels // 16, channels))
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.keypoints = SpatialKeypoints()
        self.project = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
        self.register_buffer("pixel_mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("pixel_scale", torch.tensor([.229, .224, .225])[None, :, None, None])
        self.register_buffer("state_mean", torch.zeros(17))
        self.register_buffer("state_scale", torch.ones(17))

    def forward(self, images, state):
        if images.shape[1:3] == (96, 96):
            images = images[:, 6:90, 6:90]
        if images.shape[1:3] != (84, 84):
            raise ValueError("Camera input must be an 84-pixel crop or a 96-pixel frame.")
        pixels = images.permute(0, 3, 1, 2).float() / 255
        features = self.backbone((pixels - self.pixel_mean) / self.pixel_scale)
        visual = self.project(self.keypoints(features).flatten(1))
        proprioception = (state[:, 11:28] - self.state_mean) / self.state_scale
        return torch.cat([visual, proprioception], -1)


def ema_decay(step):
    return min(.9999, max(0., 1 - (1 + max(0, step - 1)) ** -.75))


def learning_rate_factor(step, total, warmup=500):
    import math
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1., (step - warmup) / max(1, total - warmup))
    return .5 * (1 + math.cos(math.pi * progress))
