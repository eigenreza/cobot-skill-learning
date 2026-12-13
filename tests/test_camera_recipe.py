import json

import torch
from torch import nn

from cobot import camera_training
from cobot.camera_recipe import ReferenceImageEncoder, SpatialKeypoints, paired_crops


def test_crop_preserves_temporal_alignment_and_center_coordinates():
    row = torch.arange(96)[:, None].expand(96, 96)
    column = torch.arange(96)[None, :].expand(96, 96)
    frame = torch.stack([row, column, row + column], -1)
    pairs = frame[None, None].expand(5, 2, -1, -1, -1).clone()
    for random in [False, True]:
        crop = paired_crops(pairs, random=random)
        assert crop.shape == (5, 2, 84, 84, 3)
        torch.testing.assert_close(crop[:, 0], crop[:, 1], rtol=0, atol=0)
        torch.testing.assert_close(crop[:, 0, 1:, :, 0] - crop[:, 0, :-1, :, 0], torch.ones(5, 83, 84, dtype=torch.int64))
        if not random:
            assert crop[0, 0, 0, 0].tolist() == [6, 6, 12]


def test_spatial_expectation_matches_known_peak_and_uniform_map():
    pool = SpatialKeypoints(channels=1, keypoints=1)
    with torch.no_grad():
        pool.projection.weight.fill_(1)
        pool.projection.bias.zero_()
    uniform = torch.zeros(1, 1, 3, 3)
    torch.testing.assert_close(pool(uniform), torch.zeros(1, 1, 2), atol=1e-7, rtol=0)
    peak = uniform.clone()
    peak[0, 0, 0, 2] = 100
    torch.testing.assert_close(pool(peak), torch.tensor([[[1., -1.]]]), atol=1e-7, rtol=0)


def test_encoder_has_groupnorm_and_ignores_privileged_state():
    torch.set_num_threads(1)
    encoder = ReferenceImageEncoder().eval()
    assert any(isinstance(m, nn.GroupNorm) for m in encoder.modules())
    assert not any(isinstance(m, nn.BatchNorm2d) for m in encoder.modules())
    images = torch.randint(256, (2, 96, 96, 3), dtype=torch.uint8)
    state = torch.randn(2, 28)
    changed = state.clone()
    changed[:, :11] += 1000
    with torch.no_grad():
        original = encoder(images, state)
        alternate = encoder(images, changed)
    assert original.shape == (2, 81)
    torch.testing.assert_close(original, alternate, rtol=0, atol=0)
    encoder.train()
    encoder(images, state).square().mean().backward()
    assert encoder.backbone[0].weight.grad is not None
    assert encoder.backbone[0].weight.grad.abs().sum() > 0


def test_camera_checkpoint_resume_matches_uninterrupted(tmp_path, monkeypatch):
    class TinyEncoder(nn.Module):
        output_dim = 18
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 1)
            self.register_buffer("state_mean", torch.zeros(17))
            self.register_buffer("state_scale", torch.ones(17))
        def forward(self, images, state):
            visual = self.linear(images.float().mean((1, 2)) / 255)
            return torch.cat([visual, (state[:, 11:] - self.state_mean) / self.state_scale], -1)
    torch.manual_seed(72)
    images = torch.randint(256, (7, 96, 96, 3), dtype=torch.uint8)
    states, actions = torch.randn(7, 28), torch.randn(7, 8, 3)
    monkeypatch.setattr(camera_training, "ReferenceImageEncoder", TinyEncoder)
    monkeypatch.setattr(camera_training, "image_training_data", lambda *args: (images, states, actions, torch.arange(7).sub(1).clamp_min(0)))
    settings = {"count": 200, "batch_size": 4, "epochs": 3, "checkpoint_epochs": [1, 2, 3],
                "learning_rate": .0001, "warmup_steps": 2, "checkpoint_steps": 1}
    config = tmp_path / "settings.json"
    config.write_text(json.dumps(settings))
    (tmp_path / "manifest.json").write_text("{}")
    train = camera_training.train_camera
    train(tmp_path / "full", config, device="cpu", max_steps=5, root=tmp_path)
    train(tmp_path / "resume", config, device="cpu", max_steps=3, root=tmp_path)
    train(tmp_path / "resume", config, device="cpu", max_steps=5, root=tmp_path)
    a = torch.load(tmp_path / "full/last.pt", weights_only=False)
    b = torch.load(tmp_path / "resume/last.pt", weights_only=False)
    assert a["losses"] == b["losses"]
    for key in ["weights", "training_weights", "vision_weights", "training_vision_weights"]:
        for name in a[key]:
            torch.testing.assert_close(a[key][name], b[key][name], atol=0, rtol=0)
    torch.testing.assert_close(a["torch_rng"], b["torch_rng"], rtol=0, atol=0)
