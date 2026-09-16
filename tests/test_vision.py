import torch
from cobot.vision import ImageEncoder


def test_camera_input_excludes_privileged_object_and_goal_state():
    torch.manual_seed(19)
    torch.set_num_threads(1)
    encoder = ImageEncoder().eval()
    images = torch.randint(0, 256, (2, 96, 96, 3), dtype=torch.uint8)
    state = torch.randn(2, 28)
    changed = state.clone()
    changed[:, :11] += 100
    with torch.no_grad():
        first = encoder(images, state)
        second = encoder(images, changed)
    assert first.shape == (2, 449)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(first[:, -17:], state[:, 11:])


def test_camera_features_keep_network_precision_with_simulator_state():
    torch.set_num_threads(1)
    encoder = ImageEncoder().eval()
    images = torch.zeros(1, 96, 96, 3, dtype=torch.uint8)
    state = torch.zeros(1, 28, dtype=torch.float64)
    features = encoder(images, state)
    assert features.dtype == torch.float32
    features.sum().backward()
    assert any(p.grad is not None for p in encoder.parameters())


def test_fixed_pool_matches_cached_camera_features():
    values = torch.randn(2, 48, 6, 6)
    torch.testing.assert_close(torch.nn.AvgPool2d(2)(values),
                               torch.nn.AdaptiveAvgPool2d((3, 3))(values), rtol=0, atol=0)


def test_image_augmentation_preserves_temporal_pair_and_encoder_gradients():
    from cobot.vision_training import augment_pairs
    torch.manual_seed(1821)
    frames = torch.randint(0, 256, (4, 1, 96, 96, 3), dtype=torch.uint8)
    pairs = frames.expand(-1, 2, -1, -1, -1).reshape(8, 96, 96, 3)
    transformed = augment_pairs(pairs)
    assert transformed.shape == pairs.shape
    assert torch.isfinite(transformed).all()
    assert transformed.min() >= 0 and transformed.max() <= 255
    torch.testing.assert_close(transformed[::2], transformed[1::2], rtol=0, atol=0)
    encoder = ImageEncoder().eval()
    encoder(transformed, torch.zeros(8, 28)).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())
