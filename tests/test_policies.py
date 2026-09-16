import pytest
import torch

from cobot.policies import Policy, PolicyConfig


@pytest.mark.parametrize("family", ["bc", "act", "flow", "diffusion"])
def test_finite_loss_gradients_and_samples(family):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    model = Policy(PolicyConfig(family=family, width=64))
    observation = torch.randn(4, 56)
    actions = torch.rand(4, 8, 3) * 2 - 1
    loss = model.loss(observation, actions)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with torch.no_grad():
        sample = model.sample(observation, steps=4)
    assert sample.shape == (4, 1 if family == "bc" else 8, 3)
    assert torch.isfinite(sample).all() and sample.abs().max() <= 1


def test_identical_noise_reproduces_flow_sample():
    torch.manual_seed(5)
    model = Policy(PolicyConfig(width=64)).eval()
    observation, noise = torch.randn(2, 56), torch.randn(2, 8, 3)
    with torch.no_grad():
        first = model.sample(observation, noise, steps=8)
        second = model.sample(observation, noise, steps=8)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
