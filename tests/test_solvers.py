import math
import pytest
import torch

from cobot.solvers import integrate, sample_path


@pytest.mark.parametrize("solver", ["euler", "heun", "multistep"])
def test_constant_velocity_exact(solver):
    x = torch.tensor([[1.0, -2.0]])
    result = integrate(lambda state, t: torch.ones_like(state) * 2, x, 8, solver)
    torch.testing.assert_close(result, x + 2)


def test_heun_converges_faster_than_euler():
    def field(x, t):
        return -x
    x = torch.ones(1, 1)
    exact = math.exp(-1)
    euler_error = abs(integrate(field, x, 8, "euler").item() - exact)
    heun_error = abs(integrate(field, x, 8, "heun").item() - exact)
    assert heun_error < euler_error / 8


@pytest.mark.parametrize("family", ["flow", "diffusion"])
@pytest.mark.parametrize("steps", [1, 2, 4, 8, 16])
def test_multistep_gaussian_bridge_endpoint(family, steps):
    target = torch.tensor([[[0.2, -0.3, 0.7]]])
    noise = torch.tensor([[[0.4, 0.8, -1.0]]])
    def field(x, t):
        if family == "flow":
            return (target - x) / max(1 - t, 1e-8)
        angle = t * math.pi / 2
        return (math.cos(angle) * x - target) / max(math.sin(angle), 1e-8)
    result = sample_path(field, noise, family, steps, "multistep")
    torch.testing.assert_close(result, target, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("family", ["flow", "diffusion"])
@pytest.mark.parametrize("solver", ["euler", "heun", "multistep"])
def test_committed_prefix_is_exact(family, solver):
    noise = torch.randn(2, 8, 3)
    fixed = torch.randn_like(noise)
    mask = torch.zeros_like(noise, dtype=torch.bool)
    mask[:, :3] = True
    result = sample_path(lambda x, t: x * 0.3, noise, family, 4, solver, fixed, mask)
    torch.testing.assert_close(result[:, :3], fixed[:, :3], atol=0, rtol=0)
