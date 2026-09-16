import numpy as np
import torch

from cobot.execution import ActionScheduler, prefix_weights
from cobot.policies import Policy, PolicyConfig
from cobot.realtime import RealtimePolicy, field_and_vjp


def test_wait_holds_while_async_continues():
    for scheme in ["wait", "switch", "ensemble", "rtc"]:
        scheduler = ActionScheduler(scheme, horizon=8, execute=2)
        first = scheduler.begin(0, 0)
        scheduler.complete(first, np.ones((8, 3)) * 0.2)
        np.testing.assert_allclose(scheduler.action(0), 0.2)
        second = scheduler.begin(2, 2)
        scheduler.complete(second, np.ones((8, 3)) * 0.8)
        np.testing.assert_allclose(scheduler.action(2), 0 if scheme == "wait" else 0.2)
        action = scheduler.action(4)
        if scheme == "ensemble":
            assert np.all((action > 0.2) & (action < 0.8))
        else:
            np.testing.assert_allclose(action, 0.8)


def test_committed_actions_never_change_and_predictions_use_their_time():
    scheduler = ActionScheduler("rtc", horizon=8, execute=2)
    first = scheduler.begin(0, 0)
    old = np.arange(24).reshape(8, 3) / 30
    scheduler.complete(first, old)
    scheduler.action(0)
    ticket = scheduler.begin(2, 3)
    np.testing.assert_allclose(ticket.previous[:3], old[2:5])
    np.testing.assert_array_equal(ticket.frozen[:3], 1)
    prediction = np.ones((8, 3)) * -0.5
    scheduler.complete(ticket, prediction)
    for tick in range(2, 5):
        np.testing.assert_allclose(scheduler.action(tick), old[tick])
    np.testing.assert_allclose(scheduler.action(5), prediction[3])


def test_exhausted_queue_holds_and_counts_underflow():
    scheduler = ActionScheduler("switch", horizon=8)
    ticket = scheduler.begin(0, 12)
    scheduler.complete(ticket, np.ones((8, 3)))
    np.testing.assert_array_equal(scheduler.action(12), 0)
    assert scheduler.underflows == 1


def test_prefix_weights_have_hard_and_decaying_regions():
    weights = prefix_weights(8, delay=2, overlap=6)
    np.testing.assert_array_equal(weights[:2], 1)
    assert np.all(np.diff(weights[1:7]) < 0)
    np.testing.assert_array_equal(weights[6:], 0)


def test_mlp_vector_jacobian_product_matches_autograd():
    torch.manual_seed(17)
    policy = Policy(PolicyConfig(family="flow", width=32))
    observation = torch.randn(2, 56)
    noisy = torch.randn(2, 8, 3, requires_grad=True)
    cotangent = torch.randn_like(noisy)
    prediction = policy(observation, noisy, torch.full((2,), 0.3))
    expected = torch.autograd.grad(prediction, noisy, cotangent)[0]
    actual, derivative = field_and_vjp(policy, observation, noisy.detach(), 0.3, cotangent)
    torch.testing.assert_close(actual, prediction)
    torch.testing.assert_close(derivative, expected, atol=1e-7, rtol=1e-5)


def test_realtime_guidance_matches_autograd_and_freezes_prefix():
    torch.manual_seed(19)
    policy = Policy(PolicyConfig(family="flow", width=32))
    obs, noise, previous = torch.randn(1, 56), torch.randn(1, 8, 3), torch.randn(1, 8, 3).clamp(-1, 1)
    weights = torch.tensor(prefix_weights(8, 2, 6), dtype=torch.float32)[None, :, None]
    frozen = (torch.arange(8) < 2)[None, :, None]
    actual = RealtimePolicy(policy, steps=8)(obs, noise, previous, weights, frozen)
    x = noise.clone()
    for i in range(8):
        t = i / 8
        x = x.detach().requires_grad_(True)
        v = policy(obs, x, torch.full((1,), t))
        denoised = x + (1-t) * v
        error = ((previous-denoised)*weights).detach()
        correction = torch.autograd.grad(denoised, x, error)[0]
        strength = 5 if t == 0 else min(5, (t*t+(1-t)**2)/(t*(1-t)))
        x = x + (v + strength*correction)/8
    expected = torch.where(frozen, previous, x).clamp(-1, 1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(actual[:, :2], previous[:, :2])
