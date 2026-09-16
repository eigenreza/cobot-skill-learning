"""Flow guidance with an explicit derivative suitable for ONNX export."""

import torch
from torch import nn


def _field_activations(policy, observation, noisy, t):
    features = policy.features(observation)
    angles = observation.new_full((observation.shape[0], 1), t) * policy.frequencies[None]
    embedded = torch.cat([angles.sin(), angles.cos()], -1)
    z1 = policy.model[0](torch.cat([features, noisy.flatten(1), embedded], -1))
    z2 = policy.model[2](torch.nn.functional.silu(z1))
    value = policy.model[4](torch.nn.functional.silu(z2)).reshape_as(noisy)
    return value, z1, z2


def _silu_derivative(z):
    sigmoid = z.sigmoid()
    return sigmoid * (1 + z * (1 - sigmoid))


def _vjp(policy, noisy, z1, z2, cotangent):
    derivative = (cotangent.flatten(1) @ policy.model[4].weight) * _silu_derivative(z2)
    derivative = (derivative @ policy.model[2].weight) * _silu_derivative(z1)
    derivative = derivative @ policy.model[0].weight
    offset = policy.config.width
    return derivative[:, offset:offset + policy.config.horizon * 3].reshape_as(noisy)


def field_and_vjp(policy, observation, noisy, t, cotangent):
    value, z1, z2 = _field_activations(policy, observation, noisy, t)
    return value, _vjp(policy, noisy, z1, z2, cotangent)


class RealtimePolicy(nn.Module):
    def __init__(self, policy, steps=8, guidance_limit=5.0):
        super().__init__()
        if policy.config.family != "flow":
            raise ValueError("Real-time guidance requires a flow policy.")
        self.policy, self.steps, self.guidance_limit = policy, steps, guidance_limit

    def forward(self, observation, noise, previous, weights, frozen):
        state = noise
        for index in range(self.steps):
            t = index / self.steps
            velocity, z1, z2 = _field_activations(self.policy, observation, state, t)
            denoised = state + (1-t) * velocity
            error = (previous - denoised) * weights
            correction = error + (1-t) * _vjp(self.policy, state, z1, z2, error)
            strength = self.guidance_limit if index == 0 else min(
                self.guidance_limit, (t*t + (1-t)**2) / (t*(1-t)))
            state = state + (velocity + strength * correction) / self.steps
        return torch.where(frozen, previous, state).clamp(-1, 1)
