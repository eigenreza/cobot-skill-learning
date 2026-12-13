from types import SimpleNamespace

import numpy as np
import pytest

from cobot import noisy_experts
from cobot.env import ManipulationEnv
from cobot.experts import rollout_expert


def test_zero_noise_reproduces_original_expert():
    env = ManipulationEnv("push")
    try:
        original = rollout_expert(env, 12)
        noisy = noisy_experts.rollout_noisy_expert(env, 12, 0)
        for key in ["observations", "actions", "positions"]:
            np.testing.assert_array_equal(original[key], noisy[key])
        np.testing.assert_array_equal(noisy["actions"], noisy["applied_actions"])
        assert noisy["success"] == original["success"]
    finally:
        env.close()


def test_labels_are_intended_corrections_at_actual_states(monkeypatch):
    class Env:
        spec = SimpleNamespace(control_dt=.05)
        goal = np.zeros(3)
        object_yaw = 0.
        def reset(self, seed):
            self.steps = 0
            self.tip = self.object_position = np.zeros(3)
            return self.tip.copy()
        def step(self, command):
            self.tip = self.object_position = self.tip + command
            self.steps += 1
            return self.tip.copy(), False, self.steps == 5, {"peak_contact_force": 0.}
    class Expert:
        def __init__(self, env, seed):
            self.env, self.side = env, 1
        def action(self):
            return np.clip(-self.env.tip, -1, 1)
    monkeypatch.setattr(noisy_experts, "ScriptedExpert", Expert)
    first = noisy_experts.rollout_noisy_expert(Env(), 17, .3)
    second = noisy_experts.rollout_noisy_expert(Env(), 17, .3)
    np.testing.assert_array_equal(first["actions"], np.clip(-first["observations"], -1, 1))
    np.testing.assert_allclose(np.diff(first["observations"], axis=0), first["applied_actions"][:-1])
    assert np.any(first["actions"] != first["applied_actions"])
    assert np.max(np.abs(first["applied_actions"])) <= 1
    for key in ["observations", "actions", "applied_actions"]:
        np.testing.assert_array_equal(first[key], second[key])
    for invalid in [-.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            noisy_experts.rollout_noisy_expert(Env(), 17, invalid)
