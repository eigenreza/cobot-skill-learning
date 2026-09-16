import numpy as np
import pytest

from cobot.env import ManipulationEnv
from cobot.experts import ScriptedExpert, rollout_expert


@pytest.mark.parametrize("task", ["push", "insert"])
def test_scripted_experts_succeed(task):
    env = ManipulationEnv(task)
    outcomes = [rollout_expert(env, seed, record=False)["success"] for seed in range(10)]
    env.close()
    assert sum(outcomes) >= 9


def test_expert_approach_modes_differ():
    env = ManipulationEnv("push")
    env.reset(12)
    left = ScriptedExpert(env, seed=9, side=-1)
    right = ScriptedExpert(env, seed=9, side=1)
    assert np.linalg.norm(left.action() - right.action()) > 0.2
    env.close()


def test_reset_and_actions_are_reproducible():
    env = ManipulationEnv("push")
    first = env.reset(91)
    for _ in range(5):
        env.step(np.array([0.2, -0.1, 0]))
    target = env.observe()
    assert np.array_equal(first, env.reset(91))
    for _ in range(5):
        env.step(np.array([0.2, -0.1, 0]))
    assert np.array_equal(target, env.observe())
    env.close()
