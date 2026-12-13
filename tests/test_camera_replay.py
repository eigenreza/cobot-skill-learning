import copy

import numpy as np
import pytest

from cobot.camera_replay import replay_actions
from cobot.metrics import jerk
from cobot.perturbations import PerturbedEnv


@pytest.fixture
def frozen_actions():
    env = PerturbedEnv("push", {"camera_shift_m": 0.})
    try:
        env.reset(30000)
        positions, actions = [env.tip.copy()], []
        peak = 0.
        while True:
            action = np.array([.1, -.2, .05], dtype=np.float32)
            _, success, truncated, info = env.step(action)
            positions.append(env.tip.copy())
            actions.append(action.tolist())
            peak = max(peak, info["peak_contact_force"])
            if success or truncated:
                break
        seconds = env.steps * env.spec.control_dt
        return {"seed": 30000, "success": success, "steps": env.steps, "seconds": seconds,
                "success_seconds": seconds if success else None, "jerk": jerk(positions, env.spec.control_dt),
                "peak_contact_force": peak, "final_position": env.object_position.tolist(),
                "final_yaw": env.object_yaw, "positions": [p.tolist() for p in positions], "actions": actions}
    finally:
        env.close()


def test_frozen_camera_replay_matches_physics_and_rejects_a_changed_command(frozen_actions):
    env = PerturbedEnv("push", {"camera_shift_m": 0.})
    try:
        frames = []
        assert replay_actions(env, frozen_actions, lambda: frames.append(env.steps)) == frozen_actions
        assert frames == list(range(frozen_actions["steps"] + 1))
        changed = copy.deepcopy(frozen_actions)
        changed["actions"][0][0] = -.9
        with pytest.raises(ValueError, match="frozen tool path"):
            replay_actions(env, changed, lambda: None)
    finally:
        env.close()


def test_frozen_camera_replay_rejects_missing_actions_and_false_outcome(frozen_actions):
    env = PerturbedEnv("push", {"camera_shift_m": 0.})
    try:
        changed = copy.deepcopy(frozen_actions)
        changed["actions"].pop()
        with pytest.raises(ValueError, match="complete action trace"):
            replay_actions(env, changed, lambda: None)
        changed = copy.deepcopy(frozen_actions)
        changed["success"] = not changed["success"]
        with pytest.raises(ValueError, match="frozen episode outcome"):
            replay_actions(env, changed, lambda: None)
    finally:
        env.close()
