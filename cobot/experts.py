"""Privileged contact controllers with varied approach paths."""

import time
import numpy as np



class ScriptedExpert:
    def __init__(self, env, seed, side=None):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.side = int(self.rng.choice([-1, 1])) if side is None else side
        self.phase = 0
        self.noise = np.zeros(3)
        self.speed = self.rng.uniform(0.75, 1.0)

    def action(self):
        env = self.env
        tip = env.tip
        obj = env.object_position
        goal = env.goal
        if env.task == "insert":
            if self.phase == 0:
                target = goal + np.array([0, self.side * 0.03, 0.08])
                if np.linalg.norm(tip - target) < 0.008:
                    self.phase = 1
            elif self.phase == 1:
                target = goal + [0, 0, 0.07]
                if np.linalg.norm(tip[:2] - goal[:2]) < 0.0006:
                    self.phase = 2
            else:
                target = np.array([*goal[:2], 0.012])
        else:
            yaw = env.object_yaw
            direction = np.array([np.cos(yaw), np.sin(yaw)])
            normal = np.array([-direction[1], direction[0]])
            heading = np.clip(np.arctan2(goal[1] - obj[1], max(goal[0] - obj[0], 0.05)), -0.4, 0.4)
            if np.linalg.norm(goal[:2] - obj[:2]) < 0.028:
                heading = 0.0
            steering = yaw - heading
            if self.phase == 0:
                target = np.r_[obj[:2] - direction * 0.11 + normal * self.side * 0.09, 0.07]
                if np.linalg.norm(tip - target) < 0.015:
                    self.phase = 1
            elif self.phase == 1:
                target = np.r_[obj[:2] - direction * 0.085, 0.07]
                if np.linalg.norm(tip - target) < 0.008:
                    self.phase = 2
            elif self.phase == 2:
                target = np.r_[obj[:2] - direction * 0.085, 0.008]
                if np.linalg.norm(tip - target) < 0.004:
                    self.phase = 3
            else:
                advance = 0.024 / (1 + 15 * abs(steering))
                target = np.r_[obj[:2] - direction * (0.067 - advance)
                               + normal * np.clip(steering * 0.06, -0.014, 0.014), 0.008]
        error = target - tip
        scale = env.spec.max_speed * env.spec.control_dt
        action = error / scale
        magnitude = np.linalg.norm(action)
        if magnitude > self.speed:
            action *= self.speed / magnitude
        if env.task == "insert" and self.phase == 2:
            action[2] = max(action[2], -0.25)
        self.noise = 0.85 * self.noise + self.rng.normal(0, 0.008, 3)
        if self.phase < 2:
            action += self.noise
        return np.clip(action, -1, 1)


def rollout_expert(env, seed, record=True, images=False):
    observation = env.reset(seed)
    expert = ScriptedExpert(env, seed)
    observations, actions, positions, frames = [], [], [], []
    begin = time.perf_counter()
    success = False
    peak_force = 0.0
    while True:
        action = expert.action()
        if record:
            observations.append(observation)
            actions.append(action.copy())
            positions.append(env.tip)
            if images:
                frames.append(env.render())
        observation, success, truncated, info = env.step(action)
        peak_force = max(peak_force, info["peak_contact_force"])
        if success or truncated:
            break
    result = {"seed": seed, "success": success, "steps": env.steps,
              "side": expert.side, "seconds": env.steps * env.spec.control_dt,
              "wall_seconds": time.perf_counter() - begin, "peak_contact_force": peak_force,
              "final_position": env.object_position.tolist(), "final_yaw": env.object_yaw,
              "goal": env.goal.tolist()}
    if record:
        result |= {"observations": np.asarray(observations), "actions": np.asarray(actions),
                   "positions": np.asarray(positions)}
        if images:
            result["images"] = np.asarray(frames)
    return result
