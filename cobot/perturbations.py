"""Fixed one-factor changes to the pushing environment."""

from collections import deque
import math
import mujoco
import numpy as np
from .env import ManipulationEnv


class PerturbedEnv(ManipulationEnv):
    def __init__(self, task="push", perturbation=None):
        self.perturbation = perturbation or {}
        self.sensor_rng = np.random.default_rng(0)
        self.delayed = deque()
        super().__init__(task)
        if task != "push" and self.perturbation:
            raise ValueError("The perturbation study uses the pushing task.")
        self.delay_ticks = math.ceil(self.perturbation.get("actuator_delay_ms", 0) / 50)
        object_id = self.model.body("object").id if task == "push" else None
        if object_id is not None:
            geometries = np.flatnonzero(self.model.geom_bodyid == object_id)
            mass = self.perturbation.get("mass_multiplier", 1.)
            self.model.body_mass[object_id] *= mass
            self.model.body_inertia[object_id] *= mass
            size = self.perturbation.get("size_multiplier", 1.)
            self.model.geom_size[geometries] *= size
            self.model.geom_pos[geometries] *= size
            self.model.body_inertia[object_id] *= size**2
            self.model.geom_friction[:, 0] *= self.perturbation.get("friction_multiplier", 1.)
            self.model.cam_pos[self.model.camera("overview").id, 0] += self.perturbation.get("camera_shift_m", 0.)
            mujoco.mj_setConst(self.model, self.data)
        self.reset(0)

    def reset(self, seed=0):
        self.sensor_rng = np.random.default_rng(seed + 800000)
        self.delayed = deque(np.zeros(3) for _ in range(getattr(self, "delay_ticks", 0)))
        return super().reset(seed)

    def observe(self):
        observation = super().observe()
        strength = self.perturbation.get("state_noise_std_m", 0.)
        if strength:
            observation[:9] += self.sensor_rng.normal(0, strength, 9).astype(np.float32)
        return observation

    def step(self, action, human_motion=None):
        self.delayed.append(np.asarray(action).copy())
        return super().step(self.delayed.popleft(), human_motion)
