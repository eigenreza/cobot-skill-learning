"""MuJoCo manipulation scenes with Cartesian position control."""

from pathlib import Path
import math
import mujoco
import numpy as np

from .tasks import TaskSpec, insertion_success, push_success

ASSETS = Path(__file__).resolve().parents[1] / "assets"
HOME = np.array([0.0, -0.55, 0.0, -2.15, 0.0, 1.6, 0.785398])
DOWN = np.diag([1.0, -1.0, -1.0])


class ManipulationEnv:
    def __init__(self, task="push", spec=None):
        if task not in {"push", "insert"}:
            raise ValueError("Unknown task.")
        self.task = task
        self.spec = spec or TaskSpec()
        self.model = mujoco.MjModel.from_xml_path(str(ASSETS / f"{task}.xml"))
        self.data = mujoco.MjData(self.model)
        self.kinematics = mujoco.MjData(self.model)
        self.tip_id = self.model.site("tip").id
        self.human_id = self.model.body("human").mocapid[0]
        self.goal_id = self.model.body("target" if task == "push" else "fixture").mocapid[0]
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros((3, self.model.nv))
        self.steps = 0
        self.rng = np.random.default_rng(0)
        self.goal = np.zeros(3)
        self.goal_yaw = 0.0
        self.last_action = np.zeros(3)
        self.renderer = None
        self.base_colors = self.model.geom_rgba.copy()
        self.base_lights = self.model.light_diffuse.copy()
        self.reset(0)

    @property
    def tip(self):
        return self.data.site_xpos[self.tip_id].copy()

    @property
    def object_position(self):
        if self.task == "push":
            return self.data.body("object").xpos.copy()
        return self.tip

    @property
    def object_yaw(self):
        if self.task != "push":
            return 0.0
        quat = self.data.body("object").xquat
        return math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]),
                          1 - 2 * (quat[2] ** 2 + quat[3] ** 2))

    def inverse_kinematics(self, target, initial=None, iterations=12):
        scratch = self.kinematics
        scratch.qpos[:] = self.data.qpos
        if initial is not None:
            scratch.qpos[:7] = initial
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)
            position_error = target - scratch.site_xpos[self.tip_id]
            rotation = scratch.site_xmat[self.tip_id].reshape(3, 3)
            rotation_error = sum(np.cross(rotation[:, i], DOWN[:, i]) for i in range(3)) / 2
            error = np.r_[position_error, rotation_error * 0.35]
            if np.linalg.norm(error) < 1e-5:
                break
            mujoco.mj_jacSite(self.model, scratch, self.jacp, self.jacr, self.tip_id)
            jac = np.vstack([self.jacp[:, :7], 0.35 * self.jacr[:, :7]])
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-5, error)
            scratch.qpos[:7] += np.clip(delta, -0.12, 0.12)
            scratch.qpos[:7] = np.clip(scratch.qpos[:7], self.model.jnt_range[:7, 0] + 0.005,
                                      self.model.jnt_range[:7, 1] - 0.005)
        return scratch.qpos[:7].copy()

    def reset(self, seed=0):
        self.rng = np.random.default_rng(seed)
        visual_rng = np.random.default_rng(seed + 900000)
        self.model.geom_rgba[:, :3] = np.clip(
            self.base_colors[:, :3] * visual_rng.uniform(0.90, 1.10, (self.model.ngeom, 1)), 0, 1)
        self.model.light_diffuse[:] = self.base_lights * visual_rng.uniform(0.90, 1.10)
        mujoco.mj_resetData(self.model, self.data)
        self.steps = 0
        self.last_action[:] = 0
        self.data.qpos[:7] = HOME
        self.data.qpos[7:9] = 0
        self.data.mocap_pos[self.human_id] = [0.55, 0.65, 0.15]
        if self.task == "push":
            start = np.array([0.47, 0.0, 0.017])
            start[:2] += self.rng.uniform([-0.025, -0.045], [0.025, 0.045])
            yaw = self.rng.uniform(-0.3, 0.3)
            self.data.qpos[9:12] = start
            self.data.qpos[12:16] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            self.goal = np.array([0.61, self.rng.uniform(-0.04, 0.04), 0.001])
            self.goal_yaw = 0.0
            self.data.mocap_pos[self.goal_id] = self.goal
            initial_tip = np.array([0.34, self.rng.uniform(-0.13, 0.13), 0.07])
        else:
            self.goal = np.array([self.rng.uniform(0.47, 0.57), self.rng.uniform(-0.06, 0.06), 0.05])
            self.data.mocap_pos[self.goal_id] = [*self.goal[:2], 0]
            initial_tip = self.goal + [self.rng.uniform(-0.06, 0.06), self.rng.uniform(-0.06, 0.06), 0.08]
        mujoco.mj_forward(self.model, self.data)
        self.data.qpos[:7] = self.inverse_kinematics(initial_tip, iterations=150)
        self.data.ctrl[:7] = self.data.qpos[:7]
        self.data.ctrl[7] = 0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):
            self.data.qfrc_applied[:7] = self.data.qfrc_bias[:7]
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0
        return self.observe()

    def observe(self):
        tip = self.tip
        obj = self.object_position
        yaw = self.object_yaw
        return np.r_[tip, obj, self.goal, np.cos(yaw), np.sin(yaw),
                     self.data.qpos[:7], self.data.qvel[:7], self.last_action].astype(np.float32)

    def step(self, action, human_motion=None):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Action must contain three finite values.")
        action = np.clip(action, -1, 1)
        target = self.tip + action * self.spec.max_speed * self.spec.control_dt
        target = np.clip(target, [0.22, -0.28, 0.003], [0.74, 0.28, 0.40])
        self.data.ctrl[:7] = self.inverse_kinematics(target)
        self.data.ctrl[7] = 0
        peak_force = 0.0
        for substep in range(round(self.spec.control_dt / self.spec.physics_dt)):
            if human_motion is not None:
                self.data.mocap_pos[self.human_id] = human_motion.position(self.steps*self.spec.control_dt+(substep+1)*self.spec.physics_dt)
            self.data.qfrc_applied[:7] = self.data.qfrc_bias[:7]
            mujoco.mj_step(self.model, self.data)
            for contact_id in range(self.data.ncon):
                contact = self.data.contact[contact_id]
                if self.model.geom(contact.geom1).name == "tool" or self.model.geom(contact.geom2).name == "tool":
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, contact_id, force)
                    peak_force = max(peak_force, float(np.linalg.norm(force[:3])))
        self.steps += 1
        self.last_action = action
        success = self.success()
        limit = self.spec.push_time_limit if self.task == "push" else self.spec.insert_time_limit
        truncated = self.steps * self.spec.control_dt >= limit
        return self.observe(), success, truncated, {"peak_contact_force": peak_force, "tip": self.tip}

    def success(self):
        if self.task == "push":
            return push_success(self.object_position[:2], self.object_yaw,
                                self.goal[:2], self.goal_yaw, self.spec)
        axis = self.data.site_xmat[self.tip_id].reshape(3, 3)[:, 2]
        tilt = math.acos(np.clip(-axis[2], -1, 1))
        return insertion_success(self.tip, self.goal, tilt, self.spec)

    def render(self, size=96):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=size, width=size)
        self.renderer.update_scene(self.data, camera="overview")
        return self.renderer.render().copy()

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None
