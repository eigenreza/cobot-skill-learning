"""Export capsule envelopes and cross-runtime projection examples."""

import json
from pathlib import Path
import mujoco
import numpy as np
from .env import ManipulationEnv
from .safety import separation_constraints, project_command, scale_command, filter_command
from .safety_geometry import CapsuleModel, HumanMotion


def write_safety_fixtures():
    rng = np.random.default_rng(7321)
    cases = []
    motion = []
    for task in ["push", "insert"]:
        env = ManipulationEnv(task)
        geometry = CapsuleModel(env)
        geometry_path = Path(f"web/public/assets/{task}-safety.json")
        exported = geometry.export(geometry_path)
        selection_path = Path("results/extensions/path-safety.json")
        if selection_path.exists():
            selected = json.loads(selection_path.read_text())["selection"]
            exported.update(
                path_prediction_seconds=selected["horizon"],
                path_stop_seconds=selected["stop"],
                path_critical_distance=0.01,
            )
            geometry_path.write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
        for seed in range(4):
            env.reset(seed)
            env.data.mocap_pos[env.human_id] = [0.55, 0.2, 0.15]
            mujoco.mj_forward(env.model, env.data)
            robot, human = geometry.world()
            matrix, bound, distance = separation_constraints(robot, human, 0.5, 0.04, 0.25, 0.01)
            nominal = rng.uniform(-1, 1, 3)
            command, feasible = project_command(nominal, matrix, bound)
            cases.append(
                {
                    "task": task,
                    "start": {
                        "qpos": env.data.qpos.tolist(),
                        "qvel": env.data.qvel.tolist(),
                        "ctrl": env.data.ctrl.tolist(),
                        "mocap": env.data.mocap_pos.ravel().tolist(),
                        "goal": env.goal.tolist(),
                    },
                    "robot": [
                        {
                            "points": r.points.tolist(),
                            "maps": r.velocity_maps.tolist(),
                            "radius": r.radius,
                        }
                        for r in robot
                    ],
                    "matrix": matrix.tolist(),
                    "bound": bound.tolist(),
                    "distance": distance,
                    "nominal": nominal.tolist(),
                    "command": command.tolist(),
                    "feasible": feasible,
                }
            )
        env.close()
    for seed in range(12):
        path = HumanMotion(seed)
        values = {
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in vars(path).items()
        }
        motion.append(
            {
                "parameters": values,
                "positions": [
                    {"seconds": t, "point": path.position(t).tolist()}
                    for t in np.arange(0, 15, 0.5)
                ],
            }
        )
    projections = []
    for _ in range(40):
        matrix = rng.normal(size=(12, 3))
        safe = rng.uniform(-0.7, 0.7, 3)
        bound = matrix @ safe - rng.uniform(0.02, 0.5, 12)
        nominal = rng.uniform(-1, 1, 3)
        command, feasible = project_command(nominal, matrix, bound)
        projections.append(
            {
                "matrix": matrix.tolist(),
                "bound": bound.tolist(),
                "nominal": nominal.tolist(),
                "command": command.tolist(),
                "feasible": feasible,
            }
        )
    scalar = []
    path_cases = []
    for _ in range(40):
        nominal = rng.uniform(-1, 1, 3)
        matrix = rng.normal(size=(12, 3))
        bound = matrix @ (nominal * rng.uniform(0, 1)) - rng.uniform(0, 0.5, 12)
        command, feasible = scale_command(nominal, matrix, bound)
        scalar.append(
            {
                "nominal": nominal.tolist(),
                "matrix": matrix.tolist(),
                "bound": bound.tolist(),
                "command": command.tolist(),
                "feasible": feasible,
            }
        )
    for task in ["push", "insert"]:
        env = ManipulationEnv(task)
        geometry = CapsuleModel(env)
        env.reset(0)
        robot, human = geometry.world()
        overlap = (
            env.data.mocap_pos[env.human_id] + robot[-1].points.mean(0) - human[-1].points.mean(0)
        ).tolist()
        for position in [[0.55, 0.2, 0.15], [0.45, 0, 0.1], overlap, [0.8, 0.4, 0.2]]:
            env.reset(0)
            env.data.mocap_pos[env.human_id] = position
            mujoco.mj_forward(env.model, env.data)
            robot, human = geometry.world()
            nominal = rng.uniform(-1, 1, 3)
            command, details = filter_command(nominal, robot, human, "path", prediction_seconds=0.5)
            path_cases.append(
                {
                    "task": task,
                    "start": {
                        "qpos": env.data.qpos.tolist(),
                        "qvel": env.data.qvel.tolist(),
                        "ctrl": env.data.ctrl.tolist(),
                        "mocap": env.data.mocap_pos.ravel().tolist(),
                        "goal": env.goal.tolist(),
                    },
                    "nominal": nominal.tolist(),
                    "command": command.tolist(),
                    "feasible": details["feasible"],
                    "emergency": details["emergency_retreat"],
                    "distance": details["minimum_distance"],
                }
            )
        env.close()
    Path("web/src/test/safety-fixture.json").write_text(
        json.dumps(
            {
                "cases": cases,
                "motion": motion,
                "projections": projections,
                "scalar": scalar,
                "path_cases": path_cases,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    Path("web/public/assets/human-paths.json").write_text(
        json.dumps([row["parameters"] for row in motion], indent=2) + "\n", encoding="utf-8"
    )
