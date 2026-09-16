"""Physical success conditions and episode budgets."""

from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    physics_dt: float = 0.002
    control_dt: float = 0.05
    push_position_tolerance: float = 0.02
    push_angle_tolerance: float = math.pi / 18
    insertion_alignment_tolerance: float = 0.0015
    insertion_angle_tolerance: float = 0.04
    insertion_depth: float = 0.03
    push_time_limit: float = 15.0
    insert_time_limit: float = 12.0
    max_speed: float = 0.15
    peg_radius: float = 0.008
    hole_half_width: float = 0.010

    def to_dict(self):
        return asdict(self)


def angle_error(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def push_success(position, yaw, target_position, target_yaw, spec=TaskSpec()):
    values = np.r_[position, yaw, target_position, target_yaw]
    return bool(np.isfinite(values).all()
                and np.linalg.norm(np.asarray(position) - target_position) <= spec.push_position_tolerance
                and angle_error(yaw, target_yaw) <= spec.push_angle_tolerance)


def insertion_success(tip, hole_top, tilt, spec=TaskSpec()):
    tip, hole_top = np.asarray(tip), np.asarray(hole_top)
    values = np.r_[tip, hole_top, tilt]
    return bool(np.isfinite(values).all()
                and np.linalg.norm(tip[:2] - hole_top[:2]) <= spec.insertion_alignment_tolerance
                and hole_top[2] - tip[2] >= spec.insertion_depth
                and abs(tilt) <= spec.insertion_angle_tolerance
                and tip[2] >= 0)
