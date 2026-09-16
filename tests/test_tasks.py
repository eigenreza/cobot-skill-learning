import numpy as np
import pytest

from cobot.tasks import TaskSpec, angle_error, insertion_success, push_success


def test_angle_wraparound():
    assert angle_error(np.pi - 0.01, -np.pi + 0.01) == pytest.approx(0.02)
    assert angle_error(0, 2 * np.pi) == pytest.approx(0)


def test_push_requires_position_and_orientation():
    spec = TaskSpec()
    assert push_success([0.5, 0], 0, [0.5, 0], 0, spec)
    assert not push_success([0.5 + 2 * spec.push_position_tolerance, 0], 0, [0.5, 0], 0, spec)
    assert not push_success([0.5, 0], 2 * spec.push_angle_tolerance, [0.5, 0], 0, spec)


def test_insertion_requires_alignment_and_depth():
    spec = TaskSpec()
    assert insertion_success([0.5, 0, 0.012], [0.5, 0, 0.05], 0, spec)
    assert not insertion_success([0.505, 0, 0.012], [0.5, 0, 0.05], 0, spec)
    assert not insertion_success([0.5, 0, 0.07], [0.5, 0, 0.05], 0, spec)
    assert not insertion_success([0.5, 0, 0.012], [0.5, 0, 0.05], 0.2, spec)


def test_nonfinite_state_is_not_success():
    spec = TaskSpec()
    assert not push_success([np.nan, 0], 0, [0, 0], 0, spec)
    assert not insertion_success([0, 0, -np.inf], [0, 0, 0.05], 0, spec)
