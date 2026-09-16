import numpy as np
import pytest

from cobot.metrics import hierarchical_interval, jerk, paired_difference


def test_jerk_on_cubic_path():
    t = np.arange(20) * 0.05
    positions = np.c_[t ** 3, t * 0, t * 0]
    assert jerk(positions, 0.05) == pytest.approx(36.0)
    assert jerk(np.zeros((3, 3)), 0.05) is None


def test_bootstrap_is_deterministic_and_contains_mean():
    values = [np.r_[np.ones(70), np.zeros(30)], np.r_[np.ones(80), np.zeros(20)],
              np.r_[np.ones(90), np.zeros(10)]]
    first = hierarchical_interval(values)
    assert first == hierarchical_interval(values)
    assert first["mean"] == pytest.approx(0.8)
    assert first["low"] < 0.8 < first["high"]


def test_paired_difference_preserves_matching_episodes():
    a = np.tile(np.arange(100) % 2, (3, 1))
    result = paired_difference(a, a)
    assert result["mean"] == result["low"] == result["high"] == 0
    assert not result["clear"]


def test_small_cells_are_suppressed():
    result = hierarchical_interval([np.ones(10)])
    assert result["status"] == "too few" and result["mean"] is None
