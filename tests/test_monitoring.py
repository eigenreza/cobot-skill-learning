import math
import numpy as np
import pytest
from cobot.monitoring import conformal_threshold, RollingMonitor, action_spread


def test_finite_sample_rank_and_small_calibration_set():
    assert conformal_threshold(np.arange(19), 0.05) == 18
    assert math.isinf(conformal_threshold(np.arange(18), 0.05))
    with pytest.raises(ValueError):
        conformal_threshold([1, np.nan], 0.05)


def test_exchangeable_episode_maxima_coverage():
    rng = np.random.default_rng(1701)
    alarms = []
    for _ in range(2000):
        trajectories = rng.normal(size=(100, 12))
        threshold = conformal_threshold(trajectories[:-1].max(1), 0.1)
        alarms.append(trajectories[-1].max() > threshold)
    assert 0.075 < np.mean(alarms) < 0.12


def test_joint_alarm_requires_both_window_scores():
    monitor = RollingMonitor([2, 4], window=2)
    assert not monitor.update(10, 0)["alarm"]
    assert monitor.update(10, 10)["alarm"]
    monitor.reset()
    assert not monitor.update(1, 3)["alarm"]


def test_spread_is_translation_invariant_and_zero_for_identical_chunks():
    rng = np.random.default_rng(13)
    chunks = rng.normal(size=(4, 8, 3))
    assert action_spread(chunks) == pytest.approx(action_spread(chunks+12))
    assert action_spread(np.repeat(chunks[:1], 4, axis=0)) == 0


def test_either_rule_uses_each_signal_and_resets_history():
    monitor = RollingMonitor([2, 4], window=2, rule="either")
    assert monitor.update(10, 0)["alarm"]
    monitor.reset()
    assert monitor.update(0, 10)["alarm"]
    monitor.reset()
    assert not monitor.update(1, 3)["alarm"]


def test_union_rule_keeps_nominal_episode_false_alarm_bound():
    rng = np.random.default_rng(1819)
    alarms = []
    for _ in range(3000):
        maxima = rng.normal(size=(100, 12, 2)).max(1)
        limits = [conformal_threshold(maxima[:-1, j], .05) for j in [0, 1]]
        alarms.append(np.any(maxima[-1] > limits))
    assert .07 < np.mean(alarms) < .12
