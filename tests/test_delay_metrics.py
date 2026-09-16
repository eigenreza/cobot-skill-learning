import numpy as np
import pytest
from cobot.delay_metrics import tolerance_interval, summarize_delays


def test_largest_qualifying_delay_does_not_assume_monotonic_success():
    outcomes = np.ones((3, 5, 100))
    outcomes[:, 3] = 0
    result = tolerance_interval([0, 50, 100, 150, 300], outcomes, resamples=100)
    assert result["mean"] == result["low"] == result["high"] == 300
    assert result["episodes"] == 300


def test_margin_uses_the_same_scheme_zero_delay_rate():
    outcomes = np.ones((3, 3, 100))
    outcomes[:, 0, 80:] = 0
    outcomes[:, 1, 75:] = 0
    outcomes[:, 2, 74:] = 0
    result = tolerance_interval([0, 150, 300], outcomes, resamples=100)
    assert result["mean"] == 150


def test_delay_summary_rejects_unpaired_episode_identities():
    records = []
    for seed in [401, 809, 1601]:
        for delay in [0, 100]:
            records.append({"id": f"delay/push-{seed}-{delay}", "training": {"task": "push", "seed": seed, "count": 50},
                            "condition": {"scheme": "rtc", "delay_ms": delay}, "settings": {},
                            "episodes": [{"seed": 30000+int(delay > 0), "success": True}]})
    with pytest.raises(ValueError, match="paired episode"):
        summarize_delays(records)
