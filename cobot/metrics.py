"""Episode measurements and hierarchical uncertainty intervals."""

import numpy as np


def jerk(positions, dt):
    path = np.asarray(positions, dtype=float)
    if len(path) < 4:
        return None
    derivative = np.diff(path, n=3, axis=0) / dt ** 3
    return float(np.mean(np.sum(derivative ** 2, axis=1)))


def hierarchical_interval(values, seed=7301, resamples=2000):
    groups = [np.asarray(group, dtype=float) for group in values]
    n = sum(np.isfinite(group).sum() for group in groups)
    if n < 30:
        return {"status": "too few", "mean": None, "low": None, "high": None,
                "episodes": int(n), "training_seeds": len(groups)}
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(resamples):
        sampled = []
        for i in rng.integers(len(groups), size=len(groups)):
            group = groups[i]
            sampled.append(group[rng.integers(len(group), size=len(group))])
        combined = np.concatenate(sampled)
        if np.isfinite(combined).any():
            estimates.append(np.nanmean(combined))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"status": "measured", "mean": float(np.nanmean(np.concatenate(groups))),
            "low": float(low), "high": float(high), "episodes": int(n),
            "training_seeds": len(groups), "resamples": resamples, "confidence": 0.95}


def paired_difference(first, second):
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape:
        raise ValueError("Paired results must use the same seeds and episodes.")
    result = hierarchical_interval(a - b)
    result["clear"] = result["mean"] is not None and (result["low"] > 0 or result["high"] < 0)
    return result
