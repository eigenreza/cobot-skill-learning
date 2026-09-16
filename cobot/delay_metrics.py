"""Paired delay tolerance relative to each execution scheme's zero-delay success."""

from collections import defaultdict
import numpy as np

from .metrics import hierarchical_interval


def tolerance_interval(delays, success, margin=.05, seed=7301, resamples=2000):
    delays = np.asarray(delays, dtype=float)
    success = np.asarray(success, dtype=float)
    if success.ndim != 3 or success.shape[1] != len(delays) or delays[0] != 0:
        raise ValueError("Delay tolerance requires training-seed, delay and episode axes, starting at zero delay.")
    if np.any(np.diff(delays) <= 0) or not np.isfinite(success).all():
        raise ValueError("Delay values must increase and every outcome must be finite.")
    def endpoint(curve):
        return float(delays[curve >= curve[0]-margin-1e-12].max())
    estimate = endpoint(success.mean(axis=(0, 2)))
    rng = np.random.default_rng(seed)
    sampled = []
    for _ in range(resamples):
        groups = []
        for training_seed in rng.integers(len(success), size=len(success)):
            indices = rng.integers(success.shape[2], size=success.shape[2])
            groups.append(success[training_seed][:, indices].mean(axis=1))
        sampled.append(endpoint(np.mean(groups, axis=0)))
    low, high = np.quantile(sampled, [.025, .975])
    return {"status": "measured", "mean": estimate, "low": float(low), "high": float(high),
            "episodes": int(success.shape[0]*success.shape[2]), "training_seeds": len(success),
            "confidence": .95, "resamples": resamples, "margin": margin, "unit": "ms",
            "statistic": "largest tested delay within the success margin of zero delay",
            "bootstrap_unit": "training seeds, then paired episode identities across delays"}


def summarize_delays(records):
    grouped = defaultdict(list)
    for record in records:
        if not record["id"].startswith("delay/"):
            continue
        condition, training = record["condition"], record["training"]
        key = (training["task"], condition["scheme"], training.get("horizon", 8),
               record["settings"].get("execute", 4), training["count"])
        grouped[key].append(record)
    result = []
    for (task, scheme, horizon, execute, count), group in sorted(grouped.items()):
        delays = sorted({float(row["condition"]["delay_ms"]) for row in group})
        seeds = sorted({row["training"]["seed"] for row in group})
        if seeds != [401, 809, 1601] or len(group) != len(delays)*len(seeds):
            continue
        lookup = {(row["training"]["seed"], float(row["condition"]["delay_ms"])): row for row in group}
        if len(lookup) != len(group):
            raise ValueError("A delay condition is repeated.")
        identities = [row["seed"] for row in lookup[seeds[0], delays[0]]["episodes"]]
        if any([row["seed"] for row in record["episodes"]] != identities for record in group):
            raise ValueError("Delay comparisons require paired episode identities.")
        outcomes = [[[row["success"] for row in lookup[seed, delay]["episodes"]]
                     for delay in delays] for seed in seeds]
        result.append({"task": task, "scheme": scheme, "horizon": horizon, "execute": execute,
                       "count": count, "delays": delays, "source_ids": sorted(row["id"] for row in group),
                       "zero_delay_success": hierarchical_interval([row[0] for row in outcomes]),
                       "tolerance": tolerance_interval(delays, outcomes)})
    return result
