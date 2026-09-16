"""Recompute validation choices and paired intervals from episode records."""

import hashlib
from pathlib import Path

from .extension_reporting import SEEDS, check_episode_identity, groups, values

from .metrics import hierarchical_interval, paired_difference

from .reporting import read_json

METRICS = ["success", "jerk", "success_seconds"]

def mean(records, metric="success"):
    rows = [row[metric] for r in records for row in r["episodes"]]
    return sum(float(value) for value in rows) / len(rows)

def intervals(records, metrics=METRICS):
    return {metric: hierarchical_interval(values(records, metric)) for metric in metrics}

def paired(first, second, metrics=METRICS):
    if [r["training"]["seed"] for r in first] != SEEDS or [r["training"]["seed"] for r in second] != SEEDS:
        raise ValueError("Paired study records lack the declared training seeds.")
    for a, b in zip(first, second, strict=True):
        if [e["seed"] for e in a["episodes"]] != [e["seed"] for e in b["episodes"]]:
            raise ValueError("Paired study records have different episode identities.")
    return {metric: paired_difference(values(first, metric), values(second, metric)) for metric in metrics}

def same_model(first, second):
    for key in ["checkpoint_sha256", "integer_model_sha256"]:
        a, b = first["provenance"].get(key), second["provenance"].get(key)
        if a is not None or b is not None:
            if a != b:
                raise ValueError("Frozen model differs from its validation-selected checkpoint.")

def original_record(record, path):
    original = read_json(path)
    if record["provenance"]["checkpoint_sha256"] != original["provenance"]["checkpoint_sha256"]:
        raise ValueError("The matched original checkpoint changed.")
    for a, b in zip(record["episodes"], original["episodes"], strict=True):
        if any(a.get(key) != b.get(key) for key in ["seed", "success", "steps", "seconds", "success_seconds", "jerk"]):
            raise ValueError("The matched original outcomes changed.")

def summarize_noise(document, root=Path("results")):
    check_episode_identity(document)
    validation, evaluated = groups(document["validation"]), groups(document["evaluation"])
    config = read_json("configs/noise_practice.json")
    budgets = config["budgets"]
    if set(validation) != {str(b) for b in budgets}:
        raise ValueError("Noise-space validation budgets are incomplete.")
    for records in [validation, evaluated]:
        for budget, rows in records.items():
            for record in rows:
                setting = record["settings"]
                if any(setting.get(key) != value for key, value in {
                    "practice_budget": int(budget), "steps": config["solver_steps"],
                    "execute": config["execute"], "solver": "euler"}.items()):
                    raise ValueError("Practice sampler settings differ from the fixed protocol.")
    scores = {int(b): mean(rows) for b, rows in validation.items()}
    selected = {str(b): max([n for n in budgets if n <= b], key=lambda n: (scores[n], -n)) for b in budgets}
    if selected != document["selection"] or set(evaluated) != {str(n) for n in selected.values()} | {"0"}:
        raise ValueError("Practice evaluation differs from validation selection.")
    for budget, records in evaluated.items():
        if budget != "0":
            for final, valid in zip(records, validation[budget], strict=True):
                same_model(final, valid)
    for record in evaluated["0"]:
        original_record(record, Path(root) / f"episodes/main/push/state-flow-50-{record['training']['seed']}.json")
    runs = sorted(document["training_runs"], key=lambda r: r["training"]["seed"])
    if [r["training"]["seed"] for r in runs] != SEEDS:
        raise ValueError("Practice training records lack the declared seeds.")
    names = ["noise_practice.py", "practice.py", "env.py", "tasks.py", "policies.py", "solvers.py"]
    training_code = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in names)).hexdigest()
    for run, base in zip(runs, evaluated["0"], strict=True):
        if run["signature"]["settings"] != config or run["signature"]["code_sha256"] != training_code:
            raise ValueError("Practice training inputs differ from the recorded protocol.")
        if not run["base_unchanged"] or run["signature"]["base_sha256"] != base["provenance"]["checkpoint_sha256"]:
            raise ValueError("Practice base was not the declared frozen policy.")
        expected = list(range(config["first_practice_seed"], config["first_practice_seed"] + max(budgets)))
        if [r["seed"] for r in run["episodes"]] != expected:
            raise ValueError("Practice episode costs differ from the declared budget.")
    curve = [{"budget": b, "selected_checkpoint": selected[str(b)], "metrics": intervals(evaluated[str(selected[str(b)])]),
              "paired_minus_base": paired(evaluated[str(selected[str(b)])], evaluated["0"])} for b in budgets]
    return {"curve": curve, "validation": [{"budget": b, "success": scores[b]} for b in budgets],
            "promote": curve[-1]["paired_minus_base"]["success"]["low"] > 0,
            "cost": {"hardware": document["hardware"], "episodes_per_seed": max(budgets), "total_episodes": sum(len(r["episodes"]) for r in runs),
                     "simulated_seconds": sum(e["seconds"] for r in runs for e in r["episodes"]),
                     "optimizer_updates": sum(r["updates"] for r in runs),
                     "recovery_overhead": document.get("recovery_overhead")},
            "coverage": {"validation_conditions": len(document["validation"]), "evaluation_conditions": len(document["evaluation"])}}
