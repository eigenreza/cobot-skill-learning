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


def summarize_noisy(document, root=Path("results")):
    check_episode_identity(document)
    validation, evaluated = groups(document["validation"]), groups(document["evaluation"])
    config = read_json("configs/noisy_experts.json")
    scores = []
    for count in config["counts"]:
        for level in config["noise_standard_deviations"]:
            selected = [r for rows in validation.values() for r in rows if r["settings"]["count"] == count and r["settings"]["noise_std"] == level]
            expected = {tuple(sorted(change.items())) for change in config["validation_conditions"]}
            if len(selected) != 18 or {tuple(sorted(r["settings"]["perturbation"].items())) for r in selected} != expected:
                raise ValueError("Noisy-expert validation grid is incomplete.")
            scores.append({"count": count, "noise_std": level, "mean": mean(selected),
                           "nominal": mean([r for r in selected if not r["settings"]["perturbation"]])})
    choices = {str(count): max([s for s in scores if s["count"] == count], key=lambda s: (s["mean"], s["nominal"], -s["noise_std"]))["noise_std"] for count in config["counts"]}
    if choices != document["selection"] or len(document["validation"]) != 108:
        raise ValueError("Noisy-expert choice differs from validation-only selection.")
    changes = ["nominal", "barrier", "path"]
    for axis in config["evaluation_axes"]:
        neutral = 1 if axis.endswith("multiplier") else 0
        changes += [axis + "-" + str(value) for value in read_json("configs/perturbations.json")[axis] if value != neutral]
    expected_groups = {f"{source}-{choices[str(count)] if source == 'noisy' else 0}-{count}-{condition}"
                       for source in ["noisy", "original"] for count in config["counts"] for condition in changes}
    if set(evaluated) != expected_groups:
        raise ValueError("Noisy-expert frozen comparison is incomplete.")
    comparisons = []
    for count in config["counts"]:
        level = choices[str(count)]
        for condition in changes:
            first, second = evaluated[f"noisy-{level}-{count}-{condition}"], evaluated[f"original-0-{count}-{condition}"]
            for record in first:
                reference = next(r for rows in validation.values() for r in rows
                    if r["training"]["seed"] == record["training"]["seed"] and r["settings"]["count"] == count and r["settings"]["noise_std"] == level)
                same_model(record, reference)
            for record in second:
                baseline = read_json(Path(root) / f"episodes/main/push/state-flow-{count}-{record['training']['seed']}.json")
                same_model(record, baseline)
                seed = record["training"]["seed"]
                if condition == "nominal":
                    original_record(record, Path(root) / f"episodes/main/push/state-flow-{count}-{seed}.json")
                elif count == 50 and condition not in {"barrier", "path"}:
                    original_record(record, Path(root) / f"episodes/perturbation/push-state-flow-50-{seed}-{condition}.json")
            metrics = METRICS + (["violation", "moving_violation", "success_25_seconds"] if condition in ["barrier", "path"] else [])
            comparisons.append({"count": count, "condition": condition, "noise_std": level,
                                "noisy": intervals(first, metrics), "original": intervals(second, metrics),
                                "paired_difference": paired(first, second, metrics)})
    datasets = []
    if len(document["datasets"]) != len(config["noise_standard_deviations"]) or {r["noise_std"] for r in document["datasets"]} != set(config["noise_standard_deviations"]):
        raise ValueError("Noisy data collection does not cover every noise level.")
    data_seeds = read_json("configs/seeds.json")["data"]
    for data in document["datasets"]:
        manifest, attempts = data["manifest"], data["attempts"]
        if [r["seed"] for r in attempts] != data_seeds[:len(attempts)]:
            raise ValueError("Noisy data collection changed the training seed pool.")
        accepted = [r["seed"] for r in attempts if r["success"]]
        if accepted != manifest["seeds"] or len(accepted) != 200:
            raise ValueError("Noisy data counts differ from recorded successful attempts.")
        datasets.append({"noise_std": data["noise_std"], "accepted": len(accepted), "attempted": len(attempts),
                         "discarded": len(attempts) - len(accepted)})
    training = document["training_runs"]
    expected_training = {(level, count, seed) for level in config["noise_standard_deviations"] for count in config["counts"] for seed in SEEDS}
    if len(training) != len(expected_training) or {(r["noise_std"], r["config"]["count"], r["config"]["seed"]) for r in training} != expected_training:
        raise ValueError("Noisy-expert training records are incomplete.")
    for run in training:
        if run["steps"] != config["training_steps"]:
            raise ValueError("Noisy-expert training did not reach its fixed budget.")
        matches = [r for rows in validation.values() for r in rows if r["settings"]["noise_std"] == run["noise_std"] and r["settings"]["count"] == run["config"]["count"] and r["training"]["seed"] == run["config"]["seed"]]
        if len(matches) != len(config["validation_conditions"]) or any(r["provenance"]["checkpoint_sha256"] != run["checkpoint_sha256"] for r in matches):
            raise ValueError("Noisy-expert training checkpoint differs from validation.")
    cost = {"training_runs": len(training), "training_seconds": sum(r["training_seconds"] for r in training),
            "hardware": sorted({r["hardware"] for r in training}),
            "collection_worker_seconds": sum(r["wall_seconds"] for d in document["datasets"] for r in d["attempts"])}
    live_count = 50
    nominal = evaluated[f"noisy-{choices[str(live_count)]}-{live_count}-nominal"]
    current = [read_json(Path(root) / f"episodes/main/push/state-act-50-{seed}.json") for seed in SEEDS]
    default_comparison = {"noisy": intervals(nominal), "act": intervals(current),
                          "paired_difference": paired(nominal, current)}
    qualified = all(next(r for r in comparisons if r["count"] == live_count and r["condition"] == condition)
                    ["paired_difference"]["success"]["low"] > 0
                    for condition in ["nominal", "actuator_delay_ms-100"])
    return {"live_promotion": {"qualifies": qualified, "count": live_count, "representative_seed": 401,
                               "default": "flow-noisy" if default_comparison["paired_difference"]["success"]["low"] > 0 else "act",
                               "comparison_with_act": default_comparison},
            "selection": choices, "validation": scores, "comparisons": comparisons, "datasets": datasets, "cost": cost,
            "coverage": {"validation_conditions": 108, "evaluation_conditions": len(document["evaluation"])}}


def summarize_camera(document, root=Path("results")):
    check_episode_identity(document)
    validation, evaluated = groups(document["validation"]), groups(document["evaluation"])
    from .camera_budget import load_budget, check_training_run
    config = read_json("configs/camera_recipe.json")
    budget = load_budget()
    if document.get("budget") != budget:
        raise ValueError("Camera records differ from the declared epoch amendment.")
    by_epoch = {epoch: [r for rows in validation.values() for r in rows if r["settings"]["epoch"] == epoch] for epoch in budget["checkpoint_epochs"]}
    if len(document["validation"]) != len(by_epoch) * 3 or any(len(rows) != 3 for rows in by_epoch.values()):
        raise ValueError("Camera checkpoint validation is incomplete.")
    scores = {epoch: mean(rows) for epoch, rows in by_epoch.items()}
    chosen = max(scores, key=lambda epoch: (scores[epoch], -epoch))
    if document["selection"] != {"epoch": chosen}:
        raise ValueError("Camera epoch differs from validation-only selection.")
    if len(document["evaluation"]) != 24:
        raise ValueError("Camera frozen comparison is incomplete.")
    training = sorted(document["training_runs"], key=lambda r: r["signature"]["seed"])
    if [r["signature"]["seed"] for r in training] != SEEDS or SEEDS != budget["training_seeds"]:
        raise ValueError("Camera training did not reach the declared seed coverage.")
    for run in training:
        check_training_run(run, budget)
    comparisons = []
    for shift in config["camera_shift_m"]:
        matched = {source: sorted([r for rows in evaluated.values() for r in rows if r["settings"]["source"] == source and r["settings"]["camera_shift_m"] == shift], key=lambda r: r["training"]["seed"]) for source in ["reference", "original"]}
        if any(len(rows) != 3 for rows in matched.values()):
            raise ValueError("Camera shift lacks paired training seeds.")
        if any(r["settings"]["epoch"] != chosen for r in matched["reference"]):
            raise ValueError("Camera frozen setting differs from the selected epoch.")
        for record in matched["reference"]:
            reference = next(r for r in by_epoch[chosen] if r["training"]["seed"] == record["training"]["seed"])
            same_model(record, reference)
        for record in matched["original"]:
            same_model(record, read_json(Path(root) / f"episodes/image-trainable/push-{record['training']['seed']}.json"))
        if shift == 0:
            for r in matched["original"]:
                original_record(r, Path(root) / f"episodes/image-trainable/push-{r['training']['seed']}.json")
        comparisons.append({"camera_shift_m": shift, "reference": intervals(matched["reference"]),
                            "original": intervals(matched["original"]), "paired_difference": paired(matched["reference"], matched["original"])})
    return {"budget": budget, "epoch": chosen, "validation": [{"epoch": e, "success": v} for e, v in scores.items()], "comparisons": comparisons,
            "training": [{"seed": r["signature"]["seed"], "epochs": r["epochs"], "steps": r["steps"], "skipped_steps": r["skipped_steps"], "training_seconds": r["training_seconds"], "segments": r["segments"]} for r in training],
            "recorded_only": True, "coverage": {"validation_conditions": len(document["validation"]), "evaluation_conditions": 24}}


def summarize_integer(document, root=Path("results")):
    check_episode_identity(document)
    validation, evaluated = groups(document["validation"]), groups(document["evaluation"])
    config = read_json("configs/integer_arithmetic.json")
    choices, scores = [], []
    for model in config["models"]:
        task, family = model["task"], model["family"]
        options = []
        for rows in validation.values():
            if rows[0]["training"]["task"] != task:
                continue
            setting = rows[0]["settings"]
            options.append({"bits": setting["weight_bits"], "refined": setting["refinement"], "success": mean(rows)})
        initial = {r["bits"]: r["success"] for r in options if not r["refined"]}
        if set(initial) != {0, 4, 6, 8}:
            raise ValueError("Integer post-training sweep is incomplete.")
        trigger = initial[4] + 1e-12 < initial[0] - config["success_margin"]
        if [(r["bits"], r["refined"]) for r in options if r["refined"]] != ([(4, True)] if trigger else []):
            raise ValueError("Integer refinement does not follow the fixed trigger.")
        candidates = [r for r in options if r["bits"]]
        eligible = [r for r in candidates if r["success"] + 1e-12 >= initial[0] - config["success_margin"]]
        chosen = min(eligible, key=lambda r: (r["bits"], r["refined"])) if eligible else max(candidates, key=lambda r: (r["success"], -r["bits"], -int(r["refined"])))
        choices.append({"task": task, "family": family, "float_validation_success": initial[0], "within_margin": bool(eligible), **chosen})
        scores.extend({"task": task, "family": family, **r} for r in options)
    if choices != document["selection"]:
        raise ValueError("Integer selection differs from the validation margin rule.")
    expected = {f"{c['task']}-{c['family']}-{bits}-{refined}" for c in choices for bits, refined in [(0, False), (c["bits"], c["refined"])]}
    if set(evaluated) != expected:
        raise ValueError("Integer frozen comparison differs from selected settings.")
    comparisons = []
    for choice in choices:
        task, family = choice["task"], choice["family"]
        first = evaluated[f"{task}-{family}-{choice['bits']}-{choice['refined']}"]
        second = evaluated[f"{task}-{family}-0-False"]
        reference = validation[f"{task}-{family}-{choice['bits']}-{choice['refined']}"]
        for final, valid in zip(first, reference, strict=True):
            same_model(final, valid)
        for r in second:
            seed = r["training"]["seed"]
            name = f"episodes/solver/insert-state-flow-50-{seed}-euler-2.json" if family == "flow" else f"episodes/main/push/state-act-50-{seed}.json"
            original_record(r, Path(root) / name)
        precision = [r["precision"] for r in first]
        if any(p != precision[0] for p in precision):
            raise ValueError("Packed model sizes differ across equal architectures.")
        comparisons.append({"selection": choice, "integer": intervals(first), "float": intervals(second),
                            "paired_difference": paired(first, second), "precision": precision[0]})
    refinements = document["refinement_runs"]
    triggered = {row["task"] for row in scores if row["refined"]}
    if len(refinements) != 3 * len(triggered) or {(r["training"]["task"], r["training"]["seed"]) for r in refinements} != {(task, seed) for task in triggered for seed in SEEDS}:
        raise ValueError("Integer refinement training records are incomplete.")
    if any(r["steps"] != config["refinement"]["steps"] for r in refinements):
        raise ValueError("Integer refinement did not reach its fixed budget.")
    return {"selection": choices, "validation": scores, "comparisons": comparisons,
            "cost": {"refinement_runs": len(refinements), "training_seconds": sum(r["training_seconds"] for r in refinements), "hardware": document["hardware"]},
            "coverage": {"validation_conditions": len(document["validation"]), "evaluation_conditions": len(document["evaluation"])}}
