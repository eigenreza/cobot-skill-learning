"""Compact episode records and deterministic experiment summaries."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .metrics import hierarchical_interval, paired_difference
from .delay_metrics import summarize_delays

SCALARS = {"seed", "success", "steps", "seconds", "success_seconds", "jerk", "peak_contact_force",
           "alarm_seconds", "failure_seconds", "caught", "lead_seconds", "false_alarm", "minimum_distance",
           "violation", "infeasible_steps", "prediction_error_steps", "human_path", "speed_scale",
           "queue_underflows", "left", "right", "neutral", "both_sides", "minority_share", "uncommitted_share"}
TRAINING_SEEDS = [401, 809, 1601]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def collect_results(root="results"):
    root = Path(root)
    records = []
    for item in read_json("configs/training_matrix.json")["runs"]:
        label = f"{item['task']}/{item['input']}-{item['family']}-{item['count']}-{item['seed']}"
        records.append(("main/"+label, Path("runs/main")/(label+".json"), {"input": item["input"]}))
    for configuration in ["supplementary_matrix", "derived_matrix"]:
        for item in read_json(f"configs/{configuration}.json")["conditions"]:
            condition = {key: value for key, value in item.items()
                         if key not in {"id", "checkpoint", "output", "calibration", "record"}}
            condition["input"] = "image" if "image-" in item["checkpoint"] else "state"
            records.append((item["id"], Path(item["output"]), condition))
    modes = read_json("configs/mode_coverage.json")
    for seed in modes["training_seeds"]:
        for sampler in modes["solvers"]:
            label = f"push-{sampler['family']}-{seed}-{sampler['steps']}"
            records.append(("modes/"+label, Path("runs/modes")/(label+".json"),
                            {"kind": "modes", "steps": sampler["steps"]}))
    for task in ["push", "insert"]:
        for family in ["flow", "student"]:
            for seed in TRAINING_SEEDS:
                folder = Path(f"runs/deployment/{task}-{family}-{seed}")
                complete = (folder/"complete.json").exists()
                for split in ["validation", "evaluation"]:
                    for kind in ["float", "int8"]:
                        records.append((f"deployment/{folder.name}-{split}-{kind}",
                                        folder/f"{split}-{kind}.json" if complete else None,
                                        {"kind": "deployment", "precision": kind, "split": split}))
    catalog = []
    for label, path, condition in records:
        if path is None or not path.exists():
            continue
        try:
            document = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if len(document.get("episodes", [])) != 100:
            continue
        compact = {"id": label, "training": document["training"], "condition": condition,
                   "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "settings": document.get("settings", {}),
                   "provenance": {key: value for key, value in document.items()
                                  if key.endswith("sha256") or key == "source_hash"},
                   "episodes": [{key: value for key, value in row.items() if key in SCALARS}
                                for row in document["episodes"]]}
        compact["input"] = "image" if document.get("vision") or condition.get("input") == "image" or label.startswith("image-") else "state"
        output = root/"episodes"/(label+".json")
        write_json(output, compact)
        catalog.append(output.relative_to(root).as_posix())
    write_json(root/"catalog.json", {"files": sorted(catalog), "training_seeds": TRAINING_SEEDS,
                                  "episodes_per_condition": 100, "planned_conditions": len(records)})
    practice = {}
    for path in Path("checkpoints/studies").glob("*/*/metrics.json"):
        if path.parent.parent.name not in {"practice", "help", "adaptation"}:
            continue
        try:
            document = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        practice[path.parent.parent.name+"/"+path.parent.name] = {
            "training": document["training"], "settings": document["settings"],
            "episodes": [{key: value for key, value in row.items() if key != "wall_seconds"}
                         for row in document["episodes"]]}
    paths = {}
    for source in sorted(Path("runs/modes").glob("*-401-*.json")):
        document = read_json(source)
        if document.get("episodes") and "commanded_paths" in document["episodes"][0]:
            paths[source.stem] = {"training": document["training"], "steps": document["steps"],
                                  "example": document["episodes"][0]}
    write_json(root/"mode-paths.json", paths)
    write_json("web/public/data/mode-paths.json", paths)
    write_json(root/"practice.json", practice)
    write_json("web/public/data/practice.json", practice)
    from .tasks import TaskSpec
    write_json(root/"settings.json", {"tasks": TaskSpec().to_dict(), "training_seeds": TRAINING_SEEDS,
                                     "evaluation_episodes": 100, "confidence": .95, "bootstrap_resamples": 2000,
                                     "bootstrap_seed": 7301, "minimum_eligible_episodes": 30,
                                     "solver_steps": [1,2,4,8,16]})
    data = {}
    for task in ["push", "insert"]:
        manifest = read_json(f"data/raw/{task}/manifest.json")
        attempts = read_json(f"data/raw/{task}/attempts.json")
        data[task] = {"accepted": manifest["successes"], "attempts": manifest["attempts"],
                      "discarded": manifest["discarded"], "manifest_sha256": hashlib.sha256(Path(f"data/raw/{task}/manifest.json").read_bytes()).hexdigest(),
                      "expert_success": hierarchical_interval([[row["success"] for row in attempts]])}
    write_json(root/"datasets.json", data)
    collect_training_records(root)
    collect_study_training(root)
    return {"conditions": len(catalog)}


def collect_training_records(root="results"):
    """Retain measured run durations and numerical provenance without model weights."""
    import torch
    records = []
    for item in read_json("configs/training_matrix.json")["runs"]:
        label = f"{item['task']}/{item['input']}-{item['family']}-{item['count']}-{item['seed']}"
        folder = Path("checkpoints/main")/label
        if not (folder/"metrics.json").exists():
            continue
        try:
            metrics = read_json(folder/"metrics.json")
        except (OSError, json.JSONDecodeError):
            continue
        if metrics["steps"] < item["steps"]:
            continue
        stored = torch.load(folder/"last.pt", map_location="cpu", weights_only=False)
        records.append({"id": label, "input": item["input"], "configuration": stored["run_config"],
                        "policy": stored["policy_config"], "optimizer": stored["optimizer_config"],
                        "steps": stored["step"], "parameters": metrics["parameters"],
                        "training_seconds": metrics["training_seconds"], "device": metrics["device"],
                        "hardware": metrics["hardware"], "training_code_sha256": stored["training_code_sha256"],
                        "data_manifest_sha256": stored["data_manifest_sha256"],
                        "checkpoint_sha256": hashlib.sha256((folder/"last.pt").read_bytes()).hexdigest()})
    document = {"runs": records, "duration_definition": "Sum of recorded training-step durations, including synchronization; excludes setup and data loading."}
    write_json(Path(root)/"training.json", document)
    write_json("web/public/data/training.json", document)
    return {"training_runs": len(records)}



def collect_study_training(root="results"):
    """Record final supplementary training settings, durations and checkpoint identity."""
    import torch
    records = []
    for path in sorted(Path("checkpoints/studies").glob("*/*/last.pt")):
        metrics_path = path.with_name("metrics.json")
        if not metrics_path.exists():
            continue
        metrics = read_json(metrics_path)
        stored = torch.load(path, map_location="cpu", weights_only=False)
        device = metrics.get("device", "cpu")
        record = {"id":path.parent.relative_to(Path("checkpoints/studies")).as_posix(),
                  "configuration":stored["run_config"], "policy":stored["policy_config"],
                  "device":device, "hardware":"NVIDIA GeForce GTX 1650 Ti with Max-Q Design" if device.startswith("cuda") else "Intel Core i7-1165G7",
                  "checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                  "steps":stored.get("refinement_step", stored.get("step")),
                  "practice_episodes":len(stored.get("practice_episodes", stored.get("help_episodes", []))),
                  "training_seconds":metrics.get("training_seconds", metrics.get("wall_seconds")),
                  "duration_definition":metrics.get("duration_definition", "Training-step durations excluding setup" if "training_seconds" in metrics else "Recorded rollout and training wall time"),
                  "settings":metrics.get("distillation", metrics.get("refinement", metrics.get("settings", stored.get("run_config")))),
                  "provenance":{key:value for key,value in stored.items() if key.endswith("sha256") or key=="source_hash"}}
        optimizer = stored.get("optimizer", {}).get("param_groups", [])
        record["optimizer"] = [{key:value for key,value in group.items() if key != "params"} for group in optimizer]
        records.append(record)
    write_json(Path(root)/"study-training.json", {"runs":records})
    return {"study_training_runs":len(records)}

def median_interval(groups, seed=7301, resamples=2000):
    groups = [np.asarray(group, dtype=float) for group in groups]
    n = sum(np.isfinite(group).sum() for group in groups)
    if n < 30:
        return {"status": "too few", "mean": None, "low": None, "high": None, "episodes": int(n), "training_seeds": len(groups), "statistic": "median"}
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(resamples):
        sampled = []
        for index in rng.integers(len(groups), size=len(groups)):
            group = groups[index]
            sampled.extend(group[rng.integers(len(group), size=len(group))])
        if np.isfinite(sampled).any():
            estimates.append(float(np.nanmedian(sampled)))
    low, high = np.quantile(estimates, [.025, .975])
    return {"status": "measured", "mean": float(np.nanmedian(np.concatenate(groups))), "low": float(low), "high": float(high),
            "episodes": int(n), "training_seeds": len(groups), "statistic": "median", "confidence": .95, "resamples": resamples}


def metric_values(document, metric):
    values = []
    for row in document["episodes"]:
        if metric == "caught" and row["success"]:
            value = None
        elif metric == "false_alarm" and not row["success"]:
            value = None
        else:
            value = row.get(metric)
        values.append(np.nan if value is None else float(value))
    return values


def helper_cost(practice, task, budget, seed=7301, resamples=2000):
    """Resample complete learning runs for cumulative intervention cost."""
    counts = []
    for training_seed in TRAINING_SEEDS:
        episodes = practice.get(f"help/{task}-{training_seed}", {}).get("episodes", [])
        if len(episodes) < budget:
            raise ValueError("Helper evaluation is missing matching training counts.")
        counts.append(sum(row.get("interventions", 0) for row in episodes[:budget]))
    totals = np.asarray(counts, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = totals[rng.integers(len(totals), size=(resamples, len(totals)))].mean(axis=1)
    low, high = np.quantile(sampled, [.025, .975])
    return {"status": "measured", "mean": float(totals.mean()), "low": float(low), "high": float(high),
            "episodes": budget*len(totals), "training_seeds": len(totals), "confidence": .95,
            "resamples": resamples, "bootstrap_unit": "complete training run",
            "statistic": "fixed zero" if budget == 0 else "mean cumulative interventions",
            "per_seed": [{"seed": training_seed, "count": count}
                         for training_seed, count in zip(TRAINING_SEEDS, counts, strict=True)]}


def summarize(root="results"):
    root = Path(root)
    catalog = read_json(root/"catalog.json")
    practice = read_json(root/"practice.json") if (root/"practice.json").exists() else {}
    grouped = defaultdict(list)
    for file in catalog["files"]:
        record = read_json(root/file)
        identifier = re.sub(r"-(401|809|1601)(?=-|$)", "", record["id"])
        grouped[identifier].append(record)
    cells = []
    for identifier, records in sorted(grouped.items()):
        records.sort(key=lambda item: item["training"]["seed"])
        first = records[0]
        cell = {"id": identifier, "study": identifier.split("/")[0], "task": first["training"]["task"],
                "family": first["training"]["family"], "count": first["training"]["count"],
                "input": first["input"], "condition": first["condition"], "completed_seeds": len(records),
                "source_ids": [item["id"] for item in records], "metrics": {},
                "per_seed": [{"seed": record["training"]["seed"], "episodes": len(record["episodes"]),
                              "successes": sum(row["success"] for row in record["episodes"])}
                             for record in records if all("success" in row for row in record["episodes"])]}
        complete = [item["training"]["seed"] for item in records] == TRAINING_SEEDS
        cell["status"] = "complete" if complete else "pending"
        if complete:
            metrics = SCALARS - {"seed", "steps", "human_path", "alarm_seconds", "failure_seconds", "seconds", "left", "right", "neutral"}
            for metric in sorted(metrics):
                if not any(metric in row for row in first["episodes"]):
                    continue
                values = [metric_values(record, metric) for record in records]
                function = median_interval if metric == "lead_seconds" else hierarchical_interval
                cell["metrics"][metric] = function(values)
            if cell["study"] == "help":
                cell["helper_cost"] = helper_cost(practice, cell["task"], int(cell["condition"]["practice_episodes"]))
        cells.append(cell)
    from .latency import student_speedups
    speedups = student_speedups(root/"timing")
    for row in speedups:
        student = grouped.get(f"student/{row['task']}", [])
        reference = next((item for item in student if item["training"]["seed"] == row["training_seed"]), None)
        if reference and reference.get("provenance", {}).get("checkpoint_sha256") != row["student_checkpoint_sha256"]:
            raise ValueError("Student speedup belongs to a different evaluated checkpoint.")
    parity_path = root/"browser-parity.json"
    parity = read_json(parity_path) if parity_path.exists() else None
    report = {"protocol": read_json(root/"settings.json"), "datasets": read_json(root/"datasets.json"),
            "student_speedups": speedups, "browser_parity": parity,
            "coverage": {"conditions": len(catalog["files"]), "planned_conditions": catalog.get("planned_conditions", len(catalog["files"])), "complete_cells": sum(cell["status"] == "complete" for cell in cells)},
            "cells": cells, "comparisons": comparisons(grouped),
            "delay_tolerance": summarize_delays([row for records in grouped.values() for row in records])}
    timing_path = root/"timing/solver-insert-flow-401.json"
    if timing_path.exists():
        from .deployment import timing_summary
        timing = read_json(timing_path)
        conditions = [row for row in timing["conditions"] if row["solver"] == "euler" and row["steps"] in [2, 8]]
        if sorted(row["steps"] for row in conditions) != [2, 8]:
            raise ValueError("Headline solver timing requires both fixed step counts.")
        for row in conditions:
            if timing_summary(row["milliseconds"]) != row["summary"]:
                raise ValueError("Headline timing differs from recorded calls.")
            evaluated = next((r for r in grouped.get(f"solver/insert-state-flow-50-euler-{row['steps']}", []) if r["training"]["seed"] == timing["training"]["seed"]), None)
            if evaluated and evaluated.get("provenance", {}).get("checkpoint_sha256") != timing["checkpoint_sha256"]:
                raise ValueError("Headline timing belongs to a different evaluated checkpoint.")
        report["headline_solver_timing"] = {key: value for key, value in timing.items() if key != "conditions"} | {"conditions": [{key: value for key, value in row.items() if key != "milliseconds"} for row in conditions]}
    from .extension_reporting import summarize_extensions
    report["extensions"] = summarize_extensions(root)
    report["key_results"] = key_results(report)
    return report


def paired_records(first, second, metric="success"):
    first = sorted(first, key=lambda row: row["training"]["seed"])
    second = sorted(second, key=lambda row: row["training"]["seed"])
    if [row["training"]["seed"] for row in first] != TRAINING_SEEDS or [row["training"]["seed"] for row in second] != TRAINING_SEEDS:
        return None
    for a, b in zip(first, second):
        if [row["seed"] for row in a["episodes"]] != [row["seed"] for row in b["episodes"]]:
            raise ValueError("Paired comparisons require identical episode seeds in the same order.")
    return paired_difference([metric_values(row, metric) for row in first],
                             [metric_values(row, metric) for row in second])


def comparisons(grouped):
    rows = []
    for identifier in sorted(grouped):
        reference = None
        if identifier.startswith("deployment/") and identifier.endswith("-int8"):
            reference = identifier.removesuffix("-int8")+"-float"
        elif identifier.startswith(("practice/", "help/", "adaptation/")) and not identifier.endswith("-0"):
            reference = identifier.rsplit("-", 1)[0]+"-0"
        elif identifier.startswith("safety/") and not identifier.endswith("-none"):
            reference = identifier.rsplit("-", 1)[0]+"-none"
        elif identifier == "solver/insert-state-flow-50-euler-2":
            reference = "solver/insert-state-flow-50-euler-8"
        elif identifier.startswith("student/"):
            first = grouped[identifier][0]["training"]
            reference = f"main/{first['task']}/state-flow-{first['count']}"
        elif identifier.startswith("main/") and "state-flow" in identifier:
            reference = identifier.replace("state-flow", "state-bc")
        if reference not in grouped:
            continue
        estimate = paired_records(grouped[identifier], grouped[reference])
        if estimate is not None:
            row = {"first": identifier, "second": reference, "metric": "success", "difference": estimate}
            if identifier.startswith("deployment/") and "-validation-" in identifier:
                row["accepted_for_serving"] = estimate["low"] >= -.05
                row["margin"] = .05
            rows.append(row)
            if identifier.startswith("safety/"):
                violation = paired_records(grouped[identifier], grouped[reference], "violation")
                rows.append({"first": identifier, "second": reference, "metric": "violation", "difference": violation})
    return rows


from .headlines import key_results, render_findings, render_student, render_table, render_variation


def render_report(root="results", check=False):
    root = Path(root)
    summary = summarize(root)
    text = json.dumps(summary, indent=2, allow_nan=False)+"\n"
    table = render_table(summary)
    findings = render_findings(summary)
    targets = [root/"summary.json", Path("web/public/data/summary.json")]
    for target in targets:
        if check:
            if target.read_text(encoding="utf-8") != text:
                raise ValueError("A generated result summary differs from the episode records.")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    blocks = [(Path("README.md"), "results", table), (Path("README.md"), "findings", findings),
              (Path("docs/evaluation.md"), "results", render_table(summary, full=True)),
              (Path("docs/evaluation.md"), "variation", render_variation(summary)),
              (Path("docs/generative-policies.md"), "student", render_student(summary))]
    for path, name, content in blocks:
        if not path.exists():
            continue
        document = path.read_text(encoding="utf-8")
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        if start not in document:
            continue
        before, remainder = document.split(start, 1)
        current, after = remainder.split(end, 1)
        if check:
            if current.strip() != content:
                raise ValueError(f"The {path.as_posix()} {name} table differs from the episode records.")
        else:
            path.write_text(before+start+"\n"+content+"\n"+end+after, encoding="utf-8")
    from .extension_reporting import render_extensions
    render_extensions(root, check=check)
    return {"complete_cells": summary["coverage"]["complete_cells"]}
