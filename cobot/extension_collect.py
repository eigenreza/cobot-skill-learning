"""Collect compact records for fixed additional study protocols."""

import hashlib

from pathlib import Path

from .extension_reporting import PATH_SCALARS, SEEDS, compact_record

from .reporting import SCALARS, read_json, write_json

FIELDS = SCALARS | PATH_SCALARS

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def begin(folder, kind):
    folder = Path(folder)
    if read_json(folder / "status.json")["stage"] != "complete":
        raise ValueError("Study results are incomplete.")
    selection = read_json(folder / "selection.json")
    for path, expected in selection["validation_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Validation record changed after selection.")
    return folder, selection, {"kind": kind, "selection_sha256": digest(folder / "selection.json"),
                               "validation": [], "evaluation": []}

def add(document, split, path, group, settings, extras=None):
    seed = read_json(path)["training"]["seed"]
    record = compact_record(path, f"{group}-{seed}", group, FIELDS, settings)
    record.update(extras or {})
    document[split].append(record)

def collect_noise_study(folder, root=Path("results")):
    folder, selection, document = begin(folder, "noise-practice")
    document["selection"] = selection["selected_episodes"]
    document["training_runs"] = []
    for split in ["validation", "evaluation"]:
        for item in read_json(folder / (split + "-plan.json"))["conditions"]:
            settings = read_json(item["output"])["settings"]
            add(document, split, item["output"], str(settings["practice_budget"]), settings)
    for seed in SEEDS:
        path = Path(root) / f"episodes/main/push/state-flow-50-{seed}.json"
        add(document, "evaluation", path, "0", {"split": "evaluation", "episodes": 100, "practice_budget": 0,
                                                  "steps": 8, "execute": 4, "solver": "euler"})
        run = read_json(folder / "training" / str(seed) / "metrics.json")
        document["training_runs"].append({key: run[key] for key in ["signature", "training", "episodes", "updates", "base_unchanged", "wall_seconds"]})
    overhead = folder / "recovery-overhead.json"
    recovery = read_json(overhead) if overhead.exists() else None
    document["recovery_overhead"] = None if recovery is None else {
        key: recovery[key] for key in ["recomputed_completed_episodes",
                                       "discarded_partial_episodes_upper_bound",
                                       "discarded_work_seconds"]}
    if recovery is not None:
        document["recovery_overhead"]["process_suspension_seconds"] = recovery["review_pause_wall_seconds"]
    document["hardware"] = "Intel Core i7-1165G7, three single-thread CPU workers"
    write_json(Path(root) / "extensions/noise-practice.json", document)
    return {split: len(document[split]) for split in ["validation", "evaluation"]}
