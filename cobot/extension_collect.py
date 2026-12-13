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


def collect_noisy_study(folder, root=Path("results")):
    folder, selection, document = begin(folder, "noisy-experts")
    document["selection"] = selection["choices"]
    document["training_runs"] = []
    import torch
    config = read_json("configs/noisy_experts.json")
    for level in config["noise_standard_deviations"]:
        for count in config["counts"]:
            for seed in SEEDS:
                training = folder / "training" / f"{level}-{count}-{seed}"
                path = training / "last.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                document["training_runs"].append({"noise_std": level, **read_json(training / "metrics.json"),
                    "checkpoint_sha256": digest(path), "data_manifest_sha256": checkpoint["data_manifest_sha256"],
                    "training_code_sha256": checkpoint["training_code_sha256"], "optimizer": checkpoint["optimizer_config"]})
    document["datasets"] = []
    for level in read_json("configs/noisy_experts.json")["noise_standard_deviations"]:
        data = folder / "data" / str(level) / "push"
        document["datasets"].append({"noise_std": level, "manifest": read_json(data / "manifest.json"),
                                      "attempts": read_json(data / "attempts.json")["attempts"]})
    for split in ["validation", "evaluation"]:
        for item in read_json(folder / (split + "-plan.json"))["conditions"]:
            path = item.get("reuse", item["output"])
            if item.get("mode"):
                settings = read_json(path)["settings"]
            else:
                settings = {"split": split, "episodes": item["episodes"], "perturbation": item["perturbation"], "steps": 8, "execute": 4}
            settings = {**settings, "noise_std": item["noise_std"], "count": item["count"],
                        "source": item["group"], "condition": item["condition_key"]}
            group = f"{item['group']}-{item['noise_std']}-{item['count']}-{item['condition_key']}"
            add(document, split, path, group, settings)
    write_json(Path(root) / "extensions/noisy-experts.json", document)
    return {split: len(document[split]) for split in ["validation", "evaluation"]}


def collect_camera_study(folder, root=Path("results")):
    folder, selection, document = begin(folder, "camera-recipe")
    document["selection"] = {"epoch": selection["epoch"]}
    document["budget"] = read_json("configs/camera_budget.json")
    document["training_runs"] = []
    for seed in SEEDS:
        run = read_json(folder / "training" / str(seed) / "metrics.json")
        document["training_runs"].append(run)
    for split in ["validation", "evaluation"]:
        for item in read_json(folder / (split + "-plan.json"))["conditions"]:
            source = "original" if item.get("original") else "reference"
            settings = {"split": split, "episodes": 30 if split == "validation" else 100,
                        "source": source, "camera_shift_m": item["shift"], "epoch": item.get("epoch"), "steps": 8, "execute": 4}
            group = f"{source}-{item.get('epoch')}-{item['shift']}"
            add(document, split, item["args"]["output"], group, settings)
    for seed in SEEDS:
        add(document, "evaluation", Path(root) / f"episodes/image-trainable/push-{seed}.json", "original-None-0",
            {"split": "evaluation", "episodes": 100, "source": "original", "camera_shift_m": 0, "epoch": None, "steps": 8, "execute": 4})
    write_json(Path(root) / "extensions/camera-recipe.json", document)
    return {split: len(document[split]) for split in ["validation", "evaluation"]}


def collect_integer_study(folder, root=Path("results")):
    folder, selection, document = begin(folder, "integer-arithmetic")
    document["selection"] = selection["choices"]
    document["calibrations"] = []
    document["refinement_runs"] = [read_json(path) for path in sorted((folder / "refinement").glob("*/metrics.json"))]
    document["hardware"] = "Intel Core i7-1165G7, two single-thread CPU workers"
    for model in read_json("configs/integer_arithmetic.json")["models"]:
        for seed in SEEDS:
            document["calibrations"].append(read_json(folder / "calibration" / f"{model['task']}-{model['family']}-{seed}" / "calibration.json"))
    for split in ["validation", "evaluation"]:
        for item in read_json(folder / (split + "-plan.json"))["conditions"]:
            raw = read_json(item["args"]["output"])
            settings = {"split": split, "episodes": 30 if split == "validation" else 100,
                        "weight_bits": item["bits"], "refinement": item["refined"],
                        "steps": 2 if item["family"] == "flow" else 8, "execute": 4}
            group = f"{item['task']}-{item['family']}-{item['bits']}-{item['refined']}"
            add(document, split, item["args"]["output"], group, settings, {"precision": raw.get("precision")})
    for model in read_json("configs/integer_arithmetic.json")["models"]:
        task, family = model["task"], model["family"]
        for seed in SEEDS:
            relative = f"episodes/solver/insert-state-flow-50-{seed}-euler-2.json" if family == "flow" else f"episodes/main/push/state-act-50-{seed}.json"
            add(document, "evaluation", Path(root) / relative, f"{task}-{family}-0-False",
                {"split": "evaluation", "episodes": 100, "weight_bits": 0, "refinement": False,
                 "steps": model["solver_steps"], "execute": 4}, {"precision": None})
    write_json(Path(root) / "extensions/integer-arithmetic.json", document)
    return {split: len(document[split]) for split in ["validation", "evaluation"]}
