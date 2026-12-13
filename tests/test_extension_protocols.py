"""Independent coverage and selection checks for the compact study records."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from cobot import extension_summaries as reports
from cobot.reporting import write_json

SEEDS = [401, 809, 1601]
SPLITS = json.loads(Path("configs/seeds.json").read_text())


@pytest.fixture(autouse=True)
def fast_intervals(monkeypatch):
    # Selection tests use point estimates; bootstrap behavior has its own tests.
    def estimate(values):
        mean = float(np.nanmean(values))
        return {"status": "measured", "mean": mean, "low": mean, "high": mean}
    monkeypatch.setattr(reports, "hierarchical_interval", estimate)
    monkeypatch.setattr(reports, "paired_difference", lambda a, b: estimate(np.asarray(a)-np.asarray(b)))


def record(group, seed, split, successes, settings, model, task="push", family="flow", count=50):
    n = 30 if split == "validation" else 100
    return {"id": f"{group}-{seed}", "group": group,
            "training": {"seed": seed, "task": task, "family": family, "count": count},
            "settings": {"split": split, **settings}, "provenance": {"checkpoint_sha256": model},
            "episodes": [{"seed": s, "success": i < successes, "steps": 200, "seconds": 10.,
                          "success_seconds": 10. if i < successes else None, "jerk": 1.,
                          "violation": False, "moving_violation": False, "success_25_seconds": i < successes}
                         for i, s in enumerate(SPLITS[split][:n])]}


def test_camera_selects_shared_validation_epoch_and_rejects_swapped_model(tmp_path):
    from cobot.camera_budget import load_budget
    budget = load_budget()
    recipe = json.loads(Path("configs/camera_recipe.json").read_text())
    document = {"budget": budget, "selection": {"epoch": 500}, "validation": [], "evaluation": [], "training_runs": []}
    for seed in SEEDS:
        document["training_runs"].append({"signature": {"seed": seed, "settings": recipe,
                                          "data_sha256": budget["training_manifest_sha256"], "steps_per_epoch": 485},
                                          "epochs": budget["max_epochs"], "steps": budget["max_updates_per_seed"],
                                          "skipped_steps": 0, "training_seconds": 100., "segments": []})
        for epoch in budget["checkpoint_epochs"]:
            document["validation"].append(record(f"reference-{epoch}-0.0", seed, "validation",
                24 if epoch in [500, 1000] else 18, {"source": "reference", "camera_shift_m": 0., "epoch": epoch}, f"camera-{epoch}-{seed}"))
        for source in ["reference", "original"]:
            for shift in [0., .03, .06, .09]:
                epoch = 500 if source == "reference" else None
                row = record(f"{source}-{epoch}-{shift}", seed, "evaluation", 80 if epoch else 50,
                    {"source": source, "camera_shift_m": shift, "epoch": epoch},
                    f"camera-{epoch}-{seed}", count=200)
                document["evaluation"].append(row)
                if source == "original" and shift == 0:
                    write_json(tmp_path/f"episodes/image-trainable/push-{seed}.json", row)
    summary = reports.summarize_camera(document, tmp_path)
    assert summary["epoch"] == 500
    assert len(summary["comparisons"]) == 4
    changed = copy.deepcopy(document)
    changed["training_runs"][0]["epochs"] = 999
    with pytest.raises(ValueError, match="common budget"):
        reports.summarize_camera(changed, tmp_path)
    changed = copy.deepcopy(document)
    changed["budget"]["checkpoint_epochs"].append(2000)
    with pytest.raises(ValueError, match="epoch amendment"):
        reports.summarize_camera(changed, tmp_path)
    changed = copy.deepcopy(document)
    changed["evaluation"][0]["provenance"]["checkpoint_sha256"] = "different"
    with pytest.raises(ValueError, match="validation-selected"):
        reports.summarize_camera(changed, tmp_path)
    changed = copy.deepcopy(document)
    changed["selection"]["epoch"] = 1000
    with pytest.raises(ValueError, match="validation-only"):
        reports.summarize_camera(changed, tmp_path)


def test_integer_margin_trigger_and_packed_model_identity(tmp_path):
    document = {"selection": [], "validation": [], "evaluation": [], "refinement_runs": [], "hardware": "Test CPU"}
    for task, family, selected in [("insert", "flow", 6), ("push", "act", 4)]:
        scores = {0: 27, 8: 27, 6: 27, 4: 15 if task == "insert" else 27}
        refined = [False, True] if task == "insert" else [False]
        document["selection"].append({"task": task, "family": family, "float_validation_success": .9,
                                      "within_margin": True, "bits": selected, "refined": False, "success": .9})
        for seed in SEEDS:
            if task == "insert":
                document["refinement_runs"].append({"training": {"task": task, "seed": seed}, "steps": 2000, "training_seconds": 2.})
            for split in ["validation", "evaluation"]:
                for bits in ([0, 8, 6, 4] if split == "validation" else [0, selected]):
                    for refinement in refined if bits == 4 and split == "validation" else [False]:
                        group = f"{task}-{family}-{bits}-{refinement}"
                        row = record(group, seed, split, (21 if refinement else scores[bits]) if split == "validation" else 90,
                            {"weight_bits": bits, "refinement": refinement}, f"base-{task}-{seed}", task, family)
                        if bits:
                            row["provenance"]["integer_model_sha256"] = f"packed-{task}-{seed}-{bits}-{refinement}"
                        row["precision"] = {"bits": bits, "packed_weight_bytes": 100}
                        document[split].append(row)
                        if split == "evaluation" and bits == 0:
                            target = f"episodes/solver/insert-state-flow-50-{seed}-euler-2.json" if task == "insert" else f"episodes/main/push/state-act-50-{seed}.json"
                            write_json(tmp_path/target, row)
    summary = reports.summarize_integer(document, tmp_path)
    assert [r["bits"] for r in summary["selection"]] == [6, 4]
    assert summary["cost"]["refinement_runs"] == 3
    changed = copy.deepcopy(document)
    next(r for r in changed["evaluation"] if r["settings"]["weight_bits"])["provenance"]["integer_model_sha256"] = "different"
    with pytest.raises(ValueError, match="validation-selected"):
        reports.summarize_integer(changed, tmp_path)
    changed = copy.deepcopy(document)
    changed["refinement_runs"].pop()
    with pytest.raises(ValueError, match="training records"):
        reports.summarize_integer(changed, tmp_path)


def test_noisy_expert_full_grid_costs_and_nominal_pairing(tmp_path):
    config = json.loads(Path("configs/noisy_experts.json").read_text())
    changes = json.loads(Path("configs/perturbations.json").read_text())
    choices = {"50": .15, "200": .05}
    document = {"selection": choices, "validation": [], "evaluation": [], "datasets": [], "training_runs": []}
    for level in config["noise_standard_deviations"]:
        attempts = [{"seed": s, "success": True, "wall_seconds": 1.} for s in SPLITS["data"][:200]]
        document["datasets"].append({"noise_std": level, "manifest": {"seeds": SPLITS["data"][:200]}, "attempts": attempts})
        for count in [50, 200]:
            for seed in SEEDS:
                model = f"noisy-{level}-{count}-{seed}"
                document["training_runs"].append({"noise_std": level, "config": {"count": count, "seed": seed},
                    "steps": 10000, "checkpoint_sha256": model, "training_seconds": 2., "hardware": "Test GPU"})
                for change in config["validation_conditions"]:
                    key = str(sorted(change.items()))
                    document["validation"].append(record(f"{level}-{count}-{key}", seed, "validation",
                        24 if level == choices[str(count)] else 18,
                        {"count": count, "noise_std": level, "perturbation": change}, model, count=count))
    conditions = ["nominal", "barrier", "path"]
    for axis in config["evaluation_axes"]:
        neutral = 1 if axis.endswith("multiplier") else 0
        conditions += [f"{axis}-{v}" for v in changes[axis] if v != neutral]
    for count in [50, 200]:
        for source in ["original", "noisy"]:
            level = choices[str(count)] if source == "noisy" else 0
            for seed in SEEDS:
                model = f"{source}-{level}-{count}-{seed}"
                for condition in conditions:
                    row = record(f"{source}-{level}-{count}-{condition}", seed, "evaluation", 80 if source == "noisy" else 60,
                        {"source": source, "count": count, "noise_std": level, "condition": condition}, model, count=count)
                    document["evaluation"].append(row)
                    if source == "original":
                        if condition == "nominal":
                            write_json(tmp_path/f"episodes/main/push/state-flow-{count}-{seed}.json", row)
                        elif count == 50 and condition not in ["barrier", "path"]:
                            write_json(tmp_path/f"episodes/perturbation/push-state-flow-50-{seed}-{condition}.json", row)
    for seed in SEEDS:
        write_json(tmp_path/f"episodes/main/push/state-act-50-{seed}.json",
                   record(f"act-{seed}", seed, "evaluation", 90, {}, f"act-{seed}", family="act"))
    summary = reports.summarize_noisy(document, tmp_path)
    assert summary["selection"] == choices
    assert summary["live_promotion"]["qualifies"]
    assert summary["live_promotion"]["default"] == "act"
    assert len(summary["comparisons"]) == 36
    assert summary["cost"]["training_runs"] == 18
    assert summary["cost"]["collection_worker_seconds"] == 600
    changed = copy.deepcopy(document)
    changed["training_runs"][0]["checkpoint_sha256"] = "different"
    with pytest.raises(ValueError, match="training checkpoint"):
        reports.summarize_noisy(changed, tmp_path)
    changed = copy.deepcopy(document)
    changed["evaluation"].pop()
    with pytest.raises(ValueError, match="training seeds"):
        reports.summarize_noisy(changed, tmp_path)

    changed = copy.deepcopy(document)
    changed["datasets"].pop()
    with pytest.raises(ValueError, match="every noise level"):
        reports.summarize_noisy(changed, tmp_path)
