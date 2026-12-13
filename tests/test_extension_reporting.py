"""Reject changes to selected settings and matched primary safety outcomes."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from cobot.extension_reporting import check_episode_identity
from cobot.extension_summaries import summarize_noise
from cobot.reporting import write_json

from cobot.extension_reporting import summarize_path


def test_path_report_rejects_changed_selection_and_primary_outcome():
    document = json.loads(Path("results/extensions/path-safety.json").read_text())
    changed = copy.deepcopy(document)
    changed["selection"]["horizon"] = .1
    with pytest.raises(ValueError, match="validation-only"):
        summarize_path(changed)
    changed = copy.deepcopy(document)
    baseline = next(row for row in changed["evaluation"] if row["group"] == "none")
    baseline["episodes"][0]["success"] = not baseline["episodes"][0]["success"]
    with pytest.raises(ValueError, match="primary safety outcome"):
        summarize_path(changed)


def test_noise_budget_selection_and_frozen_episode_pairing(tmp_path):
    splits = json.loads(Path("configs/seeds.json").read_text())
    config = json.loads(Path("configs/noise_practice.json").read_text())
    names = ["noise_practice.py", "practice.py", "env.py", "tasks.py", "policies.py", "solvers.py"]
    code = hashlib.sha256(b"".join((Path("cobot") / name).read_bytes() for name in names)).hexdigest()
    budgets = config["budgets"]
    document = {"hardware": "Test CPU", "validation": [], "evaluation": [], "training_runs": [],
                "selection": {str(b): min(b, 100) for b in budgets}}
    for training_seed in [401, 809, 1601]:
        def record(budget, split, successes):
            n = 30 if split == "validation" else 100
            return {"id": f"{budget}-{training_seed}", "group": str(budget),
                    "training": {"seed": training_seed}, "provenance": {"checkpoint_sha256": "a" * 64},
                    "settings": {"split": split, "practice_budget": budget, "steps": config["solver_steps"], "execute": config["execute"], "solver": "euler"}, "episodes": [
                        {"seed": seed, "success": i < successes, "steps": 200, "seconds": 10.,
                         "success_seconds": 10. if i < successes else None, "jerk": 1.}
                        for i, seed in enumerate(splits[split][:n])]}
        for budget in budgets:
            document["validation"].append(record(budget, "validation", 15 if budget == 0 else 21))
        base = record(0, "evaluation", 60)
        document["evaluation"].extend([base, record(100, "evaluation", 80)])
        write_json(tmp_path / f"episodes/main/push/state-flow-50-{training_seed}.json", base)
        document["training_runs"].append({"training": {"seed": training_seed}, "base_unchanged": True,
            "signature": {"base_sha256": "a" * 64, "settings": config, "code_sha256": code}, "updates": 100,
            "episodes": [{"seed": config["first_practice_seed"] + i, "seconds": 10.} for i in range(2000)]})
    result = summarize_noise(document, tmp_path)
    assert result["promote"]
    assert [row["selected_checkpoint"] for row in result["curve"]] == [0, 100, 100, 100, 100, 100]
    assert result["cost"]["total_episodes"] == 6000
    changed = copy.deepcopy(document)
    changed["selection"]["2000"] = 2000
    with pytest.raises(ValueError, match="validation selection"):
        summarize_noise(changed, tmp_path)
    changed = copy.deepcopy(document)
    changed["evaluation"][1]["episodes"].reverse()
    with pytest.raises(ValueError, match="fixed split"):
        check_episode_identity(changed)
    changed = copy.deepcopy(document)
    changed["training_runs"][0]["base_unchanged"] = False
    with pytest.raises(ValueError, match="frozen policy"):
        summarize_noise(changed, tmp_path)

    changed = copy.deepcopy(document)
    changed["evaluation"][1]["provenance"]["checkpoint_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="validation-selected checkpoint"):
        summarize_noise(changed, tmp_path)


def test_camera_headline_requires_clear_nominal_paired_gain():
    from cobot.headlines import key_results
    summary = {"cells": [], "extensions": {"camera_recipe": {"comparisons": [
        {"camera_shift_m": 0, "original": {"success": {"mean": .3, "low": .2, "high": .4}},
         "reference": {"success": {"mean": .6, "low": .5, "high": .7}},
         "paired_difference": {"success": {"mean": .3, "low": .1, "high": .5}}},
        {"camera_shift_m": .03, "paired_difference": {"success": {"mean": .4, "low": .2, "high": .6}}}
    ]}}}
    assert key_results(summary)[0]["capability"] == "Learning from images"
    summary["extensions"]["camera_recipe"]["comparisons"][0]["paired_difference"]["success"]["low"] = 0
    assert key_results(summary) == []
