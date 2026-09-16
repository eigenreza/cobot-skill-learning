"""Reject frozen-selection and provenance changes in practice reports."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from cobot.extension_reporting import SEEDS
from cobot.extension_summaries import summarize_noise
import cobot.noise_practice as noise_module


@pytest.fixture
def practice_document():
    config = json.loads(Path("configs/noise_practice.json").read_text())
    splits = json.loads(Path("configs/seeds.json").read_text())
    names = ["noise_practice.py", "practice.py", "env.py", "tasks.py", "policies.py", "solvers.py"]
    code = hashlib.sha256(b"".join(Path(noise_module.__file__).with_name(name).read_bytes() for name in names)).hexdigest()
    document = {"validation": [], "evaluation": [], "training_runs": [],
                "selection": {str(b): 0 if b == 0 else 100 for b in config["budgets"]},
                "hardware": "Synthetic test fixture", "recovery_overhead": None}
    for seed in SEEDS:
        original = json.loads(Path(f"results/episodes/main/push/state-flow-50-{seed}.json").read_text())
        base = {"id": f"0-{seed}", "group": "0", "training": original["training"],
                "settings": {"split": "evaluation", "practice_budget": 0, "steps": 8,
                             "execute": 4, "solver": "euler"},
                "provenance": original["provenance"], "episodes": original["episodes"]}
        document["evaluation"].append(base)
        for budget, successes in zip(config["budgets"], [15, 18, 18, 17, 16, 15], strict=True):
            record = {"id": f"{budget}-{seed}", "group": str(budget), "training": original["training"],
                      "settings": {"split": "validation", "practice_budget": budget,
                                   "steps": 8, "execute": 4, "solver": "euler"},
                      "provenance": {"checkpoint_sha256": f"synthetic-{budget}-{seed}"},
                      "episodes": [{"seed": value, "success": i < successes, "jerk": 1.,
                                    "success_seconds": 1. if i < successes else None}
                                   for i, value in enumerate(splits["validation"][:30])]}
            document["validation"].append(record)
            if budget == 100:
                final = copy.deepcopy(record)
                final["settings"]["split"] = "evaluation"
                final["episodes"] = [{"seed": value, "success": i < 80, "jerk": 1.,
                                      "success_seconds": 1. if i < 80 else None}
                                     for i, value in enumerate(splits["evaluation"][:100])]
                document["evaluation"].append(final)
        document["training_runs"].append({"training": original["training"], "base_unchanged": True,
            "signature": {"base_sha256": original["provenance"]["checkpoint_sha256"],
                          "code_sha256": code, "settings": config}, "updates": 0,
            "episodes": [{"seed": value, "seconds": .2} for value in
                         range(config["first_practice_seed"], config["first_practice_seed"] + max(config["budgets"]))]})
    return document


def test_practice_selection_uses_validation_and_earlier_ties(practice_document):
    summary = summarize_noise(practice_document)
    assert [row["selected_checkpoint"] for row in summary["curve"]] == [0, 100, 100, 100, 100, 100]
    assert summary["cost"]["total_episodes"] == 6000
    assert summary["coverage"] == {"validation_conditions": 18, "evaluation_conditions": 6}


@pytest.mark.parametrize("change, message", [
    ("selection", "validation selection"),
    ("sampler", "sampler settings"),
    ("model", "selected checkpoint"),
    ("training", "training inputs"),
    ("baseline", "original outcomes"),
])
def test_practice_report_rejects_changed_protocol(practice_document, change, message):
    document = practice_document
    if change == "selection":
        document["selection"]["2000"] = 250
    elif change == "sampler":
        document["evaluation"][1]["settings"]["steps"] = 2
    elif change == "model":
        document["evaluation"][1]["provenance"]["checkpoint_sha256"] = "different"
    elif change == "training":
        document["training_runs"][0]["signature"]["code_sha256"] = "different"
    elif change == "baseline":
        row = document["evaluation"][0]["episodes"][0]
        row["success"] = not row["success"]
    with pytest.raises(ValueError, match=message):
        summarize_noise(document)
