"""Validate the shared camera cap without changing the original training schedule."""

import hashlib
import json
from pathlib import Path


def load_budget():
    budget = json.loads(Path("configs/camera_budget.json").read_text())
    recipe_path = Path("configs/camera_recipe.json")
    recipe = json.loads(recipe_path.read_text())
    if hashlib.sha256(recipe_path.read_bytes()).hexdigest() != budget["recipe_config_sha256"]:
        raise ValueError("Camera budget belongs to a different training recipe.")
    if (budget["learning_rate_schedule_epochs"] != recipe["epochs"]
            or budget["max_epochs"] > recipe["epochs"]
            or budget["max_updates_per_seed"] != budget["max_epochs"] * budget["steps_per_epoch"]
            or budget["checkpoint_epochs"] != sorted(set(budget["checkpoint_epochs"]))
            or budget["checkpoint_epochs"][-1] != budget["max_epochs"]
            or not set(budget["checkpoint_epochs"]) <= set(recipe["checkpoint_epochs"])):
        raise ValueError("Camera cap or checkpoints are inconsistent with the original recipe.")
    return budget


def check_training_run(run, budget):
    signature = run["signature"]
    recipe = json.loads(Path("configs/camera_recipe.json").read_text())
    if (run["epochs"] != budget["max_epochs"] or run["steps"] != budget["max_updates_per_seed"]
            or signature["steps_per_epoch"] != budget["steps_per_epoch"]
            or signature["settings"] != recipe
            or signature["data_sha256"] != budget["training_manifest_sha256"]):
        raise ValueError("Camera training did not reach the declared common budget with unchanged inputs.")
