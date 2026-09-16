"""Execute the fixed noise protocol with restartable raw records."""

import os
import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from cobot.file_recovery import install

from cobot.studies import atomic_json

STUDY = "noise"
WORKERS = 3
DEVICE = "cuda"
BASE = Path("runs/extensions") / STUDY


def initialize(folder):
    """Restore the selected output folder in spawned workers."""
    global BASE
    BASE = Path(folder)
    install()


def train_seed(seed):
    from cobot.noise_practice import noise_practice

    return noise_practice(
        f"checkpoints/main/push/state-flow-50-{seed}/last.pt", BASE / "training" / str(seed)
    )


def evaluate_item(item):
    from cobot.noise_practice import evaluate_noise_practice

    return evaluate_noise_practice(**item)


def run(function, items, stage):
    began = time.perf_counter()
    pending = list(items)
    active = {}
    done = []
    results = {}
    with ProcessPoolExecutor(
        max_workers=WORKERS, initializer=initialize, initargs=(str(BASE),)
    ) as pool:
        while pending or active:
            while pending and len(active) < WORKERS:
                item = pending.pop(0)
                active[pool.submit(function, item)] = item
            finished, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in finished:
                item = active.pop(future)
                results[json.dumps(item, sort_keys=True, default=str)] = future.result()
                done.append(item)
            counts = {}
            for seed in [401, 809, 1601]:
                file = BASE / "training" / str(seed) / "metrics.json"
                if file.exists():
                    counts[seed] = len(json.loads(file.read_text())["episodes"])
            atomic_json(
                BASE / "status.json",
                {
                    "stage": stage,
                    "completed_conditions": len(done),
                    "total_conditions": len(items),
                    "active": list(active.values()),
                    "practice_episodes": counts,
                    "stage_wall_seconds": time.perf_counter() - began,
                },
            )
    return [results[json.dumps(item, sort_keys=True, default=str)] for item in items]


def evaluation_items(budget, split="validation", episodes=30):
    return [
        dict(
            checkpoint_path=str(BASE / "training" / str(seed) / f"episode-{budget}.pt"),
            output=str(BASE / split / f"{budget}-{seed}.json"),
            split=split,
            episodes=episodes,
        )
        for seed in [401, 809, 1601]
    ]


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path("configs/noise_practice.json").read_text())
    budgets = config["budgets"]
    run(train_seed, config["training_seeds"], "training")
    plan = [item for budget in budgets for item in evaluation_items(budget)]
    atomic_json(BASE / "validation-plan.json", {"conditions": plan})
    validation = run(evaluate_item, plan, "validation")
    scores = {
        budget: sum(
            (
                float(e["success"])
                for r in validation
                if r["settings"]["practice_budget"] == budget
                for e in r["episodes"]
            )
        )
        / 90
        for budget in budgets
    }
    choices = {
        budget: max([x for x in budgets if x <= budget], key=lambda x: (scores[x], -x))
        for budget in budgets
    }
    selection = {
        "validation_success": scores,
        "selected_episodes": choices,
        "selected_before_evaluation": True,
        "validation_sha256": {
            i["output"]: hashlib.sha256(Path(i["output"]).read_bytes()).hexdigest() for i in plan
        },
    }
    encoded = json.loads(json.dumps(selection))
    if (BASE / "selection.json").exists():
        assert json.loads((BASE / "selection.json").read_text()) == encoded
    else:
        atomic_json(BASE / "selection.json", selection)
    final = [
        item
        for budget in sorted(set(choices.values()))
        if budget
        for item in evaluation_items(budget, "evaluation", 100)
    ]
    atomic_json(
        BASE / "evaluation-plan.json",
        {
            "selection_sha256": hashlib.sha256((BASE / "selection.json").read_bytes()).hexdigest(),
            "conditions": final,
            "budget_zero": "Reuse the unchanged frozen main Flow records.",
        },
    )
    evaluated = run(evaluate_item, final, "frozen evaluation") if final else []
    baseline = []
    for seed in config["training_seeds"]:
        path = Path(f"results/episodes/main/push/state-flow-50-{seed}.json")
        record = json.loads(path.read_text())
        assert (
            record["provenance"]["checkpoint_sha256"]
            == hashlib.sha256(
                Path(f"checkpoints/main/push/state-flow-50-{seed}/last.pt").read_bytes()
            ).hexdigest()
        )
        record["settings"] = {**record.get("settings", {}), "practice_budget": 0}
        baseline.append(record)
    evaluated += baseline
    from cobot.metrics import hierarchical_interval, paired_difference

    summary = {}
    for budget in sorted(set(choices.values())):
        group = [r for r in evaluated if r["settings"]["practice_budget"] == budget]
        assert len(group) == 3 and all((len(r["episodes"]) == 100 for r in group))
        summary[budget] = {
            key: hierarchical_interval(
                [
                    [row[key] if row[key] is not None else float("nan") for row in r["episodes"]]
                    for r in group
                ]
            )
            for key in ["success", "jerk", "success_seconds"]
        }
    selected = choices[max(budgets)]
    first = [
        [float(e["success"]) for e in r["episodes"]]
        for r in evaluated
        if r["settings"]["practice_budget"] == selected
    ]
    second = [[float(e["success"]) for e in r["episodes"]] for r in baseline]
    delta = paired_difference(first, second)
    report = {
        "stage": "complete",
        "selection": selection,
        "summary": summary,
        "paired_selected_minus_base": delta,
        "promote_noise": delta["low"] > 0,
        "selected_final_episode": selected,
        "training_episodes": 3 * max(budgets),
        "all_budgets": budgets,
    }
    atomic_json(BASE / "summary.json", report)
    atomic_json(
        BASE / "status.json",
        {
            "stage": "complete",
            "promote_noise": report["promote_noise"],
            "selected_final_episode": selected,
        },
    )
    print(json.dumps(report), flush=True)


def execute(folder=None, workers=3, device="cuda"):
    global BASE, WORKERS, DEVICE
    if workers < 1:
        raise ValueError("Worker count must be positive.")
    BASE = Path(folder) if folder is not None else Path("runs/extensions") / STUDY
    BASE.mkdir(parents=True, exist_ok=True)
    WORKERS, DEVICE = workers, device
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    initialize(BASE)
    return main()
