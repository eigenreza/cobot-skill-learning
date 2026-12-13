"""Execute the fixed camera protocol with restartable raw records."""

import os
import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from cobot.file_recovery import install

from cobot.studies import atomic_json

STUDY = "camera"
WORKERS = 3
DEVICE = "cuda"
BASE = Path("runs/extensions") / STUDY
SEEDS = [401, 809, 1601]


def initialize(folder):
    """Restore the selected output folder in spawned workers."""
    global BASE
    BASE = Path(folder)
    install()


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def work(item):
    if item.get("original"):
        from cobot.studies import evaluate_condition

        evaluate_condition(item["args"])
        return read(item["args"]["output"])
    from cobot.camera_training import evaluate_camera

    return evaluate_camera(**item["args"])


def run(items, stage):
    began = time.perf_counter()
    pending = list(enumerate(items))
    active = {}
    done = {}
    with ProcessPoolExecutor(
        max_workers=WORKERS, initializer=initialize, initargs=(str(BASE),)
    ) as pool:
        while pending or active:
            while pending and len(active) < WORKERS:
                index, item = pending.pop(0)
                active[pool.submit(work, item)] = (index, item)
            ready, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in ready:
                index, item = active.pop(future)
                done[index] = future.result()
            atomic_json(
                BASE / "status.json",
                {
                    "stage": stage,
                    "complete_conditions": len(done),
                    "total_conditions": len(items),
                    "active": [i[1] for i in active.values()],
                    "wall_seconds": time.perf_counter() - began,
                },
            )
    return [done[i] for i in range(len(items))]


def item(epoch, seed, split="validation", shift=0.0):
    return dict(
        epoch=epoch,
        seed=seed,
        shift=shift,
        args=dict(
            checkpoint_path=str(BASE / "training" / str(seed) / f"epoch-{epoch}.pt"),
            output=str(BASE / split / f"{epoch}-{seed}-{shift}.json"),
            split=split,
            episodes=30 if split == "validation" else 100,
            shift=shift,
            record=split == "evaluation",
        ),
    )


def main():
    from .camera_budget import load_budget, check_training_run
    settings = read("configs/camera_recipe.json")
    budget = load_budget()
    assert SEEDS == budget["training_seeds"]
    for seed in SEEDS:
        run_record = read(BASE / "training" / str(seed) / "metrics.json")
        assert run_record["signature"]["seed"] == seed
        check_training_run(run_record, budget)
    plan = [item(epoch, seed) for epoch in budget["checkpoint_epochs"] for seed in SEEDS]
    atomic_json(BASE / "validation-plan.json", {"conditions": plan})
    records = run(plan, "camera validation")
    scores = {
        epoch: sum(
            (
                float(e["success"])
                for i, r in zip(plan, records)
                if i["epoch"] == epoch
                for e in r["episodes"]
            )
        )
        / 90
        for epoch in budget["checkpoint_epochs"]
    }
    chosen = max(scores, key=lambda epoch: (scores[epoch], -epoch))
    selection = {
        "epoch": chosen,
        "scores": scores,
        "selected_before_evaluation": True,
        "validation_sha256": {i["args"]["output"]: digest(i["args"]["output"]) for i in plan},
    }
    selection = json.loads(json.dumps(selection))
    if (BASE / "selection.json").exists():
        assert read(BASE / "selection.json") == selection
    else:
        atomic_json(BASE / "selection.json", selection)
    final = [
        item(chosen, seed, "evaluation", shift)
        for shift in settings["camera_shift_m"]
        for seed in SEEDS
    ]
    for shift in settings["camera_shift_m"]:
        if shift == 0:
            continue
        for seed in SEEDS:
            label = f"original-{seed}-{shift}"
            final.append(
                dict(
                    original=True,
                    seed=seed,
                    shift=shift,
                    args=dict(
                        id=label,
                        kind="perturbation",
                        checkpoint=f"checkpoints/studies/image-trainable/push-{seed}/last.pt",
                        output=str(BASE / "evaluation" / (label + ".json")),
                        split="evaluation",
                        episodes=100,
                        perturbation={"camera_shift_m": shift},
                    ),
                )
            )
    atomic_json(
        BASE / "evaluation-plan.json",
        {"conditions": final, "selection_sha256": digest(BASE / "selection.json")},
    )
    evaluated = run(final, "camera frozen evaluation")
    baseline = []
    for seed in SEEDS:
        r = read(f"results/episodes/image-trainable/push-{seed}.json")
        assert r["provenance"]["checkpoint_sha256"] == digest(
            f"checkpoints/studies/image-trainable/push-{seed}/last.pt"
        )
        baseline.append(r)
    from cobot.metrics import hierarchical_interval, paired_difference

    comparisons = []
    for shift in settings["camera_shift_m"]:
        groups = {
            kind: [
                r
                for i, r in zip(final, evaluated)
                if i["shift"] == shift and bool(i.get("original")) == (kind == "original")
            ]
            for kind in ["reference", "original"]
        }
        if shift == 0:
            groups["original"] = baseline
        row = {"camera_shift_m": shift, "epoch": chosen}
        for metric in ["success", "jerk", "success_seconds"]:
            vals = {
                kind: [
                    [
                        float(e[metric]) if e[metric] is not None else float("nan")
                        for e in r["episodes"]
                    ]
                    for r in rows
                ]
                for kind, rows in groups.items()
            }
            row[metric] = {
                **{name: hierarchical_interval(v) for name, v in vals.items()},
                "paired_difference": paired_difference(vals["reference"], vals["original"]),
            }
        comparisons.append(row)
    atomic_json(
        BASE / "summary.json",
        {
            "stage": "complete",
            "selection": selection,
            "comparisons": comparisons,
            "recorded_only": True,
        },
    )
    atomic_json(BASE / "status.json", {"stage": "complete", "epoch": chosen})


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
    from .camera_training import train_camera

    from .camera_budget import load_budget
    budget = load_budget()
    for seed in SEEDS:
        train_camera(BASE / "training" / str(seed), "configs/camera_recipe.json", seed, device,
                     max_steps=budget["max_updates_per_seed"])
    return main()
