"""Execute the fixed safety protocol with restartable raw records."""

import os
import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from cobot.file_recovery import install

from cobot.studies import atomic_json

STUDY = "safety"
WORKERS = 3
DEVICE = "cuda"
BASE = Path("runs/extensions") / STUDY


def initialize(folder):
    """Restore the selected output folder in spawned workers."""
    global BASE
    BASE = Path(folder)
    install()


def work(item):
    from cobot.path_safety import evaluate_path_safety

    return evaluate_path_safety(**item)


def items(mode, horizon=0.5, stop=0.25, split="validation", episodes=30):
    return [
        dict(
            checkpoint_path=f"checkpoints/main/push/state-flow-50-{seed}/last.pt",
            output=str(BASE / split / f"{mode}-{horizon}-{stop}-{seed}.json"),
            mode=mode,
            split=split,
            episodes=episodes,
            prediction_seconds=horizon,
            stop_seconds=stop,
        )
        for seed in [401, 809, 1601]
    ]


def run(plan, stage):
    began = time.perf_counter()
    finished = 0
    pending = list(plan)
    active = {}
    records = {}
    with ProcessPoolExecutor(
        max_workers=WORKERS, initializer=initialize, initargs=(str(BASE),)
    ) as pool:
        while pending or active:
            while pending and len(active) < WORKERS:
                item = pending.pop(0)
                active[pool.submit(work, item)] = item
            done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                item = active.pop(future)
                records[item["output"]] = future.result()
                finished += 1
            state = {
                "stage": stage,
                "complete_conditions": finished,
                "total_conditions": len(plan),
                "active": [i["output"] for i in active.values()],
                "wall_seconds": time.perf_counter() - began,
            }
            atomic_json(BASE / "status.json", state)
    return [records[i["output"]] for i in plan]


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path("configs/path_safety.json").read_text())
    validation = []
    for mode in ["none", "classic", "barrier"]:
        validation += items(mode)
    for horizon in protocol["horizons_seconds"]:
        for stop in protocol["stop_thresholds_seconds"]:
            validation += items("path", horizon, stop)
    atomic_json(BASE / "validation-plan.json", {"conditions": validation})
    records = run(validation, "validation")
    scores = []
    for start in range(0, len(records), 3):
        group = records[start : start + 3]
        settings = group[0]["settings"]
        rows = [e for g in group for e in g["episodes"]]
        scores.append(
            {
                "mode": settings["mode"],
                "horizon": settings["prediction_seconds"],
                "stop": settings["stop_seconds"],
                **{
                    key: sum((float(e[key]) for e in rows)) / len(rows)
                    for key in [
                        "success",
                        "violation",
                        "moving_violation",
                        "success_25_seconds",
                        "emergency_retreat_steps",
                    ]
                },
            }
        )
    baseline = next((r for r in scores if r["mode"] == "barrier"))
    options = [r for r in scores if r["mode"] == "path"]
    eligible = [r for r in options if r["violation"] <= baseline["violation"] + 1e-12]
    if eligible:
        chosen = max(eligible, key=lambda r: (r["success"], r["horizon"], -r["stop"]))
    else:
        chosen = max(
            options, key=lambda r: (-r["violation"], r["success"], r["horizon"], -r["stop"])
        )
    selection = {
        "chosen": chosen,
        "validation": scores,
        "selected_before_evaluation": True,
        "validation_sha256": {
            i["output"]: hashlib.sha256(Path(i["output"]).read_bytes()).hexdigest()
            for i in validation
        },
    }
    if (BASE / "selection.json").exists():
        assert json.loads((BASE / "selection.json").read_text()) == selection
    else:
        atomic_json(BASE / "selection.json", selection)
    final = []
    for mode in ["none", "classic", "barrier"]:
        final += items(mode, split="evaluation", episodes=100)
    final += items("path", chosen["horizon"], chosen["stop"], "evaluation", 100)
    atomic_json(
        BASE / "evaluation-plan.json",
        {
            "selection_sha256": hashlib.sha256((BASE / "selection.json").read_bytes()).hexdigest(),
            "conditions": final,
        },
    )
    evaluated = run(final, "frozen evaluation")
    keys = [
        "seed",
        "success",
        "seconds",
        "success_seconds",
        "minimum_distance",
        "violation",
        "infeasible_steps",
        "prediction_error_steps",
        "steps",
        "human_path",
        "speed_scale",
        "jerk",
    ]
    for result in evaluated:
        if result["settings"]["mode"] == "path":
            continue
        mode = result["settings"]["mode"]
        seed = result["training"]["seed"]
        original = json.loads(
            Path(f"results/episodes/safety/push-state-flow-50-{seed}-{mode}.json").read_text()
        )
        assert original["provenance"]["checkpoint_sha256"] == result["checkpoint_sha256"]
        for a, b in zip(original["episodes"], result["episodes"], strict=True):
            different = {k: [a[k], b[k]] for k in keys if a[k] != b[k]}
            assert not different, (mode, seed, a["seed"], different)
    from cobot.metrics import hierarchical_interval, paired_difference

    summary = {}
    for mode in ["none", "classic", "barrier", "path"]:
        group = [r for r in evaluated if r["settings"]["mode"] == mode]
        summary[mode] = {
            key: hierarchical_interval(
                [
                    [e[key] if e[key] is not None else float("nan") for e in r["episodes"]]
                    for r in group
                ]
            )
            for key in [
                "success",
                "violation",
                "moving_violation",
                "success_25_seconds",
                "minimum_distance",
                "success_seconds",
                "infeasible_steps",
                "prediction_error_steps",
                "emergency_retreat_steps",
                "replans",
            ]
        }

    def values(mode, key):
        return [
            [float(e[key]) for e in r["episodes"]]
            for r in evaluated
            if r["settings"]["mode"] == mode
        ]

    differences = {
        key: paired_difference(values("path", key), values("barrier", key))
        for key in ["success", "violation", "moving_violation", "success_25_seconds"]
    }
    promote = differences["success"]["low"] > 0 and differences["violation"]["high"] <= 0
    result = {
        "stage": "complete",
        "selection": chosen,
        "summary": summary,
        "paired_path_minus_barrier": differences,
        "promote_path": promote,
        "old_primary_outcomes_identical": True,
        "episodes": 1200,
    }
    atomic_json(BASE / "summary.json", result)
    atomic_json(
        BASE / "status.json", {"stage": "complete", "promote_path": promote, "episodes": 1200}
    )
    print(json.dumps(result), flush=True)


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
