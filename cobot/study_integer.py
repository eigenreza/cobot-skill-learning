"""Execute the fixed integer protocol with restartable raw records."""

import os
import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from cobot.file_recovery import install

from cobot.studies import atomic_json

STUDY = "integer"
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


def source(task, family, seed):
    return f"checkpoints/main/{task}/state-{family}-50-{seed}/last.pt"


def calibration(task, family, seed):
    return BASE / "calibration" / f"{task}-{family}-{seed}"


def work(item):
    from cobot.integer_study import calibrate_integer, refine_integer, evaluate_integer

    kind = item["kind"]
    args = item["args"]
    if kind == "calibration":
        return calibrate_integer(**args)
    if kind == "refinement":
        return refine_integer(**args)
    if kind == "integer":
        return evaluate_integer(**args)
    from cobot.evaluation import evaluate

    evaluate(**args)
    return read(args["output"])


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


def item(task, family, seed, bits, refined=False, split="validation"):
    count = 30 if split == "validation" else 100
    label = f"{task}-{family}-{seed}-{bits}-" + ("refined" if refined else "plain")
    out = str(BASE / split / (label + ".json"))
    if bits == 0:
        args = dict(
            checkpoint_path=source(task, family, seed),
            output=out,
            split=split,
            episodes=count,
            steps=2 if family == "flow" else 8,
        )
    else:
        folder = (
            BASE / "refinement" / f"{task}-{family}-{seed}"
            if refined
            else calibration(task, family, seed)
        )
        args = dict(
            model_path=str(folder / f"weights-{bits}.npz"),
            metadata_path=str(folder / f"weights-{bits}.json"),
            output=out,
            split=split,
            episodes=count,
        )
    return dict(
        kind="float" if bits == 0 else "integer",
        task=task,
        family=family,
        seed=seed,
        bits=bits,
        refined=refined,
        args=args,
    )


def main():
    config = read("configs/integer_arithmetic.json")
    models = config["models"]
    margin = config["success_margin"]
    jobs = [
        dict(
            kind="calibration",
            args=dict(
                checkpoint_path=source(m["task"], m["family"], seed),
                output=str(calibration(m["task"], m["family"], seed)),
            ),
        )
        for m in models
        for seed in SEEDS
    ]
    run(jobs, "calibration")
    plan = [
        item(m["task"], m["family"], seed, bits)
        for m in models
        for bits in [0, 8, 6, 4]
        for seed in SEEDS
    ]
    atomic_json(BASE / "validation-plan.json", {"conditions": plan})
    records = run(plan, "post-training validation")

    def scores():
        result = {}
        for i, r in zip(plan, records, strict=True):
            result.setdefault((i["task"], i["family"], i["bits"], i["refined"]), []).extend(
                (float(e["success"]) for e in r["episodes"])
            )
        return {key: sum(v) / len(v) for key, v in result.items()}

    initial = scores()
    trigger = []
    for m in models:
        task, family = (m["task"], m["family"])
        if initial[task, family, 4, False] + 1e-12 < initial[task, family, 0, False] - margin:
            trigger.append(m)
    atomic_json(
        BASE / "refinement-trigger.json",
        {
            "models": trigger,
            "validation_sha256": {i["args"]["output"]: digest(i["args"]["output"]) for i in plan},
        },
    )
    jobs = [
        dict(
            kind="refinement",
            args=dict(
                checkpoint_path=source(m["task"], m["family"], seed),
                calibration_path=str(
                    calibration(m["task"], m["family"], seed) / "calibration.json"
                ),
                output=str(BASE / "refinement" / f"{m['task']}-{m['family']}-{seed}"),
                device="cpu",
            ),
        )
        for m in trigger
        for seed in SEEDS
    ]
    if jobs:
        run(jobs, "fixed quantization-aware refinement")
    additions = [item(m["task"], m["family"], seed, 4, True) for m in trigger for seed in SEEDS]
    if additions:
        records += run(additions, "refinement validation")
        plan += additions
    atomic_json(BASE / "validation-plan.json", {"conditions": plan})
    final_scores = scores()
    choices = []
    for m in models:
        task, family = (m["task"], m["family"])
        base = final_scores[task, family, 0, False]
        candidates = [
            dict(bits=bits, refined=refined, success=value)
            for (t, f, bits, refined), value in final_scores.items()
            if t == task and f == family and bits
        ]
        eligible = [r for r in candidates if r["success"] + 1e-12 >= base - margin]
        chosen = (
            min(eligible, key=lambda r: (r["bits"], r["refined"]))
            if eligible
            else max(candidates, key=lambda r: (r["success"], -r["bits"], -int(r["refined"])))
        )
        choices.append(
            dict(
                task=task,
                family=family,
                float_validation_success=base,
                within_margin=bool(eligible),
                **chosen,
            )
        )
    selection = {
        "choices": choices,
        "scores": [
            dict(task=t, family=f, bits=b, refined=r, success=v)
            for (t, f, b, r), v in final_scores.items()
        ],
        "selected_before_evaluation": True,
        "validation_sha256": {i["args"]["output"]: digest(i["args"]["output"]) for i in plan},
    }
    if (BASE / "selection.json").exists():
        assert read(BASE / "selection.json") == selection
    else:
        atomic_json(BASE / "selection.json", selection)
    final = [
        item(c["task"], c["family"], seed, c["bits"], c["refined"], "evaluation")
        for c in choices
        for seed in SEEDS
    ]
    atomic_json(
        BASE / "evaluation-plan.json",
        {"conditions": final, "selection_sha256": digest(BASE / "selection.json")},
    )
    evaluated = run(final, "frozen evaluation")
    from cobot.metrics import hierarchical_interval, paired_difference

    comparisons = []
    for c in choices:
        task, family = (c["task"], c["family"])
        group = [r for i, r in zip(final, evaluated) if i["task"] == task]
        baseline = []
        for seed in SEEDS:
            path = (
                f"results/episodes/solver/insert-state-flow-50-{seed}-euler-2.json"
                if family == "flow"
                else f"results/episodes/main/push/state-act-50-{seed}.json"
            )
            r = read(path)
            assert r["provenance"]["checkpoint_sha256"] == digest(source(task, family, seed))
            baseline.append(r)
        row = dict(selection=c, precision=[r["precision"] for r in group])
        for metric in ["success", "jerk", "success_seconds"]:
            vals = {
                name: [
                    [
                        float(e[metric]) if e[metric] is not None else float("nan")
                        for e in r["episodes"]
                    ]
                    for r in rows
                ]
                for name, rows in [("integer", group), ("float", baseline)]
            }
            row[metric] = {
                **{name: hierarchical_interval(v) for name, v in vals.items()},
                "paired_difference": paired_difference(vals["integer"], vals["float"]),
            }
        comparisons.append(row)
    atomic_json(
        BASE / "summary.json",
        {"stage": "complete", "selection": selection, "comparisons": comparisons},
    )
    atomic_json(BASE / "status.json", {"stage": "complete", "conditions": len(final)})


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
