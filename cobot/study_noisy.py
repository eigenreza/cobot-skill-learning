"""Execute the fixed noisy protocol with restartable raw records."""

import os
import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from cobot.file_recovery import install

from cobot.studies import atomic_json

STUDY = "noisy"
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


def collect(level):
    from cobot.noisy_experts import generate_noisy_experts

    return generate_noisy_experts(level, 200, BASE / "data" / str(level))


def evaluate(item):
    if item.get("reuse"):
        record = read(item["reuse"])
        assert len(record["episodes"]) == 100
        assert record["provenance"]["checkpoint_sha256"] == digest(item["checkpoint"])
        assert [e["seed"] for e in record["episodes"]] == read("configs/seeds.json")["evaluation"][
            :100
        ]
        return record
    if item.get("mode"):
        from cobot.path_safety import evaluate_path_safety

        return evaluate_path_safety(
            item["checkpoint"],
            item["output"],
            item["mode"],
            item["split"],
            item["episodes"],
            item["prediction_seconds"],
            item["stop_seconds"],
        )
    from cobot.studies import evaluate_condition

    evaluate_condition(
        {
            k: v
            for k, v in item.items()
            if k not in ["noise_std", "count", "seed", "group", "condition_key"]
        }
    )
    return read(item["output"])


def run(function, items, stage):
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
                active[pool.submit(function, item)] = (index, item)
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
                    "active": [x[1] for x in active.values()],
                    "wall_seconds": time.perf_counter() - began,
                },
            )
    return [done[i] for i in range(len(items))]


def checkpoint(level, count, seed):
    return str(BASE / "training" / f"{level}-{count}-{seed}" / "last.pt")


def item(level, count, seed, change, split, group="noisy"):
    key = next(iter(change)) + "-" + str(next(iter(change.values()))) if change else "nominal"
    label = f"{group}-{level}-{count}-{seed}-{key}"
    return {
        "id": label,
        "kind": "perturbation",
        "checkpoint": checkpoint(level, count, seed)
        if group == "noisy"
        else f"checkpoints/main/push/state-flow-{count}-{seed}/last.pt",
        "output": str(BASE / split / (label + ".json")),
        "split": split,
        "episodes": 30 if split == "validation" else 100,
        "perturbation": change,
        "noise_std": level,
        "count": count,
        "seed": seed,
        "group": group,
        "condition_key": key,
    }


def main():
    settings = read("configs/noisy_experts.json")
    levels = settings["noise_standard_deviations"]
    run(collect, levels, "collection")
    from cobot.training import train

    for level in levels:
        for count in settings["counts"]:
            for seed in SEEDS:
                atomic_json(
                    BASE / "status.json",
                    {"stage": "training", "noise_std": level, "count": count, "seed": seed},
                )
                train(
                    "push",
                    "flow",
                    count,
                    seed,
                    10000,
                    DEVICE,
                    Path(checkpoint(level, count, seed)).parent,
                    BASE / "data" / str(level),
                )
    plan = [
        item(level, count, seed, change, "validation")
        for level in levels
        for count in settings["counts"]
        for seed in SEEDS
        for change in settings["validation_conditions"]
    ]
    atomic_json(BASE / "validation-plan.json", {"conditions": plan})
    records = run(evaluate, plan, "validation")
    scores = []
    for count in settings["counts"]:
        for level in levels:
            pairs = [
                (i, r)
                for i, r in zip(plan, records)
                if i["count"] == count and i["noise_std"] == level
            ]
            overall = [e["success"] for i, r in pairs for e in r["episodes"]]
            nominal = [
                e["success"] for i, r in pairs if not i["perturbation"] for e in r["episodes"]
            ]
            scores.append(
                {
                    "count": count,
                    "noise_std": level,
                    "mean": sum(overall) / len(overall),
                    "nominal": sum(nominal) / len(nominal),
                }
            )
    choices = {
        str(count): max(
            [s for s in scores if s["count"] == count],
            key=lambda s: (s["mean"], s["nominal"], -s["noise_std"]),
        )["noise_std"]
        for count in settings["counts"]
    }
    selection = {
        "choices": choices,
        "scores": scores,
        "selected_before_evaluation": True,
        "validation_sha256": {i["output"]: digest(i["output"]) for i in plan},
    }
    if (BASE / "selection.json").exists():
        assert read(BASE / "selection.json") == selection
    else:
        atomic_json(BASE / "selection.json", selection)
    perturbations = read("configs/perturbations.json")
    changes = [{}]
    for axis in settings["evaluation_axes"]:
        neutral = 1 if axis.endswith("multiplier") else 0
        changes += [{axis: value} for value in perturbations[axis] if value != neutral]
    final = []
    safety = read(BASE.parent / "safety/selection.json")["chosen"]
    for count in settings["counts"]:
        for seed in SEEDS:
            for group in ["noisy", "original"]:
                level = choices[str(count)] if group == "noisy" else 0
                for change in changes:
                    entry = item(level, count, seed, change, "evaluation", group)
                    if group == "original":
                        if not change:
                            entry["reuse"] = (
                                f"results/episodes/main/push/state-flow-{count}-{seed}.json"
                            )
                        elif count == 50:
                            entry["reuse"] = (
                                f"results/episodes/perturbation/push-state-flow-50-{seed}-{entry['condition_key']}.json"
                            )
                    final.append(entry)
                for mode in ["barrier", "path"]:
                    entry = item(level, count, seed, {}, "evaluation", group)
                    label = f"{group}-{level}-{count}-{seed}-{mode}"
                    entry.update(
                        id=label,
                        condition_key=mode,
                        mode=mode,
                        output=str(BASE / "evaluation" / (label + ".json")),
                        prediction_seconds=safety["horizon"] if mode == "path" else 0.5,
                        stop_seconds=safety["stop"] if mode == "path" else 0.25,
                    )
                    if group == "original" and count == 50:
                        entry["source_reuse"] = str(
                            BASE.parent
                            / "safety/evaluation"
                            / f"{mode}-{entry['prediction_seconds']}-{entry['stop_seconds']}-{seed}.json"
                        )
                    final.append(entry)
    atomic_json(
        BASE / "evaluation-plan.json",
        {"selection_sha256": digest(BASE / "selection.json"), "conditions": final},
    )
    for entry in final:
        if "source_reuse" in entry:
            source = read(entry["source_reuse"])
            assert source["checkpoint_sha256"] == digest(entry["checkpoint"])
            assert (
                source["settings"]["mode"] == entry["mode"]
                and source["settings"]["prediction_seconds"] == entry["prediction_seconds"]
            )
            target = Path(entry["output"])
            if target.exists():
                assert target.read_bytes() == Path(entry["source_reuse"]).read_bytes()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(Path(entry["source_reuse"]).read_bytes())
    records = run(evaluate, final, "frozen evaluation")
    from cobot.metrics import hierarchical_interval, paired_difference

    summaries = []
    for count in settings["counts"]:
        for key in [
            i["condition_key"]
            for i in final
            if i["count"] == count and i["seed"] == 401 and (i["group"] == "noisy")
        ]:
            groups = {
                name: [
                    r
                    for i, r in zip(final, records)
                    if i["count"] == count and i["condition_key"] == key and (i["group"] == name)
                ]
                for name in ["noisy", "original"]
            }
            row = {"count": count, "condition": key, "noise_std": choices[str(count)]}
            for metric in ["success", "jerk", "success_seconds"] + (
                ["violation", "moving_violation", "success_25_seconds"]
                if key in ["barrier", "path"]
                else []
            ):
                values = {
                    name: [
                        [
                            float(e[metric]) if e[metric] is not None else float("nan")
                            for e in r["episodes"]
                        ]
                        for r in group
                    ]
                    for name, group in groups.items()
                }
                row[metric] = {
                    **{name: hierarchical_interval(value) for name, value in values.items()},
                    "paired_difference": paired_difference(values["noisy"], values["original"]),
                }
            summaries.append(row)
    atomic_json(
        BASE / "summary.json",
        {"stage": "complete", "selection": selection, "comparisons": summaries},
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
