"""Public records and paired summaries for additional fixed study protocols."""

import hashlib
from pathlib import Path

from .headlines import interval
from .metrics import hierarchical_interval, paired_difference
from .reporting import read_json, write_json

SEEDS = [401, 809, 1601]
PATH_METRICS = ["success", "violation", "moving_violation", "success_25_seconds",
                "minimum_distance", "success_seconds", "infeasible_steps", "prediction_error_steps",
                "emergency_retreat_steps", "replans"]
PATH_SCALARS = set(PATH_METRICS) | {"seed", "steps", "seconds", "human_path", "speed_scale", "jerk",
    "extended_success_seconds", "extended_seconds", "extended_moving_violation",
    "extended_emergency_retreat_steps", "extended_replans"}


def compact_record(path, identifier, group, fields, settings=None):
    path = Path(path)
    original = read_json(path)
    return {"id": identifier, "group": group, "training": original["training"],
            "settings": original["settings"] if settings is None else settings,
            "provenance": {**original.get("provenance", {}), **{key: value for key, value in original.items() if key.endswith("sha256") or key == "source_hash"}},
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "episodes": [{key: value for key, value in row.items() if key in fields} for row in original["episodes"]]}


def collect_path_study(folder, root=Path("results")):
    folder, root = Path(folder), Path(root)
    if read_json(folder / "status.json")["stage"] != "complete":
        raise ValueError("Path safety results are incomplete.")
    selection = read_json(folder / "selection.json")
    document = {"kind": "path-safety", "selection": selection["chosen"], "validation": [], "evaluation": [],
                "selection_sha256": hashlib.sha256((folder / "selection.json").read_bytes()).hexdigest()}
    for split in ["validation", "evaluation"]:
        plan = read_json(folder / (split + "-plan.json"))["conditions"]
        for item in plan:
            record = read_json(item["output"])
            settings = record["settings"]
            group = settings["mode"]
            if split == "validation":
                group += f"-{settings['prediction_seconds']}-{settings['stop_seconds']}"
                if hashlib.sha256(Path(item["output"]).read_bytes()).hexdigest() != selection["validation_sha256"][item["output"]]:
                    raise ValueError("Validation record changed after selection.")
            identifier = f"{group}-{record['training']['seed']}"
            document[split].append(compact_record(item["output"], identifier, group, PATH_SCALARS))
    write_json(root / "extensions/path-safety.json", document)
    return {"validation_conditions": len(document["validation"]), "evaluation_conditions": len(document["evaluation"])}


def check_episode_identity(document):
    splits = read_json("configs/seeds.json")
    for split in ["validation", "evaluation"]:
        identifiers = []
        for record in document[split]:
            count = 30 if split == "validation" else 100
            if record["training"]["seed"] not in SEEDS or record["settings"]["split"] != split:
                raise ValueError("Study training seed or split differs from the plan.")
            if [row["seed"] for row in record["episodes"]] != splits[split][:count]:
                raise ValueError("Study episodes differ from the fixed split.")
            identifiers.append(record["id"])
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Study contains duplicate conditions.")


def groups(records):
    grouped = {}
    for record in records:
        grouped.setdefault(record["group"], []).append(record)
    for group in grouped.values():
        group.sort(key=lambda record: record["training"]["seed"])
        if [r["training"]["seed"] for r in group] != SEEDS:
            raise ValueError("Study group does not contain all training seeds.")
    return grouped


def values(records, metric):
    return [[float(row[metric]) if row[metric] is not None else float("nan") for row in r["episodes"]] for r in records]


def summarize_path(document, root=Path("results")):
    check_episode_identity(document)
    validation = groups(document["validation"])
    scores = []
    for records in validation.values():
        settings = records[0]["settings"]
        episodes = [row for record in records for row in record["episodes"]]
        scores.append({"mode": settings["mode"], "horizon": settings["prediction_seconds"], "stop": settings["stop_seconds"],
                       **{key: sum(float(e[key]) for e in episodes) / len(episodes)
                          for key in ["success", "violation", "moving_violation", "success_25_seconds", "emergency_retreat_steps"]}})
    expected = {(mode, .5, .25) for mode in ["none", "classic", "barrier"]}
    expected |= {("path", horizon, stop) for horizon in [.1, .25, .5] for stop in [.1, .25, .5]}
    if {(s["mode"], s["horizon"], s["stop"]) for s in scores} != expected:
        raise ValueError("Path validation grid is incomplete.")
    barrier = next(s for s in scores if s["mode"] == "barrier")
    options = [s for s in scores if s["mode"] == "path"]
    eligible = [s for s in options if s["violation"] <= barrier["violation"] + 1e-12]
    chosen = max(eligible, key=lambda s: (s["success"], s["horizon"], -s["stop"])) if eligible else max(options, key=lambda s: (-s["violation"], s["success"], s["horizon"], -s["stop"]))
    if chosen != document["selection"]:
        raise ValueError("Path settings differ from validation-only selection.")
    evaluated = groups(document["evaluation"])
    if set(evaluated) != {"none", "classic", "barrier", "path"}:
        raise ValueError("Path comparison is incomplete.")
    old_keys = ["seed", "success", "seconds", "success_seconds", "minimum_distance", "violation",
                "infeasible_steps", "prediction_error_steps", "steps", "human_path", "speed_scale", "jerk"]
    for mode, records in evaluated.items():
        for record in records:
            settings = record["settings"]
            if mode == "path":
                selected_records = validation[f"path-{chosen['horizon']}-{chosen['stop']}"]
                selected_record = next(r for r in selected_records if r["training"]["seed"] == record["training"]["seed"])
                if record["provenance"]["checkpoint_sha256"] != selected_record["provenance"]["checkpoint_sha256"]:
                    raise ValueError("Path model differs from validation.")
                if settings["prediction_seconds"] != chosen["horizon"] or settings["stop_seconds"] != chosen["stop"]:
                    raise ValueError("Frozen path evaluation changed the selected setting.")
            else:
                seed = record["training"]["seed"]
                original = read_json(Path(root) / f"episodes/safety/push-state-flow-50-{seed}-{mode}.json")
                if original["provenance"]["checkpoint_sha256"] != record["provenance"]["checkpoint_sha256"]:
                    raise ValueError("Safety baseline model changed.")
                for first, second in zip(original["episodes"], record["episodes"], strict=True):
                    if any(first[key] != second[key] for key in old_keys):
                        raise ValueError("Original primary safety outcome changed.")
    modes = {name: {key: hierarchical_interval(values(records, key)) for key in PATH_METRICS}
             for name, records in evaluated.items()}
    differences = {key: paired_difference(values(evaluated["path"], key), values(evaluated["barrier"], key))
                   for key in ["success", "violation", "moving_violation", "success_25_seconds"]}
    return {"selection": chosen, "validation": scores, "modes": modes, "paired_path_minus_barrier": differences,
            "default": "path" if differences["success"]["low"] > 0 and differences["violation"]["high"] <= 0 else "barrier",
            "original_primary_outcomes_identical": True,
            "coverage": {"validation_conditions": 36, "evaluation_conditions": 12, "evaluation_episodes": 1200}}


def summarize_extensions(root=Path("results")):
    root = Path(root)
    report = {}
    path = root / "extensions/path-safety.json"
    if path.exists():
        report["path_safety"] = summarize_path(read_json(path), root)
    from .extension_summaries import summarize_noise, summarize_noisy, summarize_camera, summarize_integer
    for name, key, function in [("noise-practice", "noise_practice", summarize_noise),
                                 ("noisy-experts", "noisy_experts", summarize_noisy),
                                 ("camera-recipe", "camera_recipe", summarize_camera),
                                 ("integer-arithmetic", "integer_arithmetic", summarize_integer)]:
        path = root / "extensions" / (name + ".json")
        if path.exists():
            report[key] = function(read_json(path), root)
    return report


def render_path_tables(summary):
    lines = ["| Filter | Completion by 15 s | Any separation violation by 15 s | Violation while moving by 15 s | Completion by 25 s |",
             "|---|---:|---:|---:|---:|"]
    for name in ["none", "classic", "barrier", "path"]:
        row = summary["modes"][name]
        label = {"none": "None", "classic": "Classic", "barrier": "Barrier", "path": "Along path"}[name]
        lines.append("| " + label + " | " + " | ".join(interval(row[key], 100, "%") for key in ["success", "violation", "moving_violation", "success_25_seconds"]) + " |")
    lines += ["", "Every estimate uses three training seeds, 100 episodes per seed and a hierarchical 95% confidence interval. Moving violations use measured tool speed above 1 cm/s. The extended endpoint continues the same episode without a reset.", "",
              "| Filter | Minimum distance (m) | Time among 15 s successes (s) | Infeasible steps | Prediction-error steps | Emergency steps | Replans |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ["none", "classic", "barrier", "path"]:
        row = summary["modes"][name]
        lines.append("| " + ("Along path" if name == "path" else name.capitalize()) + " | " + " | ".join(interval(row[key], digits=3 if key == "minimum_distance" else 1) for key in ["minimum_distance", "success_seconds", "infeasible_steps", "prediction_error_steps", "emergency_retreat_steps", "replans"]) + " |")
    choice = summary["selection"]
    lines += ["", f"Validation selected a {choice['horizon']} s prediction horizon and replanning after {choice['stop']} s stopped. The emergency distance is 0.01 m. The live default remains {summary['default'].capitalize()}. No observed moving violations does not establish a continuous-motion safety guarantee."]
    changes = summary["paired_path_minus_barrier"]
    lines += ["", f"Along-path braking changes 15 s completion by {interval(changes['success'], 100, ' pp')} and separation violations by {interval(changes['violation'], 100, ' pp')} relative to Barrier. These are paired 95% intervals."]
    lines += ["", "![Primary and secondary safety comparisons](../results/figures/path-safety.png)"]
    return "\n".join(lines)


def render_extensions(root=Path("results"), check=False):
    root = Path(root)
    report = summarize_extensions(root)
    for path in [root / "extensions-summary.json", Path("web/public/data/extensions.json")]:
        if check:
            if read_json(path) != report:
                raise ValueError("Additional study summary differs from its records.")
        else:
            write_json(path, report)
    from .extension_tables import noise_table, noisy_table, camera_table, integer_table
    blocks = [("path_safety", "docs/safety.md", "path-results", "Direction-preserving comparison", render_path_tables),
              ("noise_practice", "docs/self-improvement.md", "noise-results", "Practice in input noise", noise_table),
              ("noisy_experts", "docs/tasks-and-data.md", "noisy-results", "Training on recoveries", noisy_table),
              ("camera_recipe", "docs/generative-policies.md", "camera-results", "Spatial camera features", camera_table),
              ("integer_arithmetic", "docs/deployment.md", "integer-results", "Integer-arithmetic emulation", integer_table)]
    for key, filename, block, heading, render in blocks:
        if key not in report:
            continue
        content = render(report[key])
        path = Path(filename)
        start, end = f"<!-- {block}:start -->", f"<!-- {block}:end -->"
        original = path.read_text(encoding="utf-8")
        text = original
        if start not in text:
            text += "\n## " + heading + "\n\n" + start + "\n" + end + "\n"
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        text = before + start + "\n" + content + "\n" + end + after
        if check:
            if text != original:
                raise ValueError(f"The {filename} additional-study table differs from its records.")
        else:
            path.write_text(text, encoding="utf-8")
    return report


def audit_extensions(root=Path("results"), complete=False):
    report = summarize_extensions(root)
    required = {"path_safety", "noise_practice", "noisy_experts", "camera_recipe", "integer_arithmetic"}
    if complete and set(report) != required:
        raise ValueError("Additional study records do not cover every fixed protocol.")
    return {"studies": sorted(report), "coverage": {key: value["coverage"] for key, value in report.items()}, "checked": True}
