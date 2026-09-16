"""Check that experiment inputs match their frozen content hashes."""

import hashlib
import json
from pathlib import Path


def verify_splits(directory: Path) -> None:
    manifest = json.loads((directory / "frozen_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen input changed: {name}")
    splits = json.loads((directory / "seeds.json").read_text(encoding="utf-8"))
    groups = [set(values) for values in splits.values()]
    if any(len(set(v)) != len(v) for v in splits.values()):
        raise ValueError("Repeated seed within a split.")
    for i, group in enumerate(groups):
        if any(group.intersection(other) for other in groups[i + 1:]):
            raise ValueError("Seed splits overlap.")

    task_file = directory / "task_spec.json"
    if task_file.exists():
        from .tasks import TaskSpec
        if json.loads(task_file.read_text()) != TaskSpec().to_dict():
            raise ValueError("Task definitions differ from frozen settings.")


def audit_records(root=Path("results"), configuration=Path("configs"), complete=False):
    """Check episode identities and condition coverage against the frozen plan."""
    root, configuration = Path(root), Path(configuration)
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    splits = read(configuration/"seeds.json")
    planned = {}
    for item in read(configuration/"training_matrix.json")["runs"]:
        label = f"main/{item['task']}/{item['input']}-{item['family']}-{item['count']}-{item['seed']}"
        planned[label] = ("evaluation", item["seed"])
    for name in ["supplementary_matrix", "derived_matrix"]:
        for item in read(configuration/(name+".json"))["conditions"]:
            checkpoint = Path(item["checkpoint"])
            folder = checkpoint.parent.name
            seed = next((value for value in splits["training"] if folder.endswith("-"+str(value))), None)
            if seed is None:
                raise ValueError("A planned checkpoint has no declared training seed.")
            planned[item["id"]] = (item.get("split", "evaluation"), seed)
    modes = read(configuration/"mode_coverage.json")
    for seed in modes["training_seeds"]:
        for sampler in modes["solvers"]:
            planned[f"modes/push-{sampler['family']}-{seed}-{sampler['steps']}"] = (modes["split"], seed)
    for task in ["push", "insert"]:
        for family in ["flow", "student"]:
            for seed in splits["training"]:
                for split in ["validation", "evaluation"]:
                    for precision in ["float", "int8"]:
                        planned[f"deployment/{task}-{family}-{seed}-{split}-{precision}"] = (split, seed)
    catalog = read(root/"catalog.json")
    paths = catalog["files"]
    if len(set(paths)) != len(paths):
        raise ValueError("Result catalog contains repeated records.")
    if catalog["planned_conditions"] != len(planned):
        raise ValueError("Result coverage differs from the frozen plan.")
    observed = set()
    for path in paths:
        identifier = path.removeprefix("episodes/").removesuffix(".json")
        if path != f"episodes/{identifier}.json" or identifier not in planned:
            raise ValueError("A result is outside the frozen plan.")
        document = read(root/path)
        split, seed = planned[identifier]
        if document["id"] != identifier or document["training"]["seed"] != seed:
            raise ValueError("Result identity differs from the planned condition.")
        if [row["seed"] for row in document["episodes"]] != splits[split][:100]:
            raise ValueError("Result episodes differ from the frozen split.")
        observed.add(identifier)
    if complete and observed != set(planned):
        raise ValueError("Result records do not cover the complete frozen plan.")
    return {"conditions": len(observed), "planned_conditions": len(planned), "checked": True}
