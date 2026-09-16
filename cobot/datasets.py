"""Checkpointed expert trajectories and LeRobot dataset conversion."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .env import ManipulationEnv
from .experts import rollout_expert
from .reproducibility import verify_splits


def nested_subsets(seeds):
    return {n: list(seeds[:n]) for n in (10, 25, 50, 100, 200) if len(seeds) >= n}


def chunk_indices(episode_ends, horizon):
    ends = np.asarray(episode_ends)
    starts = np.arange(int(ends[-1]))
    limits = ends[np.searchsorted(ends, starts, side="right")] - 1
    return np.minimum(starts[:, None] + np.arange(horizon), limits[:, None])


def source_hash():
    digest = hashlib.sha256()
    for folder, suffix in (("cobot", ".py"), ("assets", ".xml"), ("configs", ".json")):
        for path in sorted(Path(folder).rglob("*" + suffix)):
            digest.update(path.as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def generate(task, count=200, images=False, root=Path("data/raw"), split="data"):
    verify_splits(Path("configs"))
    seeds = json.loads(Path("configs/seeds.json").read_text())[split]
    folder = Path(root) / task
    folder.mkdir(parents=True, exist_ok=True)
    attempts_file = folder / "attempts.json"
    attempts = json.loads(attempts_file.read_text()) if attempts_file.exists() else []
    known = {row["seed"] for row in attempts}
    successful = [row["seed"] for row in attempts if row["success"]]
    env = ManipulationEnv(task)
    begin = time.perf_counter()
    try:
        for seed in seeds:
            if len(successful) >= count:
                break
            if seed in known:
                continue
            episode = rollout_expert(env, seed, images=images)
            arrays = {k: episode.pop(k) for k in tuple(episode) if isinstance(episode[k], np.ndarray)}
            if episode["success"]:
                np.savez_compressed(folder / f"episode-{seed:06d}.npz", **arrays)
                successful.append(seed)
            attempts.append(episode)
            attempts_file.write_text(json.dumps(attempts, indent=2) + "\n")
            print(f"{task}: {len(successful)}/{count} kept from {len(attempts)} attempts", flush=True)
    finally:
        env.close()
    if len(successful) < count:
        raise RuntimeError("Training seed pool exhausted before the requested count.")
    groups = nested_subsets(successful)
    manifest = {"task": task, "split": split, "images": images, "seeds": successful,
                "subsets": groups, "attempts": len(attempts),
                "successes": len(successful), "discarded": len(attempts) - len(successful),
                "wall_seconds": time.perf_counter() - begin, "source_hash": source_hash(),
                "episodes": {str(seed): hashlib.sha256(
                    (folder / f"episode-{seed:06d}.npz").read_bytes()).hexdigest()
                    for seed in successful}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def export_lerobot(task, root=Path("data/raw"), destination=Path("data/work")):
    import importlib.util
    import sys
    if importlib.util.find_spec("lerobot") is None:
        cached = Path(".cache/lerobot")
        if not (cached/"lerobot").is_dir():
            raise RuntimeError("Install the pinned dataset-format dependency before conversion.")
        sys.path.insert(0, str(cached.resolve()))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    folder = Path(root) / task
    manifest = json.loads((folder / "manifest.json").read_text())
    output = Path(destination) / task
    features = {"observation.state": {"dtype": "float32", "shape": (28,), "names": None},
                "action": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]}}
    if manifest["images"]:
        features["observation.images.overview"] = {
            "dtype": "image", "shape": (96, 96, 3), "names": ["height", "width", "channel"]}
    ds = LeRobotDataset.create(repo_id=f"cobot/{task}", root=output, fps=20,
                               robot_type="panda", features=features, use_videos=False)
    instruction = "Push the T-shaped block to the target." if task == "push" else "Insert the peg into the hole."
    for seed in manifest["seeds"]:
        with np.load(folder / f"episode-{seed:06d}.npz") as episode:
            for i in range(len(episode["actions"])):
                frame = {"observation.state": episode["observations"][i].astype(np.float32),
                         "action": episode["actions"][i].astype(np.float32), "task": instruction}
                if manifest["images"]:
                    frame["observation.images.overview"] = episode["images"][i]
                ds.add_frame(frame)
            ds.save_episode()
    ds.finalize()
    (output / "subsets.json").write_text(json.dumps({
        str(n): list(range(int(n))) for n in manifest["subsets"]}, indent=2) + "\n")
    return output
