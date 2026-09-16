"""Record a fixed frozen-evaluation episode and verify its primary outcome."""

import hashlib
import json
from pathlib import Path

from .recording import RecordingEnv
from .training import load_policy, seed_everything


def record_extension(kind, checkpoint_path, output, seed=30000):
    seed_everything(7301)
    checkpoint_path, output = Path(checkpoint_path), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if kind != "path":
        raise ValueError("Unknown recorded study.")
    policy, source = load_policy(checkpoint_path)
    study = "path-safety"
    path = Path("results/extensions") / (study + ".json")
    evaluated = json.loads(path.read_text())
    matching = [r for r in evaluated["evaluation"] if r["training"]["seed"] == source["run_config"]["seed"]]
    matching = [r for r in matching if r["group"] == "path"]
    if len(matching) != 1 or matching[0]["provenance"]["checkpoint_sha256"] != hashlib.sha256(checkpoint_path.read_bytes()).hexdigest():
        raise ValueError("Recording model does not match the frozen study.")
    expected = next(r for r in matching[0]["episodes"] if r["seed"] == seed)
    env = RecordingEnv(source["run_config"]["task"], output)
    try:
        from .path_safety import path_safety_rollout
        settings = evaluated["selection"]
        row = path_safety_rollout(env, policy, seed, source["run_config"]["seed"], "path", settings["horizon"], settings["stop"], record=True)
        for key in list(row):
            if key.startswith("extended_") or key == "success_25_seconds":
                del row[key]
        keys = ["success", "steps", "seconds", "success_seconds", "jerk"]
        if kind == "path":
            keys += ["minimum_distance", "violation", "moving_violation", "infeasible_steps", "prediction_error_steps", "emergency_retreat_steps", "replans"]
        if any(row[key] != expected[key] for key in keys):
            raise ValueError("Recorded primary outcome differs from the frozen episode.")
        for key in ["wall_seconds", "filter_seconds"]:
            row.pop(key, None)
        document = {"training": source["run_config"], "kind": kind, "mode": "path" if kind == "path" else None,
                    "frame_rate": 1 / env.spec.control_dt, "frames": env.frames, "primary_seconds": env.spec.push_time_limit,
                    "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                    "recording_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "frozen_records_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "primary_outcome_identical": True, "episode": row}
    finally:
        env.close()
    document["video_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return document
