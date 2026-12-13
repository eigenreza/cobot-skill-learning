"""Replay a frozen camera episode without rerunning image-policy inference."""

import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from .metrics import jerk
from .perturbations import PerturbedEnv


def replay_actions(env, expected, capture):
    actions = expected.get("actions", [])
    if len(actions) != expected["steps"] or not actions:
        raise ValueError("Frozen camera episode has no complete action trace.")
    env.reset(expected["seed"])
    positions = [env.tip.copy()]
    peak_force = 0.
    capture()
    success = truncated = False
    for index, action in enumerate(actions):
        if success or truncated:
            raise ValueError("Camera replay terminated before its frozen action trace.")
        _, success, truncated, info = env.step(np.asarray(action, dtype=np.float32))
        positions.append(env.tip.copy())
        peak_force = max(peak_force, info["peak_contact_force"])
        capture()
        if not np.array_equal(positions[-1], expected["positions"][index + 1]):
            raise ValueError("Camera replay differs from its frozen tool path.")
    seconds = env.steps * env.spec.control_dt
    row = {"seed": expected["seed"], "success": success, "steps": env.steps,
           "seconds": seconds, "success_seconds": seconds if success else None,
           "jerk": jerk(positions, env.spec.control_dt), "peak_contact_force": peak_force,
           "final_position": env.object_position.tolist(), "final_yaw": env.object_yaw,
           "positions": [point.tolist() for point in positions], "actions": actions}
    if not (success or truncated) or any(row[key] != expected[key] for key in row):
        raise ValueError("Camera replay differs from its frozen episode outcome.")
    return row


def record_frozen_camera(checkpoint_path, output, source_record, compact, checkpoint, frozen_path, seed):
    if source_record is None:
        raise ValueError("Camera recording requires --source-record from frozen evaluation.")
    raw_path = Path(source_record)
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if raw_hash != compact["source_sha256"]:
        raise ValueError("Camera recording source differs from the collected frozen record.")
    raw = json.loads(raw_path.read_text())
    checkpoint_hash = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    if (raw["checkpoint_sha256"] != checkpoint_hash or raw["settings"]["split"] != "evaluation"
            or raw["settings"]["camera_shift_m"] != 0 or not raw["settings"]["record"]):
        raise ValueError("Camera recording source has different model or evaluation settings.")
    expected = next(row for row in raw["episodes"] if row["seed"] == seed)
    compact_episode = next(row for row in compact["episodes"] if row["seed"] == seed)
    if any(expected[key] != value for key, value in compact_episode.items()):
        raise ValueError("Camera recording source differs from compact frozen outcomes.")
    env = PerturbedEnv("push", {"camera_shift_m": 0.})
    renderer = writer = None
    frames = 0
    try:
        renderer = mujoco.Renderer(env.model, height=480, width=640)
        writer = imageio.get_writer(str(output), fps=1/env.spec.control_dt, codec="libx264",
            quality=7, macro_block_size=16,
            ffmpeg_params=["-threads", "1", "-map_metadata", "-1", "-movflags", "+faststart"])
        def capture():
            nonlocal frames
            renderer.update_scene(env.data, camera="overview")
            writer.append_data(renderer.render())
            frames += 1
        episode = replay_actions(env, expected, capture)
        document = {"training": checkpoint["run_config"], "kind": "camera", "mode": "frozen-action-replay",
                    "frame_rate": 1/env.spec.control_dt, "frames": frames,
                    "primary_seconds": env.spec.push_time_limit,
                    "checkpoint_sha256": checkpoint_hash, "source_record_sha256": raw_hash,
                    "frozen_records_sha256": hashlib.sha256(Path(frozen_path).read_bytes()).hexdigest(),
                    "recording_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "primary_outcome_identical": True, "tool_path_identical": True,
                    "new_policy_inference": False, "episode": episode}
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        env.close()
    document["video_sha256"] = hashlib.sha256(Path(output).read_bytes()).hexdigest()
    Path(output).with_suffix(".json").write_text(json.dumps(document,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return document
