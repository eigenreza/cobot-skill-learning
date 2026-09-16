"""Record fixed-seed rollouts without changing the control or physics paths."""

import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco

from .env import ManipulationEnv
from .evaluation import rollout_policy
from .training import load_policy, seed_everything


class RecordingEnv(ManipulationEnv):
    def __init__(self, task, output, width=640, height=480):
        self.writer = None
        self.record_renderer = None
        self.frames = 0
        super().__init__(task)
        self.record_renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.writer = imageio.get_writer(str(output), fps=1/self.spec.control_dt, codec="libx264",
            quality=7, macro_block_size=16, ffmpeg_params=["-threads", "1", "-map_metadata", "-1", "-movflags", "+faststart"])

    def capture(self):
        if self.writer is not None:
            self.record_renderer.update_scene(self.data, camera="overview")
            self.writer.append_data(self.record_renderer.render())
            self.frames += 1

    def reset(self, seed=0):
        result = super().reset(seed)
        self.capture()
        return result

    def step(self, action, human_motion=None):
        result = super().step(action, human_motion)
        self.capture()
        return result

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.record_renderer is not None:
            self.record_renderer.close()
            self.record_renderer = None
        super().close()


def record_episode(checkpoint_path, output, seed=30000, kind="policy", mode="barrier",
                   calibration=None, scheme=None, delay_ms=0):
    seed_everything(7301)
    checkpoint_path, output = Path(checkpoint_path), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    policy, checkpoint = load_policy(checkpoint_path)
    cfg = checkpoint["run_config"]
    env = RecordingEnv(cfg["task"], output)
    try:
        if kind == "safety":
            from .safety_evaluation import safety_rollout
            row = safety_rollout(env, policy, seed, cfg["seed"], mode, record=True)
        elif kind == "monitor":
            from .monitoring import load_monitor, monitored_rollout
            policy, density, thresholds, _, monitor_settings = load_monitor(checkpoint_path, calibration)
            row = monitored_rollout(env, policy, density, seed, cfg["seed"], thresholds, record=True,
                                    window=monitor_settings.get("window", 5), rule=monitor_settings.get("rule", "both"))
        else:
            encoder = None
            if checkpoint.get("vision_weights") is not None:
                from .vision import ImageEncoder
                encoder = ImageEncoder().eval()
                encoder.load_state_dict(checkpoint["vision_weights"])
            row = rollout_policy(env, policy, seed, cfg["seed"], record=True, scheme=scheme,
                                 delay_ms=delay_ms, image_encoder=encoder)
        row.pop("wall_seconds", None)
        row.pop("filter_seconds", None)
        document = {"training": cfg, "kind": kind, "mode": mode if kind == "safety" else None,
                    "scheme": scheme, "delay_ms": delay_ms, "frame_rate": 1/env.spec.control_dt,
                    "frames": env.frames, "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                    "recording_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "episode": row}
    finally:
        env.close()
    if kind == "monitor":
        document["calibration_sha256"] = hashlib.sha256(Path(calibration).read_bytes()).hexdigest()
        document["monitor"] = {key:monitor_settings.get(key) for key in ["rule", "window", "alpha"]}
    document["video_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(document, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return document
