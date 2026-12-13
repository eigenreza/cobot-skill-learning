"""Describe the exact policy files distributed with the static site."""

import hashlib
from pathlib import Path

from .reporting import read_json, write_json


def selected_settings():
    path = Path("configs/selected_settings.json")
    return read_json(path) if path.exists() else {}


def browser_checkpoint(task, family):
    if family == "flow-noisy":
        return Path(f"checkpoints/studies/noisy-experts/{task}-401/last.pt")
    if family == "practiced":
        noise = selected_settings().get("noise_practice", {}).get(task, {})
        if noise.get("promote"):
            return Path(f"checkpoints/studies/noise-practice/{task}-401/episode-{noise['selected_episodes']}.pt")
        selected = selected_settings().get("practice", {}).get(task, {}).get("selected_episodes", {})
        episode = selected.get("200", 200)
        return Path(f"checkpoints/studies/practice/{task}-401/episode-{episode}.pt")
    if family == "student":
        return Path(f"checkpoints/studies/student/{task}-401/last.pt")
    if family == "flow-long":
        return Path(f"checkpoints/studies/chunks/{task}-flow-50-401/last.pt")
    return Path(f"checkpoints/main/{task}/state-{family}-50-401/last.pt")


def load_browser_policy(task, family):
    from .training import load_policy
    from .practice import load_practiced
    from .noise_practice import load_noise_practiced
    checkpoint = browser_checkpoint(task, family)
    loader = load_policy
    if family == "practiced":
        loader = load_noise_practiced if selected_settings().get("noise_practice", {}).get(task, {}).get("promote") else load_practiced
    return loader(checkpoint)


def model_manifest():
    folder = Path("web/public/models")
    result = {}
    for task in ["push", "insert"]:
        result[task] = {}
        for family in ["bc", "act", "flow", "flow-long", "flow-noisy", "student", "practiced"]:
            file = folder/f"{task}-{family}.onnx"
            if not file.exists():
                continue
            metadata = read_json(file.with_suffix(".json")) if file.with_suffix(".json").exists() else {}
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if metadata.get("sha256", digest) != digest:
                raise ValueError("Policy metadata does not match the distributed model.")
            result[task][family] = {"file": file.name, "bytes": file.stat().st_size, "sha256": digest,
                                    "checkpoint_sha256": metadata.get("checkpoint_sha256"),
                                    "horizon": metadata.get("training", {}).get("horizon", 8), "execute": 4}
            if family == "flow-noisy":
                promotion = read_json("configs/noisy_promotion.json")
                if promotion["checkpoint_sha256"] != metadata.get("checkpoint_sha256"):
                    raise ValueError("Noisy browser model differs from its promotion record.")
                result[task][family].update(noise_std=promotion["noise_std"], demonstrations=promotion["count"])
            if family == "practiced":
                result[task][family]["practice_episodes"] = metadata.get("practice_episodes")
                result[task][family]["practice_budget"] = metadata.get("practice_budget", selected_settings().get("practice", {}).get(task, {}).get("training_episodes", 200))
                result[task][family]["practice_method"] = metadata.get("practice_method", "Residual PPO")
    write_json(folder/"available.json", result)
    return result


def export_browser_models():
    import numpy as np
    import torch
    from .export import export_checkpoint, export_model, export_realtime, session
    from .training import load_trajectories, seed_everything
    seed_everything(7301)
    reports = {}
    for task in ["push", "insert"]:
        for family in ["bc", "act", "flow", "flow-long", "flow-noisy", "student", "practiced"]:
            checkpoint = browser_checkpoint(task, family)
            if not checkpoint.exists():
                continue
            if family != "practiced" and read_json(checkpoint.with_name("metrics.json"))["steps"] < 10000:
                continue
            output = Path(f"web/public/models/{task}-{family}.onnx")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            metadata = read_json(output.with_suffix(".json")) if output.with_suffix(".json").exists() else {}
            if family in {"flow", "flow-long", "flow-noisy"}:
                realtime = output.with_name(f"{task}-{family}-rtc.onnx")
                details = read_json(realtime.with_suffix(".json")) if realtime.with_suffix(".json").exists() else {}
                if not realtime.exists() or details.get("checkpoint_sha256") != digest:
                    details = export_realtime(checkpoint, realtime)
                    details["checkpoint_sha256"] = digest
                    write_json(realtime.with_suffix(".json"), details)
                reports[realtime.name] = details
            if output.exists() and metadata.get("checkpoint_sha256") == digest:
                reports[output.name] = metadata
                continue
            if family == "practiced":
                policy, stored = load_browser_policy(task, family)
                export_model(policy, output)
                observations, _ = load_trajectories(task, stored["run_config"]["count"])
                engine = session(output)
                generator = torch.Generator().manual_seed(7301)
                indices = torch.randperm(len(observations), generator=generator)[:64]
                errors = []
                with torch.inference_mode():
                    for i in indices:
                        obs = observations[i:i+1]
                        noise = torch.randn(1, policy.config.horizon, 3, generator=generator)
                        expected = policy.sample(obs, noise).numpy()
                        feeds = {"observation": obs.numpy(), "noise": noise.numpy()}
                        actual = engine.run(None, {value.name: feeds[value.name] for value in engine.get_inputs()})[0]
                        errors.append(float(np.abs(expected-actual).max()))
                noise_settings = selected_settings().get("noise_practice", {}).get(task, {})
                if noise_settings.get("promote"):
                    from .noise_export import export_noise_actor
                    export_noise_actor(checkpoint, output.with_name(f"{task}-noise-actor.onnx"))
                if max(errors)>2e-5:
                    raise ValueError("Practiced policy export exceeded the parity tolerance.")
                metadata = {"training": stored["run_config"], "practice_episodes": len(stored["practice_episodes"]), "opset": 17,
                            "practice_budget": noise_settings.get("training_episodes", 200) if noise_settings.get("promote") else selected_settings().get("practice", {}).get(task, {}).get("training_episodes", 200),
                            "practice_method": "Noise-space SAC" if noise_settings.get("promote") else "Residual PPO",
                            "checked_inputs": len(errors), "max_absolute_error": max(errors),
                            "bytes": output.stat().st_size, "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
            else:
                metadata = export_checkpoint(checkpoint, output)
            metadata["checkpoint_sha256"] = digest
            write_json(output.with_suffix(".json"), metadata)
            reports[output.name] = metadata
    model_manifest()
    return reports


def write_policy_fixtures():
    """Pair native policy outputs with the recorded cross-runtime state sequence."""
    import numpy as np
    import torch
    from .training import seed_everything
    seed_everything(7301)
    cases = read_json("web/src/test/physics-fixture.json")
    available = model_manifest()
    result = {"schema_version": 2, "observation_tolerance": 3e-5, "action_tolerance": 2e-4, "cases": []}
    for case in cases:
        task = case["task"]
        models = []
        for family, metadata in available[task].items():
            checkpoint = browser_checkpoint(task, family)
            digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            if digest != metadata["checkpoint_sha256"]:
                raise ValueError("The fixture checkpoint differs from the distributed model.")
            policy, _ = load_browser_policy(task, family)
            generator = torch.Generator().manual_seed(7301)
            previous = case["sequence"][0]["observation"]
            samples = []
            with torch.inference_mode():
                for row in case["sequence"]:
                    current = row["observation"]
                    observation = torch.tensor(np.concatenate([previous, current]), dtype=torch.float32)[None]
                    noise = torch.randn(1, policy.config.horizon, 3, generator=generator)
                    samples.append({"noise": noise[0].tolist(), "actions": policy.sample(observation, noise)[0].tolist()})
                    previous = current
            models.append({"file": metadata["file"], "sha256": metadata["sha256"], "samples": samples})
            if family in {"flow", "flow-long", "flow-noisy"}:
                from .execution import prefix_weights
                from .realtime import RealtimePolicy
                wrapper = RealtimePolicy(policy)
                file = Path(f"web/public/models/{task}-{family}-rtc.onnx")
                details = read_json(file.with_suffix(".json"))
                if details["checkpoint_sha256"] != digest:
                    raise ValueError("The real-time model belongs to a different checkpoint.")
                generator = torch.Generator().manual_seed(7301)
                previous = case["sequence"][0]["observation"]
                samples = []
                with torch.inference_mode():
                    for row in case["sequence"]:
                        current = row["observation"]
                        observation = torch.tensor(np.concatenate([previous, current]), dtype=torch.float32)[None]
                        horizon = policy.config.horizon
                        noise = torch.randn(1, horizon, 3, generator=generator)
                        committed = torch.randn(1, horizon, 3, generator=generator).clamp(-1, 1)
                        weights = torch.tensor(prefix_weights(horizon, 3, horizon-2), dtype=torch.float32)[None, :, None]
                        frozen = (torch.arange(horizon) < 3)[None, :, None]
                        actions = wrapper(observation, noise, committed, weights, frozen)
                        ticket = {"identifier": 1, "start": 0, "ready": 3, "previous": committed[0].tolist(),
                                  "weights": weights[0, :, 0].tolist(), "frozen": frozen[0, :, 0].tolist()}
                        samples.append({"noise": noise[0].tolist(), "actions": actions[0].tolist(), "ticket": ticket})
                        previous = current
                models.append({"file": file.name, "sha256": details["sha256"], "guided": True, "samples": samples})
        result["cases"].append(case | {"models": models})
    write_json("web/public/data/policy-parity.json", result)
    return result



def check_browser_parity(report):
    """Bind the measured browser outputs to every exported action graph and input."""
    import math
    fixture_path = Path("web/public/data/policy-parity.json")
    fixture = read_json(fixture_path)
    if report.get("fixture_sha256") != hashlib.sha256(fixture_path.read_bytes()).hexdigest():
        raise ValueError("Browser measurements belong to different numerical references.")
    expected = {row["file"]: (row["sha256"], len(case["sequence"]))
                for case in fixture["cases"] for row in case["models"]}
    measured = report["reports"]
    if len(measured) != len(expected) or {row["model"] for row in measured} != set(expected):
        raise ValueError("Browser measurements do not cover every distributed action graph.")
    for row in measured:
        if (row["model_sha256"], row["states"]) != expected[row["model"]]:
            raise ValueError("Browser measurements have different model weights or state counts.")
        for name, tolerance in [("observationError", "observation_tolerance"), ("actionError", "action_tolerance")]:
            value = row[name]
            if not math.isfinite(value) or value < 0 or value > fixture[tolerance]:
                raise ValueError("Browser numerical agreement exceeds its declared tolerance.")
    if report["observations"] != fixture["observation_tolerance"] or report["actions"] != fixture["action_tolerance"]:
        raise ValueError("Browser measurement tolerances differ from their references.")
    return report


def collect_browser_parity():
    source = read_json("runs/browser-parity.json")
    if source.get("error") or not source.get("result"):
        raise ValueError("Browser measurements did not complete.")
    report = check_browser_parity(source["result"])
    for path in ["results/browser-parity.json", "web/public/data/browser-parity.json"]:
        write_json(path, report)
    return {"action_graphs": len(report["reports"])}

def write_posters():
    """Extract a still frame without carrying container metadata into the image."""
    import subprocess
    import imageio_ffmpeg
    from PIL import Image
    result = {}
    for video in sorted(Path("web/public/media").glob("*.mp4")):
        poster = video.with_suffix(".png")
        if not poster.exists():
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video),
                            "-frames:v", "1", "-map_metadata", "-1", "-y", str(poster)], check=True)
            with Image.open(poster) as source:
                pixels = source.convert("RGB").copy()
            pixels.save(poster)
        result[poster.name] = hashlib.sha256(poster.read_bytes()).hexdigest()
    return result


def check_site_assets(complete=False):
    """Check distributed measurements, physics and model files against their sources."""
    folder = Path("web/public")
    for name in ["summary", "practice", "mode-paths", "training"]:
        if read_json(folder/f"data/{name}.json") != read_json(f"results/{name}.json"):
            raise ValueError("Site measurements differ from their source records.")
    if read_json(folder/"data/timing.json") != read_json("results/timing/summary.json"):
        raise ValueError("Site timing differs from its result summary.")
    for source in Path("assets").rglob("*"):
        if source.suffix not in {".xml", ".stl", ".obj"}:
            continue
        target = folder/source
        if target.read_bytes() != source.read_bytes():
            raise ValueError("Browser physics assets differ from native simulation.")
    training = read_json("results/training.json")["runs"]
    planned_training = read_json("configs/training_matrix.json")["runs"]
    expected_training = {f"{item['task']}/{item['input']}-{item['family']}-{item['count']}-{item['seed']}": item for item in planned_training}
    numerical_hash = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes()
                                             for name in ["training.py", "policies.py", "solvers.py"])).hexdigest()
    compatibility = read_json("configs/training_source.json")
    if compatibility["current_code_sha256"] != numerical_hash:
        raise ValueError("Training source compatibility requires its declared numerical source.")
    fixture = Path(compatibility["fixture"])
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != compatibility["fixture_sha256"]:
        raise ValueError("Training output reference differs from its declared hash.")
    if len({row["id"] for row in training}) != len(training):
        raise ValueError("Training records contain a repeated configuration.")
    for row in training:
        item = expected_training.get(row["id"])
        compatible = (row["training_code_sha256"] == compatibility["compatible_code_sha256"]
                      and row["policy"]["horizon"] == compatibility["horizon"])
        if item is None or (row["training_code_sha256"] != numerical_hash and not compatible):
            raise ValueError("Training provenance differs from the numerical source.")
        if row["input"] != item["input"] or row["steps"] != item["steps"] or any(row["configuration"][key] != item[key] for key in ["task", "family", "count", "seed"]):
            raise ValueError("Training metadata differs from the declared configuration.")
    available = read_json(folder/"models/available.json")
    expected = {(task, family) for task in ["push", "insert"] for family in ["bc", "act", "flow", "student", "practiced"]}
    if selected_settings().get("delay", {}).get("horizon", 8) != 8:
        expected.update((task, "flow-long") for task in ["push", "insert"])
    if Path("configs/noisy_promotion.json").exists():
        expected.add(("push", "flow-noisy"))
    actual = {(task, family) for task, entries in available.items() for family in entries}
    if complete and len(read_json("results/training.json")["runs"]) != len(read_json("configs/training_matrix.json")["runs"]):
        raise ValueError("The main training records are incomplete.")
    if complete and actual != expected:
        raise ValueError("The required browser models are incomplete.")
    for task, family in actual:
        row = available[task][family]
        model = folder/"models"/row["file"]
        if model.stat().st_size != row["bytes"] or hashlib.sha256(model.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Browser model manifest differs from the distributed file.")
    for model in (folder/"models").glob("*.onnx"):
        metadata = model.with_suffix(".json")
        if metadata.exists():
            digest = read_json(metadata).get("sha256")
            if digest and digest != hashlib.sha256(model.read_bytes()).hexdigest():
                raise ValueError("Export metadata differs from the model.")
    fixture = read_json(folder/"data/policy-parity.json")
    checked = {model["file"]: model["sha256"] for case in fixture["cases"] for model in case["models"]}
    expected_checks = {row["file"]: row["sha256"] for entries in available.values() for row in entries.values()}
    for task, entries in available.items():
        for family in ["flow", "flow-long", "flow-noisy"]:
            if family in entries:
                name = f"{task}-{family}-rtc.onnx"
                expected_checks[name] = read_json(folder/"models"/name.replace(".onnx", ".json"))["sha256"]
    if fixture.get("schema_version") != 2 or checked != expected_checks:
        raise ValueError("Browser parity references do not cover the distributed policies and real-time guidance.")
    parity = Path("results/browser-parity.json")
    if parity.exists():
        measured = check_browser_parity(read_json(parity))
        if read_json(folder/"data/browser-parity.json") != measured:
            raise ValueError("Site browser measurements differ from their result records.")
    elif complete:
        raise ValueError("Browser numerical measurements are missing.")
    clips = read_json(folder/"data/replays.json")["clips"]
    if complete and {row["id"] for row in clips} != {row["id"] for row in read_json("configs/recordings.json")["clips"]}:
        raise ValueError("The required recordings are incomplete.")
    for clip in clips:
        video = folder/clip["video"]
        record = read_json(folder/clip["record"])
        if hashlib.sha256(video.read_bytes()).hexdigest() != record["video_sha256"]:
            raise ValueError("A recorded video differs from its episode record.")
        if not video.with_suffix(".png").exists():
            raise ValueError("A recording has no still frame.")
    summary = read_json("results/summary.json")
    if complete and summary["coverage"]["conditions"] != summary["coverage"]["planned_conditions"]:
        raise ValueError("The planned experiment records are incomplete.")
    return {"models": len(actual), "recordings": len(clips), "checked": True}
