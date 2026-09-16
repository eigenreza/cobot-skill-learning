"""Quantized exports and matched native inference measurements."""

import hashlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from .export import clean_model, export_checkpoint, export_model, session
from .training import load_policy, load_trajectories, seed_everything
from .studies import atomic_json


class CalibrationInputs(CalibrationDataReader):
    def __init__(self, observations, noise, names):
        self.values = iter([{name: value for name, value in
                            {"observation": observations[i:i+1], "noise": noise[i:i+1]}.items()
                            if name in names} for i in range(len(observations))])

    def get_next(self):
        return next(self.values, None)


def quantize_model(source, destination, observations, noise):
    source, destination = Path(source), Path(destination)
    prepared = destination.with_suffix(".prepared.onnx")
    quant_pre_process(str(source), str(prepared), skip_optimization=True)
    names = {item.name for item in session(source).get_inputs()}
    quantize_static(str(prepared), str(destination), CalibrationInputs(observations, noise, names),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8, per_channel=True,
                    op_types_to_quantize=["MatMul", "Gemm"],
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
    clean_model(destination)
    prepared.unlink()
    nodes = onnx.load(destination).graph.node
    if not any(node.op_type == "QuantizeLinear" for node in nodes):
        raise ValueError("No quantized operations were produced.")
    return destination


def timing_summary(values, block=25, resamples=2000):
    values = np.asarray(values, dtype=float)
    if len(values) < 30:
        return {"status": "too few", "calls": len(values)}
    rng = np.random.default_rng(7301)
    starts = rng.integers(len(values), size=(resamples, int(np.ceil(len(values)/block))))
    indices = (starts[:, :, None] + np.arange(block)) % len(values)
    samples = values[indices.reshape(resamples, -1)[:, :len(values)]]
    statistics = np.quantile(samples, [.5, .99], axis=1)
    result = {"status": "measured", "calls": len(values), "observed_max": float(values.max()),
              "confidence": .95, "resamples": resamples, "block_size": block}
    for index, (name, q) in enumerate([("p50", .5), ("p99", .99)]):
        low, high = np.quantile(statistics[index], [.025, .975])
        result[name] = {"value": float(np.quantile(values, q)), "low": float(low), "high": float(high)}
    return result


class OnnxPolicy:
    def __init__(self, path, horizon=8):
        self.engine = session(path)
        self.config = SimpleNamespace(horizon=horizon)
        self.names = {item.name for item in self.engine.get_inputs()}

    def sample(self, observation, noise=None, steps=8, solver="euler"):
        if noise is None:
            noise = torch.randn(len(observation), self.config.horizon, 3)
        feeds = {"observation": observation.numpy(), "noise": noise.numpy()}
        output = self.engine.run(None, {name: feeds[name] for name in self.names})[0]
        return torch.from_numpy(output)


def prepare_deployment(checkpoint, folder, practiced=False):
    seed_everything(7301)
    checkpoint, folder = Path(checkpoint), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if practiced:
        from .practice import load_practiced
        policy, stored = load_practiced(checkpoint)
        export_model(policy, folder/"float.onnx")
    else:
        policy, stored = load_policy(checkpoint)
        export_checkpoint(checkpoint, folder/"float.onnx")
    cfg = stored["run_config"]
    observations, _ = load_trajectories(cfg["task"], cfg["count"])
    rng = np.random.default_rng(7301)
    selected = rng.choice(len(observations), size=256, replace=False)
    inputs = observations[selected].numpy().astype(np.float32)
    noise = rng.normal(size=(256, 8, 3)).astype(np.float32)
    quantize_model(folder/"float.onnx", folder/"int8.onnx", inputs[:128], noise[:128])
    floating, quantized = session(folder/"float.onnx"), session(folder/"int8.onnx")
    errors, parity = [], []
    for obs, z in zip(inputs[128:], noise[128:], strict=True):
        feeds = {"observation": obs[None], "noise": z[None]}
        feed = {item.name: feeds[item.name] for item in floating.get_inputs()}
        reference = floating.run(None, feed)[0]
        actual = quantized.run(None, feed)[0]
        errors.append(float(np.abs(actual-reference).max()))
        with torch.no_grad():
            native = policy.sample(torch.from_numpy(obs[None]), torch.from_numpy(z[None])).numpy()
        parity.append(float(np.abs(reference-native).max()))
    if max(parity) > 2e-5:
        raise ValueError("Native export parity exceeded tolerance.")
    np.savez(folder/"timing-inputs.npz", observation=inputs[128:192], noise=noise[128:192])
    np.savetxt(folder/"timing-inputs.txt", np.c_[inputs[128:192], noise[128:192].reshape(64, -1)], fmt="%.9g")
    manifest = {"training": cfg, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "method": "static-per-channel-s8s8-qdq", "calibration_inputs": 128,
                "quantized_operators": ["MatMul", "Gemm"], "calibration_split": "training",
                "parity_max_absolute_error": max(parity), "quantization_max_absolute_error": max(errors),
                "error_inputs": 128, "seed": 7301,
                "models": {name: {"sha256": hashlib.sha256((folder/name).read_bytes()).hexdigest(),
                                  "bytes": (folder/name).stat().st_size}
                           for name in ["float.onnx", "int8.onnx"]}}
    atomic_json(folder/"manifest.json", manifest)
    return manifest


def time_python(folder, calls=1000, hardware="Intel Core i7-1165G7", load="concurrent studies"):
    folder = Path(folder)
    inputs = np.load(folder/"timing-inputs.npz")
    result = {"hardware": hardware, "backend": "ONNX Runtime CPU", "threads": 1, "load": load,
              "warmup": 100, "models": {}, "manifest_sha256": hashlib.sha256((folder/"manifest.json").read_bytes()).hexdigest()}
    for name in ["float", "int8"]:
        engine = session(folder/f"{name}.onnx")
        feeds = [{item.name: inputs[item.name][i:i+1] for item in engine.get_inputs()}
                 for i in range(len(inputs["observation"]))]
        for index in range(100):
            engine.run(None, feeds[index % len(feeds)])
        durations = []
        for index in range(calls):
            start = time.perf_counter_ns()
            engine.run(None, feeds[index % len(feeds)])
            durations.append((time.perf_counter_ns()-start)/1e6)
        result["models"][name] = {"milliseconds": durations, "summary": timing_summary(durations)}
    atomic_json(folder/"python-timing.json", result)
    return result


def time_cpp(executable, folder, calls=1000, load="concurrent studies"):
    folder = Path(folder)
    result = {"hardware": "Intel Core i7-1165G7", "backend": "ONNX Runtime CPU C++", "threads": 1,
              "load": load, "models": {}, "manifest_sha256": hashlib.sha256((folder/"manifest.json").read_bytes()).hexdigest()}
    data = np.load(folder/"timing-inputs.npz")
    for name in ["float", "int8"]:
        output = folder/f"cpp-{name}.json"
        subprocess.run([str(Path(executable).resolve()), str((folder/f"{name}.onnx").resolve()),
                        str((folder/"timing-inputs.txt").resolve()), str(output.resolve()), str(calls), "20"], check=True)
        measured = json.loads(output.read_text(encoding="utf-8"))
        engine = session(folder/f"{name}.onnx")
        expected = engine.run(None, {item.name: data[item.name][:1] for item in engine.get_inputs()})[0].flatten()
        error = float(np.abs(expected-measured["first_output"]).max())
        if error > 2e-5:
            raise ValueError("C++ output differs from Python output.")
        measured["parity_max_absolute_error"] = error
        measured["summary"] = {key: timing_summary(measured[key]) for key in
                               ["inference_ms", "start_lateness_ms", "start_interval_ms"]}
        measured["missed_periods"] = int(np.sum(np.asarray(measured["start_lateness_ms"]) >= 20))
        result["models"][name] = measured
    atomic_json(folder/"cpp-timing.json", result)
    return result


def evaluate_export(folder, kind, split="validation", episodes=100):
    from .env import ManipulationEnv
    from .evaluation import rollout_policy
    from .reproducibility import verify_splits
    verify_splits(Path("configs"))
    seed_everything(7301)
    folder = Path(folder)
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["training"]
    settings = {"split": split, "episodes": episodes, "model_sha256": manifest["models"][kind+".onnx"]["sha256"],
                "code_sha256": hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
                    ["deployment.py", "evaluation.py", "env.py", "tasks.py"])).hexdigest()}
    output = folder/f"{split}-{kind}.json"
    document = {"training": cfg, "settings": settings, "episodes": []}
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous["settings"] != settings:
            raise ValueError("Export evaluation settings changed.")
        document = previous
    seeds = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))[split][:episodes]
    if len(seeds) != episodes:
        raise ValueError("Frozen split is shorter than requested.")
    model = OnnxPolicy(folder/f"{kind}.onnx")
    environment = ManipulationEnv(cfg["task"])
    try:
        for seed in seeds[len(document["episodes"]):]:
            row = rollout_policy(environment, model, seed, cfg["seed"])
            document["episodes"].append(row)
            atomic_json(output, document)
    finally:
        environment.close()
    return document


def check_deployment(checkpoint, folder, timing=False, executable=None):
    folder = Path(folder)
    if not (folder/"manifest.json").exists():
        prepare_deployment(checkpoint, folder)
    else:
        metadata = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        if metadata["checkpoint_sha256"] != hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest():
            raise ValueError("Exported checkpoint changed.")
    for split in ["validation", "evaluation"]:
        for kind in ["float", "int8"]:
            evaluate_export(folder, kind, split)
    if timing:
        time_python(folder)
        if executable:
            time_cpp(executable, folder)
    atomic_json(folder/"complete.json", {"evaluation_episodes_per_split": 100, "variants": ["float", "int8"]})
