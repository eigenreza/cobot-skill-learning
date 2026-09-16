"""Matched single-thread sampling costs and portable timing tables."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .deployment import timing_summary
from .reporting import read_json, write_json
from .training import load_policy, load_trajectories, seed_everything


def time_solvers(checkpoint, output, calls=1000, load="idle"):
    seed_everything(7301)
    policy, stored = load_policy(checkpoint)
    cfg = stored["run_config"]
    observations, _ = load_trajectories(cfg["task"], cfg["count"])
    generator = torch.Generator().manual_seed(7301)
    selected = torch.randperm(len(observations), generator=generator)[:64]
    observations = observations[selected]
    noise = torch.randn(64, policy.config.horizon, 3, generator=generator)
    document = {"training": cfg, "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                "inputs_sha256": hashlib.sha256(observations.numpy().tobytes()+noise.numpy().tobytes()).hexdigest(),
                "hardware": "Intel Core i7-1165G7", "runtime": "PyTorch CPU", "version": torch.__version__,
                "threads": torch.get_num_threads(), "load": load, "warmup": 100, "conditions": []}
    solvers = ["euler", "heun", "multistep"] if policy.config.family in {"flow", "diffusion"} else ["euler"]
    counts = [1, 2, 4, 8, 16] if len(solvers)>1 else [1]
    with torch.inference_mode():
        for solver in solvers:
            for steps in counts:
                for index in range(100):
                    i = index % len(observations)
                    policy.sample(observations[i:i+1], noise[i:i+1], steps=steps, solver=solver)
                durations = []
                for index in range(calls):
                    i = index % len(observations)
                    began = time.perf_counter_ns()
                    policy.sample(observations[i:i+1], noise[i:i+1], steps=steps, solver=solver)
                    durations.append((time.perf_counter_ns()-began)/1e6)
                document["conditions"].append({"solver": solver, "steps": steps,
                    "field_evaluations": steps*(2 if solver=="heun" else 1),
                    "milliseconds": durations, "summary": timing_summary(durations)})
                write_json(output, document)
    return document



def speedup_interval(teacher, student, block=25, resamples=2000, seed=7301):
    """Ratio of medians, independently resampling contiguous call blocks in each run."""
    groups = [np.asarray(values, dtype=float) for values in [teacher, student]]
    if any(len(values) < 1000 or not np.isfinite(values).all() or np.any(values <= 0) for values in groups):
        raise ValueError("Speedup requires at least 1,000 positive finite timings per policy.")
    rng = np.random.default_rng(seed)
    medians = []
    for values in groups:
        starts = rng.integers(len(values), size=(resamples, int(np.ceil(len(values)/block))))
        indices = (starts[:, :, None]+np.arange(block)) % len(values)
        medians.append(np.median(values[indices.reshape(resamples, -1)[:, :len(values)]], axis=1))
    low, high = np.quantile(medians[0]/medians[1], [.025, .975])
    return {"status": "measured", "mean": float(np.median(groups[0])/np.median(groups[1])),
            "low": float(low), "high": float(high), "calls_per_policy": [len(values) for values in groups],
            "training_seeds": 1, "confidence": .95, "resamples": resamples, "block_size": block,
            "statistic": "teacher median divided by student median",
            "bootstrap_unit": "independent circular blocks of calls within each timing run"}


def student_speedups(root):
    root = Path(root)
    reports = []
    for task in ["push", "insert"]:
        teacher_path = root/f"solver-{task}-{'teacher' if task == 'push' else 'flow'}-401.json"
        student_path = root/f"solver-{task}-student-401.json"
        if not teacher_path.exists() or not student_path.exists():
            continue
        teacher, student = read_json(teacher_path), read_json(student_path)
        for key in ["inputs_sha256", "hardware", "runtime", "version", "threads", "load", "warmup"]:
            if teacher[key] != student[key]:
                raise ValueError("Student speedup requires matching inputs and runtime settings.")
        if any(teacher["training"][key] != student["training"][key] for key in ["task", "count", "seed"]):
            raise ValueError("Student speedup requires its matching teacher and training seed.")
        timings = [next(row for row in source["conditions"] if row["solver"] == "euler" and row["steps"] == steps)
                   for source, steps in [(teacher, 8), (student, 1)]]
        for row in timings:
            if timing_summary(row["milliseconds"]) != row["summary"]:
                raise ValueError("Speedup timing statistics differ from recorded calls.")
        reports.append({"task": task, "count": student["training"]["count"], "training_seed": student["training"]["seed"],
                        "hardware": teacher["hardware"], "runtime": teacher["runtime"], "threads": teacher["threads"],
                        "teacher_steps": 8, "student_steps": 1, "inputs_sha256": teacher["inputs_sha256"],
                        "teacher_checkpoint_sha256": teacher["checkpoint_sha256"],
                        "student_checkpoint_sha256": student["checkpoint_sha256"],
                        "teacher_p50": timings[0]["summary"]["p50"], "student_p50": timings[1]["summary"]["p50"],
                        "speedup": speedup_interval(*[row["milliseconds"] for row in timings])})
    return reports

def export_timing_results(root="results/timing"):
    root = Path(root)
    for folder in sorted(Path("runs/deployment").glob("*-401")):
        if (folder/"manifest.json").exists():
            write_json(root/(folder.name+"-manifest.json"), read_json(folder/"manifest.json"))
        for runtime in ["python", "cpp"]:
            source = folder/f"{runtime}-timing.json"
            if source.exists():
                write_json(root/(folder.name+"-"+runtime+".json"), read_json(source))
    browser = Path("runs/browser-timing.json")
    if browser.exists():
        write_json(root/"browser.json", check_browser_timing(read_json(browser)))
    for path in sorted(Path("runs/solver-timing").glob("*.json")):
        source = read_json(path)
        if source["conditions"] and all(row["summary"].get("calls",0)>=1000 for row in source["conditions"]):
            write_json(root/("solver-"+path.name), source)
    return render_timing_results(root)


def render_timing_results(root="results/timing", check=False):
    """Rebuild timing tables from portable per-call records without checkpoints."""
    root = Path(root)
    rows, unavailable = [], []

    def verified(values, expected):
        measured = timing_summary(values)
        if measured != expected:
            raise ValueError("Stored timing statistics differ from the recorded calls.")
        return measured

    def training_record(model, source=None, precision=None):
        path = root/f"{model}-manifest.json"
        if not path.exists():
            return None
        manifest = read_json(path)
        if source is not None and source.get("manifest_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Timing model manifest differs from the measured artifact.")
        if precision is not None:
            kind, digest = precision
            if digest is not None and digest != manifest["models"][kind+".onnx"]["sha256"]:
                raise ValueError("Browser timing model differs from its training record.")
        return manifest["training"]

    def table_row(runtime, model, precision, hardware, summary, load, **extra):
        if summary.get("calls", 0)<1000:
            return
        item = {"runtime": runtime, "model": model, "precision": precision, "hardware": hardware,
                "calls": summary["calls"], "maximum_ms": summary["observed_max"], "load": load, **extra}
        for key in ["p50", "p99"]:
            item[key] = {"status": "measured", "mean": summary[key]["value"],
                         "low": summary[key]["low"], "high": summary[key]["high"],
                         "episodes": summary["calls"], "training_seeds": 1}
        rows.append(item)

    for task in ["insert", "push"]:
        for family in ["flow", "student"]:
            model = f"{task}-{family}-401"
            for runtime in ["python", "cpp"]:
                path = root/f"{model}-{runtime}.json"
                if not path.exists():
                    continue
                source = read_json(path)
                for precision, record in source["models"].items():
                    if runtime == "cpp":
                        summary = {key: verified(record[key], record["summary"][key]) for key in
                                   ["inference_ms", "start_lateness_ms", "start_interval_ms"]}
                        result, jitter, intervals = (summary[key] for key in
                                                     ["inference_ms", "start_lateness_ms", "start_interval_ms"])
                        missed = int(np.sum(np.asarray(record["start_lateness_ms"]) >= record["period_ms"]))
                        if missed != record["missed_periods"]:
                            raise ValueError("Missed-period count differs from the recorded starts.")
                    else:
                        result = verified(record["milliseconds"], record["summary"])
                        jitter, intervals, missed = None, None, None
                    table_row("C++ at 50 Hz" if runtime=="cpp" else "Python", model,
                              "INT8" if precision=="int8" else "FP32", source["hardware"], result, source["load"],
                              jitter=jitter, intervals=intervals, missed_periods=missed, training=training_record(model, source))
    browser = root/"browser.json"
    if browser.exists():
        source = read_json(browser)
        unavailable = source.get("unavailable", [])
        for record in source["measurements"]:
            table_row("Browser "+record["backend"], record["model"], "INT8" if "int8" in record["model"] else "FP32",
                      source["hardware"]+"; "+source["browser"], timing_summary(record["milliseconds"]), source["load"],
                      training=training_record(Path(record["model"]).stem.replace("-int8", "")+"-401",
                                               precision=("int8" if "int8" in record["model"] else "float", record.get("model_sha256"))))
    solver = []
    for path in sorted(root.glob("solver-*.json")):
        source = read_json(path)
        if not source["conditions"] or any(len(row["milliseconds"])<1000 for row in source["conditions"]):
            continue
        for row in source["conditions"]:
            verified(row["milliseconds"], row["summary"])
        solver.append({key: value for key, value in source.items() if key != "conditions"} |
                      {"conditions": [{key: value for key, value in row.items() if key != "milliseconds"}
                                      for row in source["conditions"]]})
    report = {"rows": rows, "unavailable": unavailable, "solvers": solver, "student_speedups": student_speedups(root),
              "interval_method": "Circular block bootstrap over calls; block size 25, 2000 resamples, seed 7301."}
    for path in [root/"summary.json", Path("web/public/data/timing.json")]:
        if check:
            if read_json(path) != report:
                raise ValueError("A timing table differs from the recorded calls.")
        else:
            write_json(path, report)
    return report


def check_browser_timing(source):
    from .export import session
    for record in source["measurements"]:
        model = Path("web/public/models")/record["model"]
        inputs = model.with_name(model.stem.replace("-int8", "")+"-timing-inputs.json")
        if hashlib.sha256(model.read_bytes()).hexdigest() != record.get("model_sha256"):
            raise ValueError("Browser timing model hash is missing or differs.")
        if hashlib.sha256(inputs.read_bytes()).hexdigest() != record.get("inputs_sha256"):
            raise ValueError("Browser timing input hash is missing or differs.")
        values = read_json(inputs)
        engine = session(model)
        expected = engine.run(None, {item.name: np.asarray(values[item.name][:1], dtype=np.float32)
                                     for item in engine.get_inputs()})[0].flatten()
        error = float(np.max(np.abs(expected-np.asarray(record["firstOutput"]))))
        if error > 2e-5:
            raise ValueError("Browser timing output differs from native inference.")
        record["parity_max_absolute_error"] = error
    return source
