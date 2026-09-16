"""Evaluation after each fixed practice budget and completed refinement."""

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
from pathlib import Path
import time

from .studies import atomic_json, evaluate_condition, ready


def trained(item):
    if not ready(item):
        return False
    if "required_steps" in item:
        try:
            metrics = json.loads(Path(item["checkpoint"]).with_name("metrics.json").read_text(encoding="utf-8"))
            return metrics["steps"] >= item["required_steps"]
        except (OSError, KeyError, json.JSONDecodeError):
            return False
    return True


def run_derived(config_path, workers=1, max_hours=30):
    config_path = Path(config_path)
    pending = json.loads(config_path.read_text(encoding="utf-8"))["conditions"]
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    began = time.perf_counter()
    active, completed, errors = {}, [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for item in list(pending):
                if len(active) >= workers or time.perf_counter() - began >= max_hours * 3600:
                    break
                if trained(item):
                    active[pool.submit(evaluate_condition, item)] = item["id"]
                    pending.remove(item)
            if active:
                done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    label = active.pop(future)
                    try:
                        future.result()
                        completed.append(label)
                    except Exception as error:
                        errors[label] = type(error).__name__ + ": " + str(error)
            elif pending:
                time.sleep(10)
            state = {"config_sha256": digest, "completed": completed, "active": list(active.values()),
                     "pending": len(pending), "errors": errors, "wall_seconds": time.perf_counter() - began}
            atomic_json("runs/derived_matrix-progress.json", state)
            if state["wall_seconds"] >= max_hours * 3600:
                break
    return state
