"""Stage the validation-selected recovery-trained model for browser export."""

import hashlib
from pathlib import Path
import shutil

from .extension_summaries import summarize_noisy
from .reporting import read_json, write_json


def stage_noisy_live(folder):
    report = summarize_noisy(read_json("results/extensions/noisy-experts.json"))
    promotion = report["live_promotion"]
    if not promotion["qualifies"]:
        raise ValueError("Noisy Flow did not meet the declared live promotion rule.")
    count, seed = promotion["count"], promotion["representative_seed"]
    level = report["selection"][str(count)]
    source = Path(folder) / "training" / f"{level}-{count}-{seed}"
    document = read_json("results/extensions/noisy-experts.json")
    selected = [r for r in document["evaluation"] if r["training"]["seed"] == seed
                and r["settings"]["count"] == count and r["settings"]["source"] == "noisy"]
    digest = hashlib.sha256((source / "last.pt").read_bytes()).hexdigest()
    if not selected or any(r["provenance"]["checkpoint_sha256"] != digest for r in selected):
        raise ValueError("Noisy browser checkpoint differs from the frozen selected model.")
    target = Path("checkpoints/studies/noisy-experts/push-401")
    target.mkdir(parents=True, exist_ok=True)
    for name in ["last.pt", "metrics.json"]:
        shutil.copyfile(source / name, target / name)
    settings = {"task": "push", "count": count, "seed": seed, "noise_std": level,
                "checkpoint_sha256": digest, "default": promotion["default"],
                "precision": "FP32", "source": "results/extensions/noisy-experts.json"}
    write_json("configs/noisy_promotion.json", settings)
    return settings
