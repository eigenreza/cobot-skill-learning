"""Restartable practice, distillation and image refinement schedules."""

import hashlib
import json
from pathlib import Path
import time
from .studies import atomic_json


def teacher_selection():
    choices={}
    for task in ["push","insert"]:
        counts=[]
        for count in [10,25,50,100,200]:
            episodes=[];hashes=[]
            for seed in [401,809,1601]:
                path=Path(f"runs/studies/validation/{task}-state-flow-{count}-{seed}.json")
                try:document=json.loads(path.read_text(encoding="utf-8"))
                except (OSError,json.JSONDecodeError):return None
                if len(document["episodes"])!=100:return None
                episodes.extend(document["episodes"]);hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            counts.append({"count":count,"successes":sum(row["success"] for row in episodes),
                           "episodes":len(episodes),"validation_sha256":hashes})
        selected=max(counts,key=lambda row:(row["successes"],-row["count"]))
        choices[task]={"count":selected["count"],"validation":counts}
    atomic_json("runs/teacher_selection.json",choices)
    return choices



def completed_study(kind, task, target, base, calibration, settings):
    """Skip completed checkpoints only when their declared inputs and parameters match."""
    target, base = Path(target), Path(base)
    if not (target/"last.pt").exists() or not base.exists():
        return False
    try:
        metrics = json.loads((target/"metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    digest = hashlib.sha256(base.read_bytes()).hexdigest()
    if kind in {"practice", "adaptation", "help"}:
        values = metrics["settings"]
        if len(metrics["episodes"]) < 200 or values["base_sha256"] != digest:
            return False
        if kind == "help":
            return Path(calibration).exists() and values["calibration_sha256"] == hashlib.sha256(Path(calibration).read_bytes()).hexdigest()
        if values.get("perturbation", {}) != ({"mass_multiplier":2.} if kind == "adaptation" else {}):
            return False
        if values["first_seed"] != (50000 if kind == "adaptation" else 40000):
            return False
        expected = {"strength":.25, "learning_rate":.0003, "residual_penalty":0.}
        if kind == "practice":
            expected |= {key:value for key,value in settings.get("practice", {}).get(task, {}).items() if key in expected}
        return all(values.get(key, 0. if key == "residual_penalty" else None) == value for key,value in expected.items())
    if kind == "student":
        expected = {"steps":10000,"pairs":16384,"bc_weight":0.,"device":"cpu"} | settings.get("student", {}).get(task, {})
        values = metrics["distillation"]
        return (metrics["steps"] >= expected["steps"] and metrics["device"] == expected["device"]
                and values["teacher_sha256"] == digest and values["pairs"] == expected["pairs"]
                and values.get("bc_weight", 0.) == expected["bc_weight"])
    if kind.startswith("image-"):
        expected = settings.get("vision", {}) if kind == "image-trainable" else {}
        values = metrics["refinement"]
        return (metrics["steps"] >= expected.get("steps", 2000) and values["initial_checkpoint_sha256"] == digest
                and bool(values.get("augmentation")) == expected.get("augmentation", False)
                and values["train_encoder"] == (kind == "image-trainable")
                and values["encoder_learning_rate"] == expected.get("encoder_learning_rate", .00001))
    if kind == "chunks":
        return (metrics["steps"] >= settings["delay"]["steps"]
                and metrics["config"].get("horizon",8) == settings["delay"]["horizon"])
    return False

def run_supplementary_training(max_hours=12):
    from .practice import practice
    from .help_seeking import help_seeking
    from .distillation import distill
    from .vision_training import refine_images
    from .training import train
    from .site_assets import selected_settings
    settings=selected_settings()
    began=time.perf_counter();complete=[];errors={};pending=[]
    for kind in ["practice","help","adaptation"]:
        for task in (["push"] if kind=="adaptation" else ["push","insert"]):
            for seed in [401,809,1601]:pending.append((kind,task,seed))
    for kind in ["student","image-frozen","image-trainable"]:
        for task in (["push","insert"] if kind=="student" else ["push"]):
            for seed in [401,809,1601]:pending.append((kind,task,seed))
    if settings.get("delay", {}).get("horizon", 8) != 8:
        pending.extend(("chunks", task, seed) for task in ["push", "insert"] for seed in [401,809,1601])
    while pending and time.perf_counter()-began<max_hours*3600:
        progressed=False
        for item in list(pending):
            kind,task,seed=item;label=f"{kind}/{task}-{seed}"
            base=Path(f"checkpoints/main/{task}/state-flow-50-{seed}/last.pt")
            calibration=Path(f"runs/calibration/{task}-flow-50-{seed}.json")
            target=Path("checkpoints/studies")/label
            if kind=="chunks":target=Path(f"checkpoints/studies/chunks/{task}-flow-50-{seed}")
            if kind=="help":
                calibration=Path(f"runs/helper-calibration/{task}-flow-50-{seed}.json") if "helper_monitor" in settings else calibration
                try:ready="thresholds" in json.loads(calibration.read_text(encoding="utf-8"))
                except (OSError,json.JSONDecodeError):ready=False
                if not ready:continue
            if kind=="student":
                selected=teacher_selection()
                if selected is None:continue
                base=Path(f"checkpoints/main/{task}/state-flow-{selected[task]['count']}-{seed}/last.pt")
            if kind.startswith("image-"):
                base=Path(f"checkpoints/main/push/image-flow-50-{seed}/last.pt")
                if kind=="image-trainable" and settings.get("vision", {}).get("count",50)!=50:
                    initial=Path(f"checkpoints/studies/image-initial/push-flow-{settings['vision']['count']}-{seed}")
                    train("push","flow",settings["vision"]["count"],seed,settings["vision"]["initial_steps"],"cuda",initial,root=Path("data/work/vision"))
                    base=initial/"last.pt"
                try:ready=json.loads(base.with_name("metrics.json").read_text(encoding="utf-8"))["steps"]>=10000
                except (OSError,json.JSONDecodeError):ready=False
                if not ready:continue
            if completed_study(kind,task,target,base,calibration,settings):
                complete.append(label);pending.remove(item);progressed=True
                continue
            atomic_json("runs/supplementary_training.json",{"completed":complete,"current":label,"pending":len(pending),"errors":errors})
            try:
                if kind in {"practice","adaptation"}:
                    practice(base,target,device="cpu",perturbation={"mass_multiplier":2.} if kind=="adaptation" else None,
                             first_seed=50000 if kind=="adaptation" else 40000,
                             **({key:value for key,value in settings.get("practice",{}).get(task,{}).items()
                                 if key in {"strength","learning_rate","residual_penalty"}} if kind=="practice" else {}))
                elif kind=="help":help_seeking(base,calibration,target,device="cpu")
                elif kind=="student":
                    options={key:value for key,value in settings.get("student",{}).get(task,{}).items() if key in {"steps","pairs","bc_weight","device"}}
                    distill(base,target,**({"device":"cpu"}|options))
                elif kind=="chunks":
                    train(task,"flow",50,seed,settings["delay"]["steps"],"cuda",target,horizon=settings["delay"]["horizon"])
                else:
                    options={key:value for key,value in settings.get("vision",{}).items() if key in {"steps","augmentation","encoder_learning_rate"}} if kind=="image-trainable" else {}
                    refine_images(base,target,device="cuda",train_encoder=kind=="image-trainable",**options)
                complete.append(label)
            except Exception as error:errors[label]=type(error).__name__+": "+str(error)
            pending.remove(item);progressed=True
            if time.perf_counter()-began>=max_hours*3600:break
        atomic_json("runs/supplementary_training.json",{"completed":complete,"current":None,"pending":len(pending),
                    "errors":errors,"wall_seconds":time.perf_counter()-began})
        if not progressed:time.sleep(10)
    return {"completed":complete,"pending":pending,"errors":errors}


def calibrate_studies():
    """Calibrate monitoring and helper control for their declared policy settings."""
    from .monitoring import calibrate, load_monitor
    from .site_assets import selected_settings
    settings = selected_settings()
    plans = [("calibration", settings.get("monitor", {}))]
    if "helper_monitor" in settings:
        plans.append(("helper-calibration", settings["helper_monitor"]))
    completed = []
    for folder, values in plans:
        options = {key:values[key] for key in ["episodes","alpha","window","rule","offset","split"] if key in values}
        expected = dict(episodes=200, alpha=.05, window=5, rule="both", offset=0, split="calibration") | options
        for task in ["push", "insert"]:
            for seed in [401,809,1601]:
                checkpoint = Path(f"checkpoints/main/{task}/state-flow-50-{seed}/last.pt")
                output = Path(f"runs/{folder}/{task}-flow-50-{seed}.json")
                complete = False
                if output.exists():
                    _, _, _, _, stored = load_monitor(checkpoint, output)
                    complete = len(stored["episodes"]) == expected["episodes"] and "thresholds" in stored
                    for key in ["alpha","window","rule","split","offset"]:
                        actual = stored.get("episode_offset" if key == "offset" else key,
                                            0 if key == "offset" else "both" if key == "rule" else None)
                        if actual != expected[key]:
                            raise ValueError("Saved calibration differs from the declared study settings.")
                if not complete:
                    calibrate(checkpoint, output, **options)
                completed.append(f"{folder}/{task}-{seed}")
    return {"completed": completed}
