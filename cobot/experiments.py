"""Restartable sequences of independently seeded training runs."""

import hashlib
import json
from pathlib import Path
import time

from .training import train


def train_matrix(config_path=Path("configs/training_matrix.json"), max_hours=10):
    config_path=Path(config_path)
    config=json.loads(config_path.read_text(encoding="utf-8"))
    progress_path=Path("runs/training_matrix.json")
    progress_path.parent.mkdir(parents=True,exist_ok=True)
    progress={"config_sha256":hashlib.sha256(config_path.read_bytes()).hexdigest(),"completed":[],"current":None}
    began=time.perf_counter()
    for item in config["runs"]:
        if time.perf_counter()-began>max_hours*3600:
            progress["status"]="time_limit"
            progress_path.write_text(json.dumps(progress,indent=2)+"\n",encoding="utf-8")
            return progress
        label=f"{item['task']}/{item['input']}-{item['family']}-{item['count']}-{item['seed']}"
        progress["current"]=label
        progress["status"]="training"
        progress_path.write_text(json.dumps(progress,indent=2)+"\n",encoding="utf-8")
        root=Path("data/work/vision") if item["input"]=="image" else Path("data/raw")
        train(item["task"],item["family"],item["count"],item["seed"],item["steps"],
              config["device"],Path("checkpoints/main")/label,root,config["batch_size"])
        progress["completed"].append(label)
        progress["wall_seconds"]=time.perf_counter()-began
    progress["current"]=None
    progress["status"]="complete"
    progress_path.write_text(json.dumps(progress,indent=2)+"\n",encoding="utf-8")
    return progress


def _evaluate_item(item):
    from .evaluation import evaluate
    label=f"{item['task']}/{item['input']}-{item['family']}-{item['count']}-{item['seed']}"
    checkpoint=Path("checkpoints/main")/label/"last.pt"
    output=Path("runs/main")/(label+".json")
    evaluate(checkpoint,split="evaluation",episodes=100,output=output)
    return label


def evaluate_matrix(config_path=Path("configs/training_matrix.json"),workers=2,max_hours=16):
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
    from .studies import atomic_json
    config=json.loads(Path(config_path).read_text(encoding="utf-8"))
    pending=list(config["runs"]);active={};completed=[];errors={};began=time.perf_counter()
    progress_path=Path("runs/evaluation_matrix.json")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for item in list(pending):
                if len(active)>=workers:break
                label=f"{item['task']}/{item['input']}-{item['family']}-{item['count']}-{item['seed']}"
                metrics=Path("checkpoints/main")/label/"metrics.json"
                if not metrics.exists():continue
                try:ready=json.loads(metrics.read_text(encoding="utf-8"))["steps"]>=item["steps"]
                except (json.JSONDecodeError,OSError):continue
                if not ready:continue
                active[pool.submit(_evaluate_item,item)]=label;pending.remove(item)
            if active:
                done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    label=active.pop(future)
                    try:future.result();completed.append(label)
                    except Exception as error:errors[label]=type(error).__name__+": "+str(error)
            elif pending:time.sleep(10)
            state={"completed":completed,"active":list(active.values()),"pending":len(pending),
                   "errors":errors,"wall_seconds":time.perf_counter()-began}
            atomic_json(progress_path,state)
            if state["wall_seconds"]>=max_hours*3600:break
    return state
