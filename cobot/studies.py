"""Dependency-aware evaluation of fixed supplementary conditions."""

from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import hashlib
import json
from pathlib import Path
import time


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".partial")
    for attempt in range(10):
        try:
            temporary.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8");temporary.replace(path)
            return
        except OSError:
            if attempt==9:raise
            time.sleep(.05*(attempt+1))


def evaluate_condition(item):
    from .evaluation import evaluate,rollout_policy
    from .monitoring import load_monitor,monitored_rollout
    from .perturbations import PerturbedEnv
    from .reproducibility import verify_splits
    from .training import load_policy,seed_everything
    verify_splits(Path("configs"));seed_everything(7301)
    kind=item["kind"];path=Path(item["checkpoint"]);output=Path(item["output"])
    episodes=item.get("episodes",100);split=item.get("split","evaluation")
    if kind in {"solver","delay","validation","student"}:
        evaluate(path,split,episodes,item.get("steps",8),item.get("solver","euler"),
                 execute=item.get("execute",4),output=output,record=item.get("record",False),scheme=item.get("scheme"),delay_ms=item.get("delay_ms",0))
        return item["id"]
    if kind=="safety":
        from .safety_evaluation import evaluate_safety
        evaluate_safety(path,output,item["mode"],split,episodes,item.get("record",False),prediction_seconds=item.get("prediction_seconds",.5))
        return item["id"]
    if kind=="monitor":
        policy,density,thresholds,source,calibration=load_monitor(path,item["calibration"])
    elif kind=="practice":
        from .practice import load_practiced
        policy,source=load_practiced(path)
    else:policy,source=load_policy(path)
    config=source["run_config"]
    image_encoder=None
    if source.get("vision_weights") is not None:
        from .vision import ImageEncoder
        image_encoder=ImageEncoder().eval();image_encoder.load_state_dict(source["vision_weights"])
    names=["studies.py","evaluation.py","perturbations.py","env.py","tasks.py","policies.py","solvers.py","vision.py"]
    if kind=="monitor":names.append("monitoring.py")
    if kind=="practice":names.append("practice.py")
    code_hash=hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in names)).hexdigest()
    document={"settings":item,"training":config,"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
              "code_sha256":code_hash,"episodes":[]}
    if kind=="monitor":document["calibration_sha256"]=hashlib.sha256(Path(item["calibration"]).read_bytes()).hexdigest()
    if output.exists():
        existing=json.loads(output.read_text(encoding="utf-8"))
        for key in document:
            if key!="episodes" and existing[key]!=document[key]:raise ValueError("Study configuration changed.")
        document=existing
    seeds=json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))[split][:episodes]
    if len(seeds)!=episodes:raise ValueError("Requested more episodes than the frozen split.")
    env=PerturbedEnv(config["task"],item.get("perturbation"))
    try:
        for seed in seeds[len(document["episodes"]):]:
            if kind=="monitor":
                row=monitored_rollout(env,policy,density,seed,config["seed"],thresholds,record=item.get("record",False),window=calibration.get("window",5),rule=calibration.get("rule","both"))
            else:
                row=rollout_policy(env,policy,seed,config["seed"],record=item.get("record",False),image_encoder=image_encoder)
            document["episodes"].append(row);atomic_json(output,document)
            print(f"{item['id']}: {len(document['episodes'])}/{episodes}",flush=True)
    finally:env.close()
    return item["id"]


def ready(item):
    path=Path(item["checkpoint"])
    if not path.exists():return False
    if path.name=="last.pt" and "main" in path.parts:
        metrics=path.with_name("metrics.json")
        try:
            if json.loads(metrics.read_text(encoding="utf-8"))["steps"]<10000:return False
        except (OSError,json.JSONDecodeError,KeyError):return False
    if "calibration" in item:
        try:
            document=json.loads(Path(item["calibration"]).read_text(encoding="utf-8"))
            if "thresholds" not in document:return False
        except (OSError,json.JSONDecodeError):return False
    return True


def run_studies(config_path,workers=2,max_hours=30):
    config_path=Path(config_path);config=json.loads(config_path.read_text(encoding="utf-8"))
    pending=list(config["conditions"]);active={};completed=[];errors={};begin=time.perf_counter()
    progress=Path("runs")/(config_path.stem+"-progress.json")
    digest=hashlib.sha256(config_path.read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for item in list(pending):
                if len(active)>=workers or time.perf_counter()-begin>=max_hours*3600:break
                if ready(item):
                    active[pool.submit(evaluate_condition,item)]=item["id"];pending.remove(item)
            if active:
                done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    label=active.pop(future)
                    try:future.result();completed.append(label)
                    except Exception as error:errors[label]=type(error).__name__+": "+str(error)
            elif pending:time.sleep(10)
            state={"config_sha256":digest,"completed":completed,"active":list(active.values()),
                   "pending":len(pending),"errors":errors,"wall_seconds":time.perf_counter()-begin}
            atomic_json(progress,state)
            if state["wall_seconds"]>=max_hours*3600:break
    return state
