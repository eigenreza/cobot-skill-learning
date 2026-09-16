"""Monitor-selected expert corrections and aggregate-data fine-tuning."""

from collections import deque
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .datasets import chunk_indices, source_hash
from .env import ManipulationEnv
from .experts import ScriptedExpert
from .monitoring import RollingMonitor, action_spread, load_monitor
from .training import load_trajectories, seed_everything


class AssistanceGate:
    def __init__(self):
        self.alarm_tick=None
        self.helping=False
        self.clear_samples=0
        self.interventions=0

    def update(self, alarm, tick, on_track=False, sampled=False):
        if self.helping:
            if sampled:self.clear_samples=self.clear_samples+1 if not alarm and on_track else 0
            if self.clear_samples>=5:
                self.helping=False;self.alarm_tick=None;self.clear_samples=0
        elif alarm and self.alarm_tick is None:self.alarm_tick=tick
        if self.alarm_tick is not None and not self.helping and tick-self.alarm_tick>=10:
            self.helping=True;self.interventions+=1;self.clear_samples=0
        return "helper" if self.helping else "slow" if self.alarm_tick is not None else "policy"


def correction_chunks(segments,horizon=8):
    if not segments:return torch.empty(0,56),torch.empty(0,horizon,3)
    observations=np.concatenate([segment[0] for segment in segments]).astype(np.float32)
    actions=np.concatenate([segment[1] for segment in segments]).astype(np.float32)
    ends=np.cumsum([len(segment[1]) for segment in segments])
    return torch.from_numpy(observations),torch.from_numpy(actions[chunk_indices(ends,horizon)])


def collect_corrections(env, learner, base, density, thresholds, seed, training_seed, device="cpu"):
    observation=env.reset(seed);previous=observation.copy()
    primary=torch.Generator(device=device).manual_seed(seed+training_seed*100000)
    auxiliary=torch.Generator(device=device).manual_seed(seed+training_seed*100000+50000000)
    monitor=RollingMonitor(thresholds);gate=AssistanceGate();expert=None
    queue=deque();segments=[];history_segment=[];action_segment=[];alarm=False
    begin=time.perf_counter();helper_steps=0
    with torch.no_grad():
        while True:
            history=torch.as_tensor(np.r_[previous,observation],device=device)[None]
            sampled=env.steps%4==0
            if sampled:
                noise=torch.cat([torch.randn(1,8,3,generator=primary,device=device),torch.randn(3,8,3,generator=auxiliary,device=device)])
                base_chunks=base.sample(history.repeat(4,1),noise,steps=8)
                alarm=monitor.update(float(density(history)[0]),action_spread(base_chunks.cpu().numpy()))["alarm"]
                queue=deque(learner.sample(history,noise[:1],steps=8)[0,:4].cpu().numpy())
            on_track=expert is not None and expert.phase>=(3 if env.task=="push" else 2)
            state=gate.update(alarm,env.steps,on_track,sampled)
            if state=="helper":
                if expert is None:expert=ScriptedExpert(env,seed+600000)
                action=expert.action();helper_steps+=1
                history_segment.append(history[0].cpu().numpy());action_segment.append(action.copy())
            else:
                if history_segment:
                    segments.append((np.asarray(history_segment),np.asarray(action_segment)))
                    history_segment,action_segment=[],[];expert=None
                action=queue[0]*(.35 if state=="slow" else 1.)
            if queue:queue.popleft()
            previous=observation
            observation,success,truncated,_=env.step(action)
            if success or truncated:break
    if history_segment:segments.append((np.asarray(history_segment),np.asarray(action_segment)))
    return segments,{"seed":seed,"success":success,"seconds":env.steps*env.spec.control_dt,
                     "steps":env.steps,"interventions":gate.interventions,"labeled_actions":helper_steps,
                     "wall_seconds":time.perf_counter()-begin}


def fine_tune_corrections(learner, average, optimizer, original, corrections, steps=500,device="cpu"):
    if not len(corrections[0]):return {"steps":0,"seconds":0.,"loss":None}
    original=[value.to(device) for value in original];corrections=[value.to(device) for value in corrections]
    begin=time.perf_counter();losses=[]
    for _ in range(steps):
        first=torch.randint(len(original[0]),(64,),device=device)
        second=torch.randint(len(corrections[0]),(64,),device=device)
        observation=torch.cat([original[0][first],corrections[0][second]])
        action=torch.cat([original[1][first],corrections[1][second]])
        optimizer.zero_grad(set_to_none=True);loss=learner.loss(observation,action);loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.parameters(),10.);optimizer.step()
        with torch.no_grad():
            for target,current in zip(average.parameters(),learner.parameters(),strict=True):target.lerp_(current,.01)
        losses.append(float(loss.detach()))
    if device.startswith("cuda"):torch.cuda.synchronize()
    return {"steps":steps,"seconds":time.perf_counter()-begin,"loss":float(np.mean(losses[-50:]))}


def help_seeking(checkpoint_path,calibration_path,output,episodes=200,device="cpu",first_seed=40000):
    base,density,thresholds,source,calibration=load_monitor(checkpoint_path,calibration_path)
    config=source["run_config"];seed_everything(config["seed"])
    base.to(device);density.to(device)
    learner=copy.deepcopy(base).train();average=copy.deepcopy(base).eval()
    for parameter in base.parameters():parameter.requires_grad_(False)
    optimizer=torch.optim.AdamW(learner.parameters(),lr=.0001,weight_decay=.0001)
    original=load_trajectories(config["task"],config["count"])
    data_hash=hashlib.sha256((Path("data/raw")/config["task"]/"manifest.json").read_bytes()).hexdigest()
    if source.get("data_manifest_sha256",data_hash)!=data_hash:raise ValueError("Original training data changed.")
    settings={"data_manifest_sha256":data_hash,"method":"monitor-corrections","first_seed":first_seed,"episodes_per_update":5,
              "steps_per_update":500,"original_fraction":.5,"learning_rate":.0001,"ema_rate":.01,
              "base_sha256":hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
              "calibration_sha256":hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),
              "code_sha256":hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
                 ["help_seeking.py","monitoring.py","experts.py","env.py","policies.py","solvers.py"])).hexdigest()}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows,updates,segments=[],[],[];checkpoint=output/"last.pt";begin=time.perf_counter()
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        if saved["help_settings"]!=settings:raise ValueError("Correction settings changed.")
        learner.load_state_dict(saved["training_weights"]);average.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        rows,updates,segments=saved["practice_episodes"],saved["practice_updates"],saved["segments"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.startswith("cuda"):torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    def save(number):
        saved={"policy_config":base.config.to_dict(),"run_config":config,"weights":average.state_dict(),
               "training_weights":learner.state_dict(),"optimizer":optimizer.state_dict(),
               "help_settings":settings,"practice_episodes":rows,"practice_updates":updates,"segments":segments,
               "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state() if device.startswith("cuda") else None,
               "source_hash":source_hash(),"data_manifest_sha256":data_hash}
        temporary=output/"partial.pt";torch.save(saved,temporary);temporary.replace(checkpoint)
        if number in {0,25,50,100,200}:torch.save(saved,output/f"episode-{number}.pt")
        report={"training":config,"settings":settings,"episodes":rows,"updates":updates,"device":device,
                "interventions":sum(row["interventions"] for row in rows),
                "labeled_actions":sum(row["labeled_actions"] for row in rows),"wall_seconds":time.perf_counter()-begin}
        (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if not rows:save(0)
    env=ManipulationEnv(config["task"])
    try:
        while len(rows)<episodes:
            for index in range(len(rows),min(len(rows)+5,episodes)):
                added,row=collect_corrections(env,average,base,density,thresholds,first_seed+index,config["seed"],device)
                segments.extend(added);rows.append(row)
            updates.append(fine_tune_corrections(learner,average,optimizer,original,correction_chunks(segments),device=device))
            save(len(rows));print(f"Corrections {config['task']} seed {config['seed']}: {len(rows)}/{episodes}",flush=True)
    finally:env.close()
    return json.loads((output/"metrics.json").read_text(encoding="utf-8"))
