"""Shared-workspace rollouts with explicit model and feasibility diagnostics."""

from collections import deque
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .datasets import source_hash
from .env import ManipulationEnv
from .metrics import jerk
from .safety import capsule_distance,filter_command
from .safety_geometry import CapsuleModel,HumanMotion
from .training import load_policy,seed_everything
from .reproducibility import verify_splits


def safety_rollout(env,policy,seed,training_seed,mode='barrier',record=False,prediction_seconds=.5):
    current=env.reset(seed);previous=current.copy()
    geometry=CapsuleModel(env);human=HumanMotion(seed)
    generator=torch.Generator().manual_seed(seed+training_seed*100000)
    queue=deque();positions=[env.tip];minimum=float('inf');infeasible=0;bound_violations=0
    corrections=[];trace=[];times=[];begin=time.perf_counter()
    with torch.inference_mode():
        while True:
            if not queue:
                obs=torch.from_numpy(np.r_[previous,current])[None]
                noise=torch.randn(1,policy.config.horizon,3,generator=generator)
                queue.extend(policy.sample(obs,noise,steps=8)[0,:4].numpy())
            robot,person=geometry.world()
            started=time.perf_counter()
            command,diagnostics=filter_command(queue.popleft(),robot,person,mode,prediction_seconds=prediction_seconds)
            times.append(time.perf_counter()-started)
            minimum=min(minimum,diagnostics['minimum_distance'])
            infeasible+=not diagnostics['feasible']
            predicted=[c.points+np.einsum('ijk,k->ij',c.velocity_maps,command)*env.spec.control_dt for c in robot]
            previous=current;current,success,truncated,_=env.step(command,human)
            after,person_after=geometry.world(False)
            error=max(float(np.linalg.norm(c.points-prediction,axis=1).max()) for c,prediction in zip(after,predicted,strict=True))
            bound_violations+=error>.01
            distance=min(capsule_distance(a,b) for a in after for b in person_after)
            minimum=min(minimum,distance)
            positions.append(env.tip);corrections.append(diagnostics['speed_scale'])
            if record:trace.append({'seconds':env.steps*env.spec.control_dt,'minimum_distance':distance,
                                    'speed_scale':diagnostics['speed_scale'],'prediction_error':error,
                                    'feasible':diagnostics['feasible'],'human':env.data.mocap_pos[env.human_id].tolist(),
                                    'action':command.tolist(),'qpos':env.data.qpos.tolist()})
            if success or truncated:break
    seconds=env.steps*env.spec.control_dt
    return {'seed':seed,'success':success,'seconds':seconds,'success_seconds':seconds if success else None,
            'minimum_distance':minimum,'violation':minimum<.04,'infeasible_steps':infeasible,
            'prediction_error_steps':bound_violations,'steps':env.steps,'human_path':human.kind,
            'speed_scale':float(np.mean(corrections)),'jerk':jerk(positions,env.spec.control_dt),
            'filter_seconds':times,'trace':trace,'wall_seconds':time.perf_counter()-begin}


def evaluate_safety(checkpoint_path,output,mode='barrier',split='evaluation',episodes=100,record=False,prediction_seconds=.5):
    seed_everything(7301);verify_splits(Path('configs'))
    policy,checkpoint=load_policy(checkpoint_path);cfg=checkpoint['run_config']
    if cfg['task']!='push' or checkpoint.get('vision'):raise ValueError('Shared workspace requires a state-input pushing policy.')
    seeds=json.loads(Path('configs/seeds.json').read_text(encoding='utf-8'))[split][:episodes]
    if len(seeds)!=episodes:raise ValueError('Requested more episodes than the seed pool contains.')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    settings={'mode':mode,'split':split,'episodes':episodes,'record':record,'minimum_distance':.04,
              'human_speed_bound':.25,'endpoint_error_bound':.01,'prediction_seconds':prediction_seconds,'solver_steps':8,'execute':4}
    code_hash=hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
        ["safety_evaluation.py","safety.py","safety_geometry.py","env.py","tasks.py","policies.py","solvers.py"])).hexdigest()
    result={'code_sha256':code_hash,'settings':settings,'training':cfg,'checkpoint_sha256':hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
            'source_hash':source_hash(),'episodes':[]}
    if output.exists():
        existing=json.loads(output.read_text(encoding='utf-8'))
        if any(existing[k]!=result[k] for k in ['settings','training','checkpoint_sha256','code_sha256']):
            raise ValueError('Safety evaluation settings changed.')
        result=existing
    env=ManipulationEnv('push')
    try:
        for seed in seeds[len(result['episodes']):]:
            result['episodes'].append(safety_rollout(env,policy,seed,cfg['seed'],mode,record,prediction_seconds))
            temporary=output.with_suffix('.partial');temporary.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');temporary.replace(output)
            print(f"Safety {mode}: {len(result['episodes'])}/{episodes}",flush=True)
    finally:env.close()
    return result
