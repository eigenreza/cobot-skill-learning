"""Teacher endpoint regression with adjacent-trajectory consistency."""

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .datasets import source_hash
from .policies import Policy,PolicyConfig
from .training import load_policy,load_trajectories,seed_everything


def endpoint(policy,observation,state,time):
    weight=time[:,None,None]
    return weight*state+(1-weight)*policy(observation,state,time)


@torch.no_grad()
def teacher_trajectory(teacher,observations,noise,steps=8):
    states=[noise]
    for index in range(steps):
        times=observations.new_full((len(observations),),index/steps)
        states.append(states[-1]+teacher(observations,states[-1],times)/steps)
    states[-1]=states[-1].clamp(-1,1)
    return torch.stack(states,1)


def distillation_loss(student,average,observations,path):
    batch=len(observations);steps=path.shape[1]-1
    indices=torch.randint(steps,(batch,),device=observations.device)
    rows=torch.arange(batch,device=observations.device)
    times=indices/steps
    prediction=endpoint(student,observations,path[rows,indices],times)
    with torch.no_grad():
        target=endpoint(average,observations,path[rows,indices+1],times+1/steps)
    anchor=student(observations,path[:,0],observations.new_zeros(batch))
    return F.mse_loss(anchor,path[:,-1])+.1*F.mse_loss(prediction,target)


def distill(checkpoint_path,output,steps=10000,device='cpu',pairs=16384,batch_size=128,bc_weight=0.):
    if steps < 1:raise ValueError('Training steps must be positive.')
    teacher,initial=load_policy(checkpoint_path,device)
    if teacher.config.family!='flow' or initial.get('vision'):raise ValueError('Student requires a state-input Flow teacher.')
    cfg=initial['run_config'];seed_everything(cfg['seed'])
    observations,actions=load_trajectories(cfg['task'],cfg['count'],horizon=teacher.config.horizon)
    observations,actions=observations.to(device),actions.to(device)
    student=Policy(PolicyConfig(**(initial['policy_config']|{'family':'student'}))).to(device)
    student.load_state_dict(initial['weights']);average=copy.deepcopy(student)
    optimizer=torch.optim.AdamW(student.parameters(),lr=.0005,weight_decay=.0001)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    settings={'teacher_sha256':hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
              'pairs':pairs,'batch_size':batch_size,'teacher_steps':8,'teacher_solver':'euler',
              'anchor_weight':1.,'consistency_weight':.1,'bc_weight':bc_weight,
              'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    cache=output/'pairs.pt';build_began=time.perf_counter()
    if cache.exists():
        stored=torch.load(cache,map_location=device,weights_only=False)
        if stored['settings']!=settings:raise ValueError('Teacher cache settings changed.')
    else:
        indices=torch.randint(len(observations),(pairs,),device=device);paths=[]
        for start in range(0,pairs,256):
            batch=observations[indices[start:start+256]]
            noise=torch.randn(len(batch),teacher.config.horizon,3,device=device)
            paths.append(teacher_trajectory(teacher,batch,noise))
        stored={'indices':indices,'paths':torch.cat(paths),'settings':settings}
        torch.save(stored,output/'pairs.partial');(output/'pairs.partial').replace(cache)
    cache_seconds=time.perf_counter()-build_began
    inputs=observations[stored['indices']];paths=stored['paths']
    targets=actions[stored['indices']]
    first=0;losses=[];timings=[]
    if (output/'last.pt').exists():
        saved=torch.load(output/'last.pt',map_location=device,weights_only=False)
        if saved['distillation']!=settings:raise ValueError('Student settings changed.')
        student.load_state_dict(saved['training_weights']);average.load_state_dict(saved['weights'])
        optimizer.load_state_dict(saved['optimizer']);first=saved['step'];losses=saved['losses'];timings=saved['timings']
        torch.set_rng_state(saved['torch_rng'].cpu())
        if device.startswith('cuda'):torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    origin=source_hash()
    for step in range(first,steps):
        if device.startswith('cuda'):torch.cuda.synchronize()
        began=time.perf_counter();index=torch.randint(pairs,(batch_size,),device=device)
        optimizer.zero_grad(set_to_none=True)
        loss=distillation_loss(student,average,inputs[index],paths[index])
        if bc_weight:
            prediction=student(inputs[index],paths[index,0],inputs.new_zeros(batch_size))
            loss=loss+bc_weight*F.mse_loss(prediction,targets[index])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),10.);optimizer.step()
        with torch.no_grad():
            for a,b in zip(average.parameters(),student.parameters(),strict=True):a.lerp_(b,.01)
        if device.startswith('cuda'):torch.cuda.synchronize()
        losses.append(float(loss.detach()));timings.append(time.perf_counter()-began)
        if (step+1)%500==0 or step+1==steps:
            saved={'run_config':cfg|{'family':'student'},'policy_config':student.config.to_dict(),
                   'weights':average.state_dict(),'training_weights':student.state_dict(),'optimizer':optimizer.state_dict(),
                   'step':step+1,'distillation':settings,'losses':losses,'timings':timings,
                   'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state() if device.startswith('cuda') else None,
                   'source_hash':origin,'teacher_training':cfg,'data_manifest_sha256':initial.get('data_manifest_sha256')}
            torch.save(saved,output/'partial.pt');(output/'partial.pt').replace(output/'last.pt')
            report={'config':saved['run_config'],'distillation':settings,'steps':step+1,'device':device,
                    'cache_seconds':cache_seconds,'training_seconds':sum(timings),
                    'step_seconds_p50':float(np.median(timings[20:] or timings)),
                    'loss':float(np.mean(losses[-100:]))}
            (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            print(f"Student {cfg['task']} {cfg['seed']}: {step+1}/{steps}",flush=True)
    report={'config':saved['run_config'],'distillation':settings,'steps':saved['step'],'device':device,
            'cache_seconds':cache_seconds,'training_seconds':sum(timings),
            'step_seconds_p50':float(np.median(timings[20:] or timings)),
            'loss':float(np.mean(losses[-100:]))}
    (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report
