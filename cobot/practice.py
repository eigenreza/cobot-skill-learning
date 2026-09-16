"""Residual policy optimization with finite-episode advantage estimates."""

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .datasets import source_hash
from .perturbations import PerturbedEnv
from .training import load_policy, seed_everything


class ResidualActorCritic(nn.Module):
    def __init__(self, observation_dim=56, horizon=8):
        super().__init__()
        width = observation_dim + horizon * 3
        self.actor = nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3))
        self.critic = nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        self.log_std = nn.Parameter(torch.full((3,), -1.5))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, features):
        return torch.distributions.Normal(self.actor(features), self.log_std.clamp(-4,0).exp())

    def value(self, features):
        return self.critic(features).squeeze(-1)


def residual_features(base, history, chunk):
    normalized = ((history-base.observation_mean)/base.observation_scale).clamp(-10,10)
    return torch.cat([normalized,chunk.flatten(1)],-1)


class PracticedPolicy(nn.Module):
    def __init__(self, base, residual, strength=.25):
        super().__init__()
        self.base, self.residual, self.strength = base, residual, strength
        self.config = base.config

    def sample(self, observation, noise=None, steps=8, solver="euler"):
        chunk = self.base.sample(observation,noise,steps=steps,solver=solver)
        correction = self.residual.actor(residual_features(self.base,observation,chunk)).tanh()
        return (chunk+self.strength*correction[:,None]).clamp(-1,1)

    def forward(self, observation, noise):
        return self.sample(observation,noise)


def advantages(rewards, values, gamma=.99, lam=.95):
    rewards,values=np.asarray(rewards),np.asarray(values)
    if len(values)!=len(rewards):raise ValueError("Every reward requires one value estimate.")
    result=np.zeros(len(rewards),dtype=np.float32)
    following,accumulated=0.,0.
    for index in range(len(rewards)-1,-1,-1):
        error=rewards[index]+gamma*following-values[index]
        accumulated=error+gamma*lam*accumulated
        result[index]=accumulated
        following=values[index]
    return result,result+values


def clipped_loss(log_probability, old_log_probability, advantage, clip=.2):
    ratio=(log_probability-old_log_probability).exp()
    return -torch.minimum(ratio*advantage,ratio.clamp(1-clip,1+clip)*advantage).mean()


def optimize_residual(model, optimizer, batches, device="cpu", epochs=10, residual_penalty=0.):
    fields={name:torch.as_tensor(np.concatenate([batch[name] for batch in batches]),dtype=torch.float32,device=device)
            for name in ["features","raw_actions","log_probability","advantage","returns"]}
    advantage=fields["advantage"]
    fields["advantage"]=(advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-6)
    begin=time.perf_counter();changes=[];stopped=False
    for _ in range(epochs):
        for indices in torch.randperm(len(advantage),device=device).split(256):
            distribution=model.distribution(fields["features"][indices])
            log_probability=distribution.log_prob(fields["raw_actions"][indices]).sum(-1)
            delta=log_probability-fields["log_probability"][indices]
            divergence=((delta.exp()-1)-delta).mean()
            if float(divergence.detach())>.02:
                stopped=True;break
            actor_loss=clipped_loss(log_probability,fields["log_probability"][indices],fields["advantage"][indices])
            value_loss=(model.value(fields["features"][indices])-fields["returns"][indices]).square().mean()
            size_loss=model.actor(fields["features"][indices]).tanh().square().mean()
            loss=actor_loss+.5*value_loss+residual_penalty*size_loss
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            changes.append(float(loss.detach()))
        if stopped:break
    if device.startswith("cuda"):torch.cuda.synchronize()
    return {"seconds":time.perf_counter()-begin,"updates":len(changes),"loss":float(np.mean(changes)) if changes else None,
            "stopped_on_divergence":stopped}


def task_potential(env):
    if env.task=="insert":
        return -5*float(np.linalg.norm(env.tip-np.r_[env.goal[:2],.012]))
    object_position=env.object_position
    direction=np.array([np.cos(env.object_yaw),np.sin(env.object_yaw)])
    behind=np.r_[object_position[:2]-.085*direction,.008]
    return -(5*float(np.linalg.norm(object_position[:2]-env.goal[:2]))
             +.5*abs(env.object_yaw)+.2*float(np.linalg.norm(env.tip-behind)))


def collect_practice(env, base, residual, seed, training_seed, device="cpu", strength=.25):
    observation=env.reset(seed);previous=observation.copy()
    generator=torch.Generator(device=device).manual_seed(seed+training_seed*100000)
    fields={name:[] for name in ["features","raw_actions","log_probability","rewards","values"]}
    total_reward=0.;start=time.perf_counter()
    with torch.no_grad():
        while True:
            history=torch.as_tensor(np.r_[previous,observation],device=device)[None]
            noise=torch.randn(1,base.config.horizon,3,generator=generator,device=device)
            chunk=base.sample(history,noise,steps=8)
            features=residual_features(base,history,chunk)
            distribution=residual.distribution(features)
            raw=distribution.sample()
            commands=(chunk+strength*raw.tanh()[:,None]).clamp(-1,1)[0,:4].cpu().numpy()
            before=task_potential(env)
            for action in commands:
                previous=observation
                observation,success,truncated,_=env.step(action)
                if success or truncated:break
            terminal=success or truncated
            after=0. if terminal else task_potential(env)
            reward=float(success)+.99*after-before
            total_reward+=reward
            fields["features"].append(features[0].cpu().numpy())
            fields["raw_actions"].append(raw[0].cpu().numpy())
            fields["log_probability"].append(float(distribution.log_prob(raw).sum()))
            fields["values"].append(float(residual.value(features)[0]))
            fields["rewards"].append(reward)
            if terminal:break
    fields["advantage"],fields["returns"]=advantages(fields["rewards"],fields["values"])
    batch={name:np.asarray(value,dtype=np.float32) for name,value in fields.items()}
    row={"seed":seed,"success":success,"steps":env.steps,"seconds":env.steps*env.spec.control_dt,
         "decisions":len(fields["rewards"]),"reward_sum":total_reward,"wall_seconds":time.perf_counter()-start}
    return batch,row


def practice(checkpoint_path, output, episodes=200, device="cpu", perturbation=None, first_seed=40000,
             strength=.25, learning_rate=.0003, residual_penalty=0.):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    base,source=load_policy(checkpoint_path,device)
    config=source["run_config"];seed_everything(config["seed"])
    for parameter in base.parameters():parameter.requires_grad_(False)
    residual=ResidualActorCritic(base.config.observation_dim,base.config.horizon).to(device)
    optimizer=torch.optim.Adam(residual.parameters(),lr=learning_rate)
    settings={"method":"residual-ppo","strength":strength,"gamma":.99,"lambda":.95,"clip":.2,
              "epochs":10,"batch_size":256,"episodes_per_update":5,"learning_rate":learning_rate,"residual_penalty":residual_penalty,
              "solver_steps":8,"execute":4,"first_seed":first_seed,"perturbation":perturbation or {},
              "base_sha256":hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
              "code_sha256":hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
                  ["practice.py","perturbations.py","env.py","policies.py","solvers.py"])).hexdigest()}
    rows,updates=[],[];start=time.perf_counter()
    checkpoint=output/"last.pt"
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        if saved["practice_settings"]!=settings:raise ValueError("Practice settings changed.")
        residual.load_state_dict(saved["residual_weights"]);optimizer.load_state_dict(saved["optimizer"])
        rows,updates=saved["practice_episodes"],saved["practice_updates"]
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.startswith("cuda"):torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    def save(number):
        result={"policy_config":base.config.to_dict(),"run_config":config,
                "weights":base.state_dict(),"residual_weights":residual.state_dict(),"optimizer":optimizer.state_dict(),
                "practice_settings":settings,"practice_episodes":rows,"practice_updates":updates,
                "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                "source_hash":source_hash(),"data_manifest_sha256":source.get("data_manifest_sha256")}
        temporary=output/"partial.pt";torch.save(result,temporary);temporary.replace(checkpoint)
        if number in {0,25,50,100,200}:torch.save(result,output/f"episode-{number}.pt")
        metrics={"training":config,"settings":settings,"episodes":rows,"updates":updates,"device":device,
                 "wall_seconds":time.perf_counter()-start}
        (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    if not rows:save(0)
    env=PerturbedEnv(config["task"],perturbation)
    try:
        while len(rows)<episodes:
            batches=[]
            for index in range(len(rows),min(len(rows)+5,episodes)):
                batch,row=collect_practice(env,base,residual,first_seed+index,config["seed"],device,strength)
                batches.append(batch);rows.append(row)
            updates.append(optimize_residual(residual,optimizer,batches,device,residual_penalty=residual_penalty))
            save(len(rows))
            print(f"Practice {config['task']} seed {config['seed']}: {len(rows)}/{episodes}",flush=True)
    finally:env.close()
    return json.loads((output/"metrics.json").read_text(encoding="utf-8"))


def load_practiced(path, device="cpu"):
    base,source=load_policy(path,device)
    residual=ResidualActorCritic(base.config.observation_dim,base.config.horizon).to(device)
    residual.load_state_dict(source["residual_weights"])
    return PracticedPolicy(base,residual,source["practice_settings"]["strength"]).eval(),source
