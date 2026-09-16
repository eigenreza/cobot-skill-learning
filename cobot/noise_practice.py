"""Soft actor-critic over the input noise of a frozen Flow sampler."""

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .env import ManipulationEnv
from .practice import task_potential
from .reproducibility import verify_splits
from .studies import atomic_json
from .training import load_policy, seed_everything


def network(inputs, outputs, width=128, layers=3):
    modules = []
    for _ in range(layers):
        modules.extend([nn.Linear(inputs, width), nn.LayerNorm(width), nn.Tanh()])
        inputs = width
    modules.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*modules)


class NoiseActor(nn.Module):
    def __init__(self, observation_dim=56, action_dim=24, width=128, layers=3):
        super().__init__()
        self.model = network(observation_dim, 2 * action_dim, width, layers)

    def parameters_at(self, observation):
        mean, log_std = self.model(observation).chunk(2, -1)
        return mean, log_std.clamp(-5, 2)

    def mean_action(self, observation):
        return self.parameters_at(observation)[0].tanh()

    def sample(self, observation, noise=None):
        mean, log_std = self.parameters_at(observation)
        noise = torch.randn_like(mean) if noise is None else noise
        raw = mean + log_std.exp() * noise
        gaussian = -.5 * (noise.square() + 2 * log_std + math.log(2 * math.pi))
        jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (gaussian - jacobian).sum(-1)


class NoiseSteeredPolicy(nn.Module):
    def __init__(self, base, actor, bound=1.5):
        super().__init__()
        self.base, self.actor, self.bound = base, actor, bound
        self.config = base.config
        for parameter in base.parameters():
            parameter.requires_grad_(False)

    def sample(self, observation, noise=None, steps=8, solver="euler"):
        features = self.base.normalize(observation).clamp(-10, 10)
        latent = self.bound * self.actor.mean_action(features)
        latent = latent.reshape(-1, self.config.horizon, 3)
        return self.base.sample(observation, latent, steps=steps, solver=solver)

    def forward(self, observation):
        return self.sample(observation)


class ReplayBuffer:
    fields = ("observation", "action", "reward", "following", "terminal")

    def __init__(self, capacity, observation_dim, action_dim, seed=0):
        self.capacity, self.size, self.position = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.arrays = {name: np.zeros((capacity, *shape), dtype=np.float32)
                       for name, shape in zip(self.fields,
                           [(observation_dim,), (action_dim,), (), (observation_dim,), ()],
                           strict=True)}

    def add(self, *values):
        for name, value in zip(self.fields, values, strict=True):
            self.arrays[name][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count):
        if not self.size:
            raise ValueError("Replay buffer is empty.")
        indices = self.rng.integers(self.size, size=count)
        return tuple(torch.from_numpy(self.arrays[name][indices]) for name in self.fields)

    def state_dict(self):
        return {"capacity": self.capacity, "size": self.size, "position": self.position,
                "rng": copy.deepcopy(self.rng.bit_generator.state),
                "arrays": {k: v[:self.size].copy() for k, v in self.arrays.items()}}

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity or not 0 <= state["size"] <= self.capacity:
            raise ValueError("Replay buffer shape changed.")
        self.size, self.position = state["size"], state["position"]
        for name, values in state["arrays"].items():
            self.arrays[name][:self.size] = values
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])


def soft_target(reward, terminal, next_value, next_log_probability, alpha, gamma):
    return reward + gamma * (1 - terminal) * (next_value - alpha * next_log_probability)


class NoiseSAC(nn.Module):
    def __init__(self, observation_dim, action_dim, settings):
        super().__init__()
        self.settings = settings
        width, layers = settings["width"], settings["layers"]
        self.actor = NoiseActor(observation_dim, action_dim, width, layers)
        self.critics = nn.ModuleList([network(observation_dim + action_dim, 1, width, layers)
                                      for _ in range(2)])
        self.targets = copy.deepcopy(self.critics)
        for parameter in self.targets.parameters():
            parameter.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(settings["initial_alpha"])))
        rate = settings["learning_rate"]
        self.optimizers = {"actor": torch.optim.Adam(self.actor.parameters(), lr=rate),
                           "critics": torch.optim.Adam(self.critics.parameters(), lr=rate),
                           "alpha": torch.optim.Adam([self.log_alpha], lr=rate)}
        self.updates = 0

    def optimize(self, batch):
        observation, action, reward, following, terminal = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            next_action, log_prob = self.actor.sample(following)
            inputs = torch.cat([following, next_action], -1)
            value = torch.minimum(*[critic(inputs).squeeze(-1) for critic in self.targets])
            target = soft_target(reward, terminal, value, log_prob, alpha, self.settings["gamma"])
        inputs = torch.cat([observation, action], -1)
        critic_loss = sum(F.mse_loss(critic(inputs).squeeze(-1), target) for critic in self.critics)
        if not torch.isfinite(critic_loss):
            raise ValueError("Noise critic loss is not finite.")
        self.optimizers["critics"].zero_grad(set_to_none=True)
        critic_loss.backward()
        self.optimizers["critics"].step()
        for parameter in self.critics.parameters():
            parameter.requires_grad_(False)
        sampled, log_prob = self.actor.sample(observation)
        inputs = torch.cat([observation, sampled], -1)
        value = torch.minimum(*[critic(inputs).squeeze(-1) for critic in self.critics])
        actor_loss = (alpha * log_prob - value).mean()
        if not torch.isfinite(actor_loss):
            raise ValueError("Noise actor loss is not finite.")
        self.optimizers["actor"].zero_grad(set_to_none=True)
        actor_loss.backward()
        self.optimizers["actor"].step()
        for parameter in self.critics.parameters():
            parameter.requires_grad_(True)
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.settings["target_entropy"])).mean()
        if not torch.isfinite(alpha_loss):
            raise ValueError("Noise entropy loss is not finite.")
        self.optimizers["alpha"].zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.optimizers["alpha"].step()
        with torch.no_grad():
            self.log_alpha.clamp_(-20, 5)
            for target_parameter, parameter in zip(self.targets.parameters(), self.critics.parameters(), strict=True):
                target_parameter.lerp_(parameter, self.settings["tau"])
        self.updates += 1
        return {"critic_loss": float(critic_loss.detach()), "actor_loss": float(actor_loss.detach()),
                "alpha": float(self.log_alpha.detach().exp())}


def collect_noise_episode(env, base, learner, replay, seed, training_seed, warmup=False):
    settings = learner.settings
    current = env.reset(seed)
    previous = current.copy()
    generator = torch.Generator().manual_seed(seed + training_seed * 100000)
    began = time.perf_counter()
    rewards, losses, decisions, optimization_seconds = 0., [], 0, 0.
    while True:
        history = torch.from_numpy(np.r_[previous, current])[None]
        with torch.no_grad():
            features = base.normalize(history).clamp(-10, 10)
            random_noise = torch.randn(1, base.config.horizon * 3, generator=generator)
            if warmup:
                action = random_noise.clamp(-settings["noise_bound"], settings["noise_bound"]) / settings["noise_bound"]
            else:
                action, _ = learner.actor.sample(features, random_noise)
            noise = settings["noise_bound"] * action.reshape(1, base.config.horizon, 3)
            chunk = base.sample(history, noise, steps=settings["solver_steps"])[0].numpy()
        before = task_potential(env)
        for command in chunk[:settings["execute"]]:
            previous = current
            current, success, truncated, _ = env.step(command)
            if success or truncated:
                break
        terminal = success or truncated
        after = 0. if terminal else task_potential(env)
        reward = float(success) + settings["gamma"] * after - before
        following = torch.from_numpy(np.r_[previous, current])[None]
        with torch.no_grad():
            next_features = base.normalize(following).clamp(-10, 10)
        replay.add(features[0].numpy(), action[0].numpy(), reward, next_features[0].numpy(), terminal)
        decisions += 1
        rewards += reward
        if not warmup and replay.size >= settings["batch_size"]:
            started = time.perf_counter()
            for _ in range(settings["updates_per_transition"]):
                losses.append(learner.optimize(replay.sample(settings["batch_size"])))
            optimization_seconds += time.perf_counter() - started
        if terminal:
            break
    return {"seed": seed, "success": bool(success), "steps": env.steps,
            "seconds": env.steps * env.spec.control_dt, "decisions": decisions,
            "reward_sum": rewards, "updates": len(losses), "warmup": warmup,
            "losses": {key: float(np.mean([row[key] for row in losses]))
                       for key in losses[0]} if losses else {},
            "optimization_seconds": optimization_seconds, "wall_seconds": time.perf_counter() - began}


def noise_practice(checkpoint_path, output, config_path="configs/noise_practice.json", episodes=2000):
    verify_splits(Path("configs"))
    settings = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if episodes < 0 or episodes > max(settings["budgets"]):
        raise ValueError("Practice exceeds the declared episode budget.")
    practice_seeds = set(range(settings["first_practice_seed"], settings["first_practice_seed"] + max(settings["budgets"])))
    splits = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))
    if any(practice_seeds.intersection(splits[name]) for name in ["data", "validation", "calibration", "evaluation"]):
        raise ValueError("Practice seeds overlap a reserved split.")
    base, source = load_policy(checkpoint_path)
    if source["run_config"]["task"] != "push" or base.config.family != "flow":
        raise ValueError("Noise practice requires the fixed pushing Flow policy.")
    seed = source["run_config"]["seed"]
    seed_everything(seed)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    original = {name: value.clone() for name, value in base.state_dict().items()}
    learner = NoiseSAC(base.config.observation_dim, base.config.horizon * 3, settings)
    replay = ReplayBuffer(settings["replay_capacity"], base.config.observation_dim, base.config.horizon * 3, seed)
    names = ["noise_practice.py", "practice.py", "env.py", "tasks.py", "policies.py", "solvers.py"]
    signature = {"settings": settings, "base_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                 "code_sha256": hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in names)).hexdigest()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    saved_path = output / "last.pt"
    rows = []
    if saved_path.exists():
        saved = torch.load(saved_path, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise ValueError("Noise-practice inputs changed since the checkpoint.")
        learner.load_state_dict(saved["learner"])
        for name, optimizer in learner.optimizers.items():
            optimizer.load_state_dict(saved["optimizers"][name])
        replay.load_state_dict(saved["replay"])
        rows = saved["practice_episodes"]
        learner.updates = saved["updates"]
        torch.set_rng_state(saved["torch_rng"])
    def save(number):
        for name, value in base.state_dict().items():
            if not torch.equal(value, original[name]):
                raise ValueError("Frozen Flow weights changed during practice.")
        common = {"signature": signature, "policy_config": source["policy_config"],
                  "run_config": source["run_config"], "weights": base.state_dict(),
                  "noise_actor": learner.actor.state_dict(), "practice_episodes": rows,
                  "updates": learner.updates, "data_manifest_sha256": source.get("data_manifest_sha256")}
        full = {**common, "learner": learner.state_dict(), "replay": replay.state_dict(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in learner.optimizers.items()},
                "torch_rng": torch.get_rng_state()}
        temporary = output / "partial.pt"
        torch.save(full, temporary)
        temporary.replace(saved_path)
        if number in settings["budgets"]:
            target = output / f"episode-{number}.pt"
            if not target.exists():
                torch.save(common, temporary)
                temporary.replace(target)
        atomic_json(output / "metrics.json", {"signature": signature, "training": source["run_config"],
                    "episodes": rows, "updates": learner.updates, "base_unchanged": True,
                    "wall_seconds": sum(row["wall_seconds"] for row in rows)})
    if not rows:
        save(0)
    env = ManipulationEnv("push")
    try:
        while len(rows) < episodes:
            number = len(rows)
            row = collect_noise_episode(env, base, learner, replay,
                settings["first_practice_seed"] + number, seed, number < settings["warmup_episodes"])
            rows.append(row)
            if len(rows) % settings["checkpoint_every"] == 0 or len(rows) in settings["budgets"] or len(rows) == episodes:
                save(len(rows))
            print(f"Noise practice seed {seed}: {len(rows)}/{episodes}", flush=True)
    finally:
        env.close()
    return json.loads((output / "metrics.json").read_text(encoding="utf-8"))


def load_noise_practiced(path):
    base, source = load_policy(path)
    settings = source["signature"]["settings"]
    if not source["practice_episodes"]:
        return base, source
    actor = NoiseActor(base.config.observation_dim, base.config.horizon * 3,
                       settings["width"], settings["layers"])
    actor.load_state_dict(source["noise_actor"])
    return NoiseSteeredPolicy(base, actor, settings["noise_bound"]).eval(), source


def evaluate_noise_practice(checkpoint_path, output, split="validation", episodes=30, record=False):
    from .evaluation import rollout_policy
    verify_splits(Path("configs"))
    if split not in {"validation", "evaluation"}:
        raise ValueError("Noise policy evaluation requires a reserved split.")
    seed_everything(7301)
    policy, source = load_noise_practiced(checkpoint_path)
    seeds = json.loads(Path("configs/seeds.json").read_text(encoding="utf-8"))[split][:episodes]
    if len(seeds) != episodes or episodes < 1:
        raise ValueError("Requested episode count exceeds the reserved split.")
    names = ["noise_practice.py", "evaluation.py", "env.py", "tasks.py", "policies.py", "solvers.py"]
    document = {"training": source["run_config"],
                "settings": {"split": split, "episodes": episodes, "record": record,
                             "practice_budget": len(source["practice_episodes"]),
                             "steps": 8, "execute": 4, "solver": "euler"},
                "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                "code_sha256": hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in names)).hexdigest(),
                "episodes": []}
    output = Path(output)
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in document.items() if key != "episodes"):
            raise ValueError("Noise policy evaluation inputs changed.")
        if [row["seed"] for row in previous["episodes"]] != seeds[:len(previous["episodes"])]:
            raise ValueError("Recorded episodes differ from the reserved split.")
        document = previous
    env = ManipulationEnv("push")
    try:
        for seed in seeds[len(document["episodes"]):]:
            row = rollout_policy(env, policy, seed, source["run_config"]["seed"], record=record)
            document["episodes"].append(row)
            atomic_json(output, document)
            print(f"Noise evaluation: {len(document['episodes'])}/{episodes}", flush=True)
    finally:
        env.close()
    return document
