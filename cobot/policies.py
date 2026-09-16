"""Compact observation-conditioned action models."""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .solvers import sample_path


@dataclass
class PolicyConfig:
    family: str = "flow"
    observation_dim: int = 56
    horizon: int = 8
    width: int = 192
    latent_dim: int = 16
    kl_weight: float = 0.01

    def to_dict(self):
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, tokens, memory):
        b, n, width = tokens.shape
        m = memory.shape[1]
        q = self.q(tokens).reshape(b, n, self.heads, width // self.heads).transpose(1, 2)
        k = self.k(memory).reshape(b, m, self.heads, width // self.heads).transpose(1, 2)
        v = self.v(memory).reshape(b, m, self.heads, width // self.heads).transpose(1, 2)
        weights = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(width // self.heads), -1)
        values = (weights @ v).transpose(1, 2).reshape(b, n, width)
        return self.out(values)


class AttentionBlock(nn.Module):
    def __init__(self, width=64, cross=False):
        super().__init__()
        self.self_attention = Attention(width)
        self.cross_attention = Attention(width) if cross else None
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(width) for _ in range(3))
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, tokens, memory=None):
        normalized = self.norm1(tokens)
        tokens = tokens + self.self_attention(normalized, normalized)
        if self.cross_attention is not None:
            tokens = tokens + self.cross_attention(self.norm2(tokens), memory)
        return tokens + self.ff(self.norm3(tokens))


class ActionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        w = 64
        self.horizon = config.horizon
        self.latent_dim = config.latent_dim
        self.obs = nn.Linear(config.observation_dim, w)
        self.action = nn.Linear(3, w)
        self.cls = nn.Parameter(torch.randn(1, 1, w) * 0.02)
        self.position = nn.Parameter(torch.randn(1, config.horizon + 2, w) * 0.02)
        self.encoder = nn.ModuleList([AttentionBlock(w) for _ in range(2)])
        self.posterior = nn.Linear(w, 2 * config.latent_dim)
        self.latent = nn.Linear(config.latent_dim, w)
        self.memory_encoder = AttentionBlock(w)
        self.queries = nn.Parameter(torch.randn(1, config.horizon, w) * 0.02)
        self.decoder = nn.ModuleList([AttentionBlock(w, cross=True) for _ in range(2)])
        self.head = nn.Linear(w, 3)

    def forward(self, observation, actions=None):
        b = observation.shape[0]
        observed = self.obs(observation).unsqueeze(1)
        kl = observation.new_zeros(())
        if actions is not None:
            tokens = torch.cat([self.cls.expand(b, -1, -1), observed, self.action(actions)], 1)
            tokens = tokens + self.position
            for block in self.encoder:
                tokens = block(tokens)
            mean, logvar = self.posterior(tokens[:, 0]).chunk(2, -1)
            logvar = logvar.clamp(-10, 6)
            latent = mean + torch.exp(logvar / 2) * torch.randn_like(mean)
            kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
        else:
            latent = observation.new_zeros((b, self.latent_dim))
        memory = self.memory_encoder(torch.cat([observed, self.latent(latent).unsqueeze(1)], 1))
        tokens = self.queries.expand(b, -1, -1)
        for block in self.decoder:
            tokens = block(tokens, memory)
        return self.head(tokens), kl


class Policy(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or PolicyConfig()
        c = self.config
        if c.family not in {"bc", "act", "flow", "diffusion", "student"}:
            raise ValueError("Unknown policy family.")
        self.register_buffer("observation_mean", torch.zeros(c.observation_dim))
        self.register_buffer("observation_scale", torch.ones(c.observation_dim))
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), 16)))
        if c.family == "act":
            self.model = ActionTransformer(c)
        else:
            self.encoder = nn.Sequential(nn.Linear(c.observation_dim, c.width), nn.SiLU(),
                                         nn.Linear(c.width, c.width), nn.SiLU())
            extra = 0 if c.family == "bc" else c.horizon * 3 + 32
            output = 3 if c.family == "bc" else c.horizon * 3
            self.model = nn.Sequential(nn.Linear(c.width + extra, c.width), nn.SiLU(),
                                       nn.Linear(c.width, c.width), nn.SiLU(), nn.Linear(c.width, output))

    def normalize(self, observation):
        return (observation - self.observation_mean) / self.observation_scale

    def features(self, observation):
        normalized = self.normalize(observation)
        if self.config.family == "act":
            return self.model.obs(normalized)
        return self.encoder(normalized)

    def forward(self, observation, noisy=None, t=None):
        c = self.config
        if c.family == "act":
            return self.model(self.normalize(observation))[0]
        features = self.features(observation)
        if c.family == "bc":
            return self.model(features).unsqueeze(1)
        angles = t.reshape(-1, 1) * self.frequencies.reshape(1, -1)
        embedded = torch.cat([angles.sin(), angles.cos()], -1)
        return self.model(torch.cat([features, noisy.flatten(1), embedded], -1)).reshape(-1, c.horizon, 3)

    def loss(self, observation, actions):
        c = self.config
        if c.family == "bc":
            return F.mse_loss(self(observation), actions[:, :1])
        if c.family == "act":
            prediction, kl = self.model(self.normalize(observation), actions)
            return F.l1_loss(prediction, actions) + c.kl_weight * kl
        if c.family == "student":
            raise ValueError("Student training requires teacher targets.")
        noise = torch.randn_like(actions)
        t = torch.rand(actions.shape[0], device=actions.device)
        time = t[:, None, None]
        if c.family == "flow":
            noisy = (1 - time) * noise + time * actions
            target = actions - noise
        else:
            alpha, sigma = torch.cos(time * math.pi / 2), torch.sin(time * math.pi / 2)
            noisy = alpha * actions + sigma * noise
            target = alpha * noise - sigma * actions
        return F.mse_loss(self(observation, noisy, t), target)

    def sample(self, observation, noise=None, steps=8, solver="euler", fixed=None, mask=None):
        c = self.config
        if c.family in {"bc", "act"}:
            return self(observation).clamp(-1, 1)
        if noise is None:
            noise = torch.randn(observation.shape[0], c.horizon, 3, device=observation.device)
        if c.family == "student":
            return self(observation, noise, observation.new_zeros(observation.shape[0])).clamp(-1, 1)
        def field(x, t):
            return self(observation, x, observation.new_full((observation.shape[0],), t))
        return sample_path(field, noise, c.family, steps, solver, fixed, mask).clamp(-1, 1)
