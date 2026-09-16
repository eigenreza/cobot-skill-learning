import copy
import torch
from torch.distributions import Normal, TransformedDistribution, TanhTransform

from cobot.noise_practice import NoiseActor, NoiseSteeredPolicy, ReplayBuffer, soft_target
from cobot.policies import Policy, PolicyConfig
from cobot.training import seed_everything


def test_squashed_gaussian_density_matches_transformed_distribution():
    seed_everything(71)
    actor = NoiseActor(4, 3, width=16)
    observation = torch.randn(8, 4)
    noise = torch.randn(8, 3)
    action, density = actor.sample(observation, noise)
    mean, log_std = actor.parameters_at(observation)
    expected = TransformedDistribution(Normal(mean, log_std.exp()), TanhTransform()).log_prob(action).sum(-1)
    torch.testing.assert_close(density, expected, atol=2e-5, rtol=2e-5)
    assert action.abs().max() < 1


def test_terminal_targets_do_not_bootstrap():
    reward = torch.tensor([1., .2])
    terminal = torch.tensor([1., 0.])
    actual = soft_target(reward, terminal, torch.tensor([9., 2.]), torch.tensor([-.3, -.4]), .1, .99)
    torch.testing.assert_close(actual, torch.tensor([1., .2 + .99*(2+.04)]))


def test_noise_policy_preserves_base_weights_and_only_changes_sampler_input():
    seed_everything(73)
    base = Policy(PolicyConfig(width=32))
    actor = NoiseActor(56, 24, width=16)
    before = copy.deepcopy(base.state_dict())
    policy = NoiseSteeredPolicy(base, actor, 1.5)
    obs = torch.randn(3, 56)
    expected_noise = 1.5 * actor.mean_action(base.normalize(obs).clamp(-10, 10)).reshape(3, 8, 3)
    assert expected_noise.abs().max() <= 1.5
    torch.testing.assert_close(policy.sample(obs), base.sample(obs, expected_noise))
    for name, value in base.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert all(not p.requires_grad for p in base.parameters())


def test_replay_roundtrip_preserves_fifo_and_sampling_rng():
    replay = ReplayBuffer(4, 2, 1, seed=79)
    for i in range(7):
        replay.add([i, i+1], [i/10], i, [i+1, i+2], i%2)
    state = replay.state_dict()
    restored = ReplayBuffer(4, 2, 1, seed=0)
    restored.load_state_dict(state)
    for a, b in zip(replay.sample(20), restored.sample(20), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert set(state['arrays']['reward'].tolist()) == {3, 4, 5, 6}
    assert restored.size == 4 and restored.position == 3


def test_soft_actor_critic_learns_a_known_bandit_optimum():
    from cobot.noise_practice import NoiseSAC
    seed_everything(83)
    settings = {"width": 32, "layers": 2, "learning_rate": .002,
                "initial_alpha": .02, "target_entropy": -1., "gamma": .99, "tau": .005}
    learner = NoiseSAC(2, 1, settings)
    replay = ReplayBuffer(2000, 2, 1, seed=83)
    observation = torch.zeros(1, 2)
    before = float((learner.actor.mean_action(observation) - .45).square().mean().detach())
    for value in torch.linspace(-1, 1, 1000):
        replay.add([0., 0.], [float(value)], -float((value-.45)**2), [0., 0.], 1.)
    for _ in range(400):
        learner.optimize(replay.sample(128))
    after = float((learner.actor.mean_action(observation) - .45).square().mean().detach())
    assert after < before * .25


def test_restart_matches_uninterrupted_learning(tmp_path, monkeypatch):
    import json
    import numpy as np
    import cobot.noise_practice as module
    class SmallEnv:
        def __init__(self, task):
            self.task = task
            self.spec = type("Spec", (), {"control_dt": .05})()
        def reset(self, seed):
            self.steps = 0
            self.observation = np.random.default_rng(seed).normal(size=28).astype(np.float32)
            return self.observation.copy()
        def step(self, action):
            self.steps += 1
            self.observation[:3] += np.asarray(action) * .01
            return self.observation.copy(), self.steps == 4, False, {}
        def close(self):
            pass
    monkeypatch.setattr(module, "ManipulationEnv", SmallEnv)
    monkeypatch.setattr(module, "task_potential", lambda env: -.1)
    seed_everything(89)
    base = Policy(PolicyConfig(width=32))
    path = tmp_path / "base.pt"
    torch.save({"policy_config": base.config.to_dict(), "weights": base.state_dict(),
                "run_config": {"task": "push", "family": "flow", "seed": 401, "count": 50}}, path)
    config = json.loads(module.Path("configs/noise_practice.json").read_text())
    config.update(budgets=[0, 1, 2], width=16, layers=1, batch_size=1,
                  replay_capacity=16, warmup_episodes=0, updates_per_transition=1,
                  checkpoint_every=1)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    module.noise_practice(path, tmp_path / "full", config_path, 2)
    module.noise_practice(path, tmp_path / "resumed", config_path, 1)
    module.noise_practice(path, tmp_path / "resumed", config_path, 2)
    full = torch.load(tmp_path / "full/last.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed/last.pt", weights_only=False)
    for name in full["learner"]:
        torch.testing.assert_close(full["learner"][name], resumed["learner"][name], rtol=0, atol=0)
    torch.testing.assert_close(full["torch_rng"], resumed["torch_rng"], rtol=0, atol=0)
    assert full["updates"] == resumed["updates"] == 2
    for name in full["weights"]:
        torch.testing.assert_close(full["weights"][name], base.state_dict()[name], rtol=0, atol=0)
