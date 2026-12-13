import numpy as np
import pytest
import torch

from cobot.integer_graph import FloatGraph
from cobot.integer_runtime import IntegerPolicy, multiplier, pack_weights, rescale, round_divide, unpack_weights
from cobot.policies import Policy, PolicyConfig


@pytest.mark.parametrize("family", ["flow", "act"])
def test_explicit_graph_matches_original_sampler(family):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    policy = Policy(PolicyConfig(family=family, width=32)).eval()
    observation, noise = torch.randn(5, 56), torch.randn(5, 8, 3)
    with torch.no_grad():
        expected = policy.sample(observation, noise, steps=2)
        actual = FloatGraph(policy).sample(observation, noise)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_bit_packing_roundtrips_every_code_including_negative_endpoint(bits):
    values = np.arange(-2 ** (bits - 1), 2 ** (bits - 1), dtype=np.int64).reshape(-1, 4)
    packed = pack_weights(values, bits)
    assert packed.nbytes == (values.size * bits + 7) // 8
    np.testing.assert_array_equal(unpack_weights(packed, values.shape, bits), values)


def test_integer_rounding_and_overflow_detection():
    np.testing.assert_array_equal(round_divide(np.array([-5, -3, -1, 1, 3, 5]), 2), [-3, -2, -1, 1, 2, 3])
    values = np.arange(-10000, 10001, dtype=np.int64)
    for ratio in [.00001, .125, .75, 2.5]:
        actual = rescale(values, multiplier(ratio))
        expected = np.sign(values) * np.floor(np.abs(values * ratio) + .5)
        assert np.max(np.abs(actual - expected)) <= 1
    with pytest.raises(OverflowError):
        rescale(np.array([2 ** 60], dtype=np.int64), np.int64(8))


@pytest.mark.parametrize("family", ["flow", "act"])
def test_network_uses_integer_values_and_exact_packed_reload(tmp_path, family):
    torch.set_num_threads(1)
    torch.manual_seed(25)
    policy = Policy(PolicyConfig(family=family, width=32)).eval()
    observation, noise = torch.randn(16, 56), torch.randn(16, 8, 3)
    graph = FloatGraph(policy)
    with torch.no_grad():
        expected = graph.sample(observation, noise).numpy()
    compiled = IntegerPolicy(policy, graph, 8)
    actual, trace = compiled.run(observation.numpy(), noise.numpy(), trace=True)
    assert np.mean(np.abs(actual - expected)) < .08
    for node in compiled.nodes:
        value = trace[node["name"]]
        assert value.dtype == np.int64
        assert value.min() >= (-127 if node["operation"] != "softmax" else 0)
        assert value.max() <= (255 if node["operation"] == "softmax" else 127)
    assert compiled.memory()["macs_per_chunk"] > 0
    path = tmp_path / "integer.npz"
    compiled.save(path)
    restored = IntegerPolicy.load(path)
    np.testing.assert_array_equal(actual, restored.run(observation.numpy(), noise.numpy()))
    assert restored.memory() == compiled.memory()
    fake = FloatGraph(policy, graph.scales(), bits=4)
    loss = fake.sample(observation, noise).square().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())


def test_refinement_recovers_optimizer_and_random_state(tmp_path, monkeypatch):
    import hashlib
    import json
    from cobot import integer_study
    torch.set_num_threads(1)
    torch.manual_seed(97)
    policy = Policy(PolicyConfig(family="flow", width=32)).eval()
    observations, noise = torch.randn(12, 56), torch.randn(12, 8, 3)
    source = tmp_path / "base.pt"
    torch.save({"policy_config": policy.config.to_dict(), "weights": policy.state_dict(),
                "run_config": {"task": "insert", "family": "flow", "count": 50, "seed": 401}}, source)
    graph = FloatGraph(policy)
    with torch.no_grad():
        graph.sample(observations, noise)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"scales": graph.scales(), "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}))
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"refinement": {"steps": 3, "batch_size": 4, "learning_rate": .00002, "gradient_limit": 1.}}))
    monkeypatch.setattr(integer_study, "load_trajectories", lambda *args: (observations, noise))
    refine = integer_study.refine_integer
    refine(source, calibration, tmp_path / "full", config, "cpu")
    refine(source, calibration, tmp_path / "resume", config, "cpu", 1)
    refine(source, calibration, tmp_path / "resume", config, "cpu")
    a = torch.load(tmp_path / "full/last.pt", weights_only=False)
    b = torch.load(tmp_path / "resume/last.pt", weights_only=False)
    assert a["losses"] == b["losses"]
    for name in a["weights"]:
        torch.testing.assert_close(a["weights"][name], b["weights"][name], rtol=0, atol=0)
    first, second = IntegerPolicy.load(tmp_path / "full/weights-4.npz"), IntegerPolicy.load(tmp_path / "resume/weights-4.npz")
    np.testing.assert_array_equal(first.run(observations.numpy(), noise.numpy()), second.run(observations.numpy(), noise.numpy()))


@pytest.mark.parametrize("width", [8, 64])
def test_integer_layernorm_matches_float_when_epsilon_dominates(width):
    class NormPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config=PolicyConfig(family="act",observation_dim=width)
            self.norm=torch.nn.LayerNorm(width,eps=1e-5)
            self.register_buffer("observation_mean",torch.zeros(width))
            self.register_buffer("observation_scale",torch.ones(width))
    class Graph:
        nodes=[{"name":"observation","operation":"input","inputs":[]},
               {"name":"normalized","operation":"norm","inputs":["observation"],"layer":"norm"},
               {"name":"output","operation":"clip","inputs":["normalized"]}]
        def scales(self):return {"observation":.001,"normalized":1/127,"output":1/127}
    policy=NormPolicy().eval()
    model=IntegerPolicy(policy,Graph(),8)
    sample=np.zeros((1,width),dtype=np.float32);sample[0,-1]=.001
    with torch.no_grad():expected=policy.norm(torch.from_numpy(sample)).clamp(-1,1).numpy()
    np.testing.assert_allclose(model.run(sample),expected,atol=1/127,rtol=0)
