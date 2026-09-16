import numpy as np
import torch

from cobot.deployment import quantize_model, timing_summary
from cobot.export import export_model, session
from cobot.policies import Policy, PolicyConfig


def test_integer_export_preserves_actions_with_bounded_error(tmp_path):
    torch.manual_seed(17)
    torch.set_num_threads(1)
    policy = Policy(PolicyConfig(family="flow", width=64)).eval()
    source = export_model(policy, tmp_path/"float.onnx", steps=4)
    rng = np.random.default_rng(19)
    observations = rng.normal(size=(64, 56)).astype(np.float32)
    noise = rng.normal(size=(64, 8, 3)).astype(np.float32)
    target = quantize_model(source, tmp_path/"int8.onnx", observations, noise)
    floating, quantized = session(source), session(target)
    for _ in range(32):
        feeds = {"observation": rng.normal(size=(1, 56)).astype(np.float32),
                 "noise": rng.normal(size=(1, 8, 3)).astype(np.float32)}
        expected = floating.run(None, feeds)[0]
        actual = quantized.run(None, feeds)[0]
        assert np.max(np.abs(expected-actual)) < .08
        assert np.isfinite(actual).all()
        assert np.max(np.abs(actual)) <= 1


def test_timing_interval_has_known_constant_answer():
    result = timing_summary(np.full(1000, 2.5))
    assert result["p50"] == {"value": 2.5, "low": 2.5, "high": 2.5}
    assert result["p99"] == result["p50"]
    assert timing_summary([1, 2])["status"] == "too few"
