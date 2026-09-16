import hashlib
import json
import pytest
import torch
from cobot import distillation, vision_training
from cobot.policies import Policy, PolicyConfig


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(28, 28)

    def forward(self, images, states):
        return self.layer(states)


@pytest.mark.parametrize("stage", ["student", "student_bc", "image"])
def test_training_restart_matches_uninterrupted_and_recovers_metrics(tmp_path, monkeypatch, stage):
    torch.set_num_threads(1)
    torch.manual_seed(93)
    policy = Policy(PolicyConfig(family="flow", width=32))
    initial = {"policy_config": policy.config.to_dict(), "weights": policy.state_dict(),
               "run_config": {"task": "push", "count": 10, "seed": 401},
               "step": 5, "data_manifest_sha256": "test-data"}
    if stage.startswith("student"):
        module, train = distillation, distillation.distill
        observations = torch.randn(16, 56)
        actions = torch.randn(16, policy.config.horizon, 3)
        monkeypatch.setattr(module, "load_trajectories",
                            lambda task, count, horizon: (observations, actions[:, :horizon]))
        extra = {"pairs": 16, "bc_weight": 1.0 if stage == "student_bc" else 0.0}
    else:
        module, train = vision_training, vision_training.refine_images
        initial.update(vision={"trainable": False}, vision_weights=TinyEncoder().state_dict())
        images = torch.zeros(16, 8, 8, 3, dtype=torch.uint8)
        states, actions = torch.randn(16, 28), torch.randn(16, 8, 3)
        previous = torch.arange(16).sub(1).clamp(min=0)
        monkeypatch.setattr(module, "ImageEncoder", TinyEncoder)
        monkeypatch.setattr(module, "image_training_data", lambda *args: (images, states, actions, previous))
        extra = {}
    monkeypatch.setattr(module, "source_hash", lambda: "test-source")
    teacher = tmp_path/"teacher.pt"
    torch.save(initial, teacher)
    full, resumed = tmp_path/"full", tmp_path/"resumed"
    train(teacher, full, steps=3, device="cpu", batch_size=4, **extra)
    train(teacher, resumed, steps=1, device="cpu", batch_size=4, **extra)
    report = train(teacher, resumed, steps=3, device="cpu", batch_size=4, **extra)
    first = torch.load(full/"last.pt", weights_only=False)
    second = torch.load(resumed/"last.pt", weights_only=False)
    assert first["losses"] == second["losses"]
    for key in ("weights", "training_weights", "vision_weights", "training_vision_weights"):
        if key in first:
            for name in first[key]:
                torch.testing.assert_close(first[key][name], second[key][name], rtol=0, atol=0)
    before = hashlib.sha256((resumed/"last.pt").read_bytes()).hexdigest()
    (resumed/"metrics.json").unlink()
    repeated = train(teacher, resumed, steps=3, device="cpu", batch_size=4, **extra)
    assert repeated["steps"] == 3 and repeated["loss"] == report["loss"]
    assert json.loads((resumed/"metrics.json").read_text())["steps"] == 3
    assert hashlib.sha256((resumed/"last.pt").read_bytes()).hexdigest() == before


@pytest.mark.parametrize("train", [distillation.distill, vision_training.refine_images])
def test_training_requires_positive_steps(train, tmp_path):
    with pytest.raises(ValueError, match="positive"):
        train(tmp_path/"absent.pt", tmp_path/"output", steps=0)
