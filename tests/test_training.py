import json
import numpy as np
import torch

from cobot.datasets import generate
from cobot.env import ManipulationEnv
from cobot.training import load_policy, load_trajectories, train


def test_tiny_cpu_training_and_environment_rollout(tmp_path):
    generate("insert", count=2, root=tmp_path / "data")
    obs, actions = load_trajectories("insert", 2, tmp_path / "data")
    assert len(obs) == len(actions)
    train("insert", "bc", 2, 401, 200, "cpu", tmp_path / "model", tmp_path / "data", 64)
    policy, checkpoint = load_policy(tmp_path / "model/last.pt")
    assert np.mean(checkpoint["losses"][-20:]) < np.mean(checkpoint["losses"][:20]) / 2
    env = ManipulationEnv("insert")
    current = env.reset(10000)
    previous = current
    for _ in range(5):
        with torch.no_grad():
            action = policy.sample(torch.from_numpy(np.r_[previous, current]).unsqueeze(0))[0, 0].numpy()
        previous = current
        current, _, _, _ = env.step(action)
    assert np.isfinite(current).all()
    metrics = json.loads((tmp_path / "model/metrics.json").read_text())
    assert metrics["steps"] == 200 and metrics["training_seconds"] > 0
    env.close()


def test_long_chunk_training_resume_preserves_horizon(tmp_path):
    generate("insert", count=2, root=tmp_path / "data")
    output = tmp_path / "long"
    train("insert", "flow", 2, 401, 2, "cpu", output, tmp_path / "data", 8, horizon=16)
    train("insert", "flow", 2, 401, 4, "cpu", output, tmp_path / "data", 8, horizon=16)
    policy, checkpoint = load_policy(output / "last.pt")
    assert checkpoint["step"] == 4 and policy.config.horizon == 16
    obs, _ = load_trajectories("insert", 2, tmp_path / "data", horizon=16)
    with torch.no_grad():
        actions = policy.sample(obs[:2], steps=2)
    assert actions.shape == (2, 16, 3) and torch.isfinite(actions).all()


def test_default_updates_match_the_recorded_reference(tmp_path):
    import hashlib
    from pathlib import Path
    fixture = json.loads(Path("tests/fixtures/training-default.json").read_text())
    folder = tmp_path / "data" / "insert"
    folder.mkdir(parents=True)
    manifest = {"seeds": [], "episodes": {}}
    for row in fixture["episodes"]:
        seed = row["seed"]
        file = folder / f"episode-{seed:06d}.npz"
        np.savez_compressed(file, observations=np.asarray(row["observations"], dtype=np.float32),
                            actions=np.asarray(row["actions"], dtype=np.float32))
        manifest["seeds"].append(seed)
        manifest["episodes"][str(seed)] = hashlib.sha256(file.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    settings = fixture["settings"]
    train("insert", "flow", 2, settings["seed"], settings["steps"], "cpu", tmp_path / "model",
          tmp_path / "data", settings["batch_size"])
    policy, _ = load_policy(tmp_path / "model/last.pt")
    with torch.no_grad():
        actual = policy.sample(torch.tensor(fixture["observation"]), torch.tensor(fixture["noise"]))
    torch.testing.assert_close(actual, torch.tensor(fixture["expected_actions"]), rtol=2e-6, atol=2e-6)
