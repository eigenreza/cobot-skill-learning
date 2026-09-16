import json
import numpy as np
from cobot.datasets import export_lerobot


def test_official_dataset_writer_reader_round_trip(tmp_path):
    folder = tmp_path/"raw"/"insert"
    folder.mkdir(parents=True)
    seeds = [1000, 1001]
    manifest = {"seeds": seeds, "images": False, "subsets": {"2": seeds}}
    (folder/"manifest.json").write_text(json.dumps(manifest))
    expected = []
    for index, seed in enumerate(seeds):
        observations = (np.arange(112).reshape(4, 28)/100+index).astype(np.float32)
        actions = np.full((4, 3), .1*index, dtype=np.float32)
        np.savez(folder/f"episode-{seed:06d}.npz", observations=observations, actions=actions)
        expected.extend(zip(observations, actions, strict=True))
    result = export_lerobot("insert", tmp_path/"raw", tmp_path/"converted")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    loaded = LeRobotDataset("cobot/insert", root=result)
    assert len(loaded) == len(expected)
    assert loaded.meta.info["codebase_version"] == "v3.0"
    for index, (observation, action) in enumerate(expected):
        frame = loaded[index]
        np.testing.assert_array_equal(frame["observation.state"].numpy(), observation)
        np.testing.assert_array_equal(frame["action"].numpy(), action)
