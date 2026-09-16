import hashlib
import json
from pathlib import Path

import pytest
from cobot.reproducibility import verify_splits


def test_frozen_experiment_inputs():
    verify_splits(Path("configs"))


def test_overlapping_seeds_rejected(tmp_path):
    file = tmp_path / "seeds.json"
    file.write_text(json.dumps({"data": [1, 2], "evaluation": [2, 3]}))
    (tmp_path / "frozen_manifest.json").write_text(json.dumps({"seeds.json": hashlib.sha256(file.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="overlap"):
        verify_splits(tmp_path)


def test_modified_frozen_input_rejected(tmp_path):
    (tmp_path / "seeds.json").write_text("{}")
    (tmp_path / "frozen_manifest.json").write_text(json.dumps({"seeds.json": "wrong"}))
    with pytest.raises(ValueError, match="changed"):
        verify_splits(tmp_path)


def test_record_audit_rejects_repeated_and_wrong_split_episodes(tmp_path):
    from cobot.reproducibility import audit_records
    from cobot.reporting import write_json
    config = tmp_path/"configs"
    root = tmp_path/"results"
    write_json(config/"seeds.json", {"training": [401], "validation": list(range(10000,10100)),
                                     "evaluation": list(range(30000,30100))})
    write_json(config/"training_matrix.json", {"runs": [{"task": "push", "family": "flow",
                   "input": "state", "count": 50, "seed": 401}]})
    for name in ["supplementary_matrix", "derived_matrix"]:
        write_json(config/(name+".json"), {"conditions": []})
    write_json(config/"mode_coverage.json", {"training_seeds": [], "solvers": [], "split": "evaluation"})
    label = "main/push/state-flow-50-401"
    record = {"id": label, "training": {"seed": 401},
              "episodes": [{"seed": seed} for seed in range(30000,30100)]}
    path = root/"episodes"/(label+".json")
    write_json(path, record)
    write_json(root/"catalog.json", {"files": ["episodes/"+label+".json"], "planned_conditions": 17})
    assert audit_records(root, config)["conditions"] == 1
    with pytest.raises(ValueError, match="complete frozen plan"):
        audit_records(root, config, complete=True)
    record["episodes"][1]["seed"] = 30000
    write_json(path, record)
    with pytest.raises(ValueError, match="frozen split"):
        audit_records(root, config)
    record["episodes"] = [{"seed": seed} for seed in range(10000,10100)]
    write_json(path, record)
    with pytest.raises(ValueError, match="frozen split"):
        audit_records(root, config)
