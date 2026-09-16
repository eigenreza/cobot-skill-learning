import copy
import pytest
from cobot.deployment import timing_summary
from cobot.latency import render_timing_results
from cobot.reporting import read_json, write_json


def test_timing_tables_rebuild_without_raw_runs_and_detect_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    values = [2.5]*1000
    source = {"hardware": "test CPU", "load": "test", "models": {
        "float": {"milliseconds": values, "summary": timing_summary(values)}}}
    root = tmp_path/"results/timing"
    record = root/"push-flow-401-python.json"
    write_json(record, source)
    report = render_timing_results(root)
    assert report["rows"][0]["p50"]["mean"] == 2.5
    assert not (tmp_path/"runs").exists()
    render_timing_results(root, check=True)
    site = tmp_path/"web/public/data/timing.json"
    changed = copy.deepcopy(report)
    changed["rows"][0]["p50"]["mean"] = 999
    write_json(site, changed)
    with pytest.raises(ValueError, match="table differs"):
        render_timing_results(root, check=True)
    write_json(site, report)
    source["models"]["float"]["milliseconds"][0] = 888
    write_json(record, source)
    with pytest.raises(ValueError, match="statistics differ"):
        render_timing_results(root)
    assert read_json(site) == report


def test_timing_model_identity_is_bound_to_training_count(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.chdir(tmp_path)
    root = tmp_path/"results/timing"
    manifest = root/"push-flow-401-manifest.json"
    write_json(manifest, {"training": {"task": "push", "family": "flow", "count": 50, "seed": 401}})
    values = [1.25]*1000
    source = {"hardware": "test CPU", "load": "test",
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "models": {"float": {"milliseconds": values, "summary": timing_summary(values)}}}
    write_json(root/"push-flow-401-python.json", source)
    assert render_timing_results(root)["rows"][0]["training"]["count"] == 50
    altered = read_json(manifest)
    altered["training"]["count"] = 200
    write_json(manifest, altered)
    with pytest.raises(ValueError, match="manifest differs"):
        render_timing_results(root)


def test_speedup_uses_ratio_of_medians_and_rejects_invalid_calls():
    from cobot.latency import speedup_interval
    ratio = speedup_interval([2.]*1000, [.25]*1000, resamples=100)
    assert ratio["mean"] == ratio["low"] == ratio["high"] == 8
    with pytest.raises(ValueError, match="positive finite"):
        speedup_interval([2.]*1000, [0.]*1000)
    with pytest.raises(ValueError, match="at least"):
        speedup_interval([2.]*999, [.25]*1000)
