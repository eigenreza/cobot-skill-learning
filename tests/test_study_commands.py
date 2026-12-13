"""Check public study entry points and Windows-style spawned output folders."""

from concurrent.futures import ProcessPoolExecutor
import importlib
import multiprocessing
from pathlib import Path

import pytest


def spawned_folder():
    from cobot import study_safety
    return str(study_safety.BASE)


@pytest.mark.parametrize("name", ["safety", "noise", "noisy", "camera", "integer"])
def test_study_entry_preserves_stage_runner(name, monkeypatch, tmp_path):
    module = importlib.import_module("cobot.study_" + name)
    stage_runner = module.run
    monkeypatch.setattr(module, "initialize", lambda folder: None)
    monkeypatch.setattr(module, "SEEDS", [], raising=False)
    monkeypatch.setattr(module, "main", lambda: (str(module.BASE), module.WORKERS, module.DEVICE))
    for key in ["BASE", "WORKERS", "DEVICE"]:
        monkeypatch.setattr(module, key, getattr(module, key))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    assert module.execute(tmp_path, 2, "cpu") == (str(tmp_path), 2, "cpu")
    assert module.run is stage_runner
    with pytest.raises(ValueError, match="positive"):
        module.execute(tmp_path, 0)


def test_spawned_worker_receives_custom_output_folder(tmp_path):
    from cobot import study_safety
    original = Path.write_text
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                             initializer=study_safety.initialize, initargs=(str(tmp_path),)) as pool:
        assert pool.submit(spawned_folder).result(timeout=60) == str(tmp_path)
    assert Path.write_text is original
