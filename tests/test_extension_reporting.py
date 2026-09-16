"""Reject changes to selected settings and matched primary safety outcomes."""

import copy
import json
from pathlib import Path

import pytest

from cobot.extension_reporting import summarize_path


def test_path_report_rejects_changed_selection_and_primary_outcome():
    document = json.loads(Path("results/extensions/path-safety.json").read_text())
    changed = copy.deepcopy(document)
    changed["selection"]["horizon"] = .1
    with pytest.raises(ValueError, match="validation-only"):
        summarize_path(changed)
    changed = copy.deepcopy(document)
    baseline = next(row for row in changed["evaluation"] if row["group"] == "none")
    baseline["episodes"][0]["success"] = not baseline["episodes"][0]["success"]
    with pytest.raises(ValueError, match="primary safety outcome"):
        summarize_path(changed)
