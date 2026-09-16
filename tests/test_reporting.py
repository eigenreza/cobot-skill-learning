import copy
import json
import numpy as np
import pytest
from cobot.reporting import median_interval, metric_values, paired_records, summarize, render_report, render_findings, write_json


def record(seed, successes=75):
    return {"id": f"main/push/state-flow-50-{seed}", "input": "state", "condition": {},
            "training": {"task": "push", "family": "flow", "count": 50, "seed": seed},
            "episodes": [{"seed": 30000+i, "success": i < successes} for i in range(100)]}


def prepare(root, seeds):
    files = []
    for seed in seeds:
        name = f"episodes/{seed}.json"
        write_json(root/name, record(seed))
        files.append(name)
    write_json(root/"catalog.json", {"files": files})
    write_json(root/"settings.json", {})
    write_json(root/"datasets.json", {})


def test_incomplete_training_seeds_do_not_produce_estimates(tmp_path):
    prepare(tmp_path, [401, 809])
    cell = summarize(tmp_path)["cells"][0]
    assert cell["status"] == "pending" and cell["metrics"] == {}


def test_conditional_metrics_exclude_ineligible_episodes():
    document = {"episodes": [{"success": True, "caught": False, "false_alarm": True},
                             {"success": False, "caught": True, "false_alarm": False}]}
    assert np.isnan(metric_values(document, "caught")[0])
    assert metric_values(document, "caught")[1] == 1
    assert metric_values(document, "false_alarm")[0] == 1
    assert np.isnan(metric_values(document, "false_alarm")[1])
    assert median_interval([[2.]*29])["status"] == "too few"
    median = median_interval([[2.]*40, [2.]*40, [2.]*40], resamples=100)
    assert median["low"] == median["mean"] == median["high"] == 2


def test_paired_comparison_checks_episode_identity():
    first = [record(seed) for seed in [401, 809, 1601]]
    second = copy.deepcopy(first)
    assert paired_records(first, second)["mean"] == 0
    second[0]["episodes"].reverse()
    with pytest.raises(ValueError, match="identical episode seeds"):
        paired_records(first, second)


def test_result_check_rejects_changed_site_or_readme(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path/"results"
    prepare(root, [401, 809, 1601])
    (tmp_path/"README.md").write_text("<!-- results:start -->\n<!-- results:end -->")
    render_report(root)
    cell = summarize(root)["cells"][0]
    assert cell["per_seed"] == [{"seed": seed, "episodes": 100, "successes": 75} for seed in [401, 809, 1601]]
    render_report(root, check=True)
    site = tmp_path/"web/public/data/summary.json"
    original = site.read_text()
    changed = json.loads(original)
    changed["cells"][0]["metrics"]["success"]["mean"] = .99
    site.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="summary differs"):
        render_report(root, check=True)
    site.write_text(original)
    readme = tmp_path/"README.md"
    readme.write_text(readme.read_text().replace("75.0%", "99.0%"))
    with pytest.raises(ValueError, match="table differs"):
        render_report(root, check=True)


def test_headlines_use_fixed_evaluation_endpoints_and_paired_solver_difference():
    from cobot.headlines import key_results, SOLVER_TWO, SOLVER_EIGHT
    def cell(identifier, mean, status="complete"):
        return {"id": identifier, "status": status, "metrics": {"success": {"mean": mean, "low": mean-.01, "high": mean+.01}}}
    ids = [f"deployment/{task}-flow-evaluation-{kind}" for task in ["insert", "push"] for kind in ["int8", "float"]]
    summary = {"cells": [cell(i, .8) for i in ids]+[cell(SOLVER_TWO, .9), cell(SOLVER_EIGHT, .9), cell("deployment/insert-flow-validation-int8", .1), cell("student/insert", .2)],
               "comparisons": [{"first": a, "second": b, "metric": "success", "difference": {"mean": 0, "low": -.02, "high": .02}} for a,b in [(ids[0],ids[1]),(ids[2],ids[3]),(SOLVER_TWO,SOLVER_EIGHT)]]}
    rows = key_results(summary)
    assert [r["capability"] for r in rows] == ["Fast generation", "Small integer models"]
    assert "0.0 pp [-2.0, 2.0]" in render_findings(summary)
    assert "10.0%" not in render_findings(summary) and "student" not in render_findings(summary)
    summary["cells"][4]["status"] = "pending"
    assert "Fast generation" not in render_findings(summary)
    summary["comparisons"] = []
    assert key_results(summary) == []


def test_solver_comparison_preserves_pairing():
    from cobot.reporting import comparisons
    from cobot.headlines import SOLVER_TWO, SOLVER_EIGHT
    first = [record(seed, 80) for seed in [401, 809, 1601]]
    second = [record(seed, 75) for seed in [401, 809, 1601]]
    comparison = comparisons({SOLVER_TWO: first, SOLVER_EIGHT: second})[0]
    assert comparison["difference"]["mean"] == pytest.approx(.05)
    second[1]["episodes"].reverse()
    with pytest.raises(ValueError, match="identical episode seeds"):
        comparisons({SOLVER_TWO: first, SOLVER_EIGHT: second})


def test_generated_method_tables_are_checked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prepare(tmp_path/"results", [401, 809, 1601])
    (tmp_path/"docs").mkdir()
    path = tmp_path/"docs/evaluation.md"
    path.write_text("<!-- results:start -->\n<!-- results:end -->")
    render_report()
    assert "75 / 100" in path.read_text()
    render_report(check=True)
    path.write_text(path.read_text().replace("75 / 100", "99 / 100"))
    with pytest.raises(ValueError, match="docs/evaluation.md results table differs"):
        render_report(check=True)


def test_helper_cost_preserves_complete_learning_sequences():
    from cobot.reporting import helper_cost
    practice = {f"help/push-{seed}": {"episodes": [{"interventions": total}]+[{"interventions": 0}]*29}
                for seed, total in zip([401, 809, 1601], [1, 3, 8], strict=True)}
    result = helper_cost(practice, "push", 30)
    assert (result["mean"], result["low"], result["high"]) == (4, 1, 8)
    assert result["episodes"] == 90 and result["training_seeds"] == 3
    reordered = copy.deepcopy(practice)
    for run in reordered.values():
        run["episodes"].reverse()
    assert helper_cost(reordered, "push", 30) == result
    assert helper_cost(practice, "push", 0)["mean"] == 0
    with pytest.raises(ValueError, match="matching training counts"):
        helper_cost(practice, "push", 31)
