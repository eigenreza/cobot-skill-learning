# Result records and provenance

This directory contains the compact observations needed to regenerate the reported tables and figures. The [main README](../README.md) states the findings, and the [evaluation protocol](../docs/evaluation.md) defines the statistics. Training checkpoints and raw trajectory datasets are regenerated separately.

## Files and roles

| Path | Contents |
|---|---|
| [settings.json](settings.json) | Task tolerances, training seeds, evaluation counts and bootstrap settings |
| [catalog.json](catalog.json) | Paths of the collected main and supplementary episode records |
| [episodes/](episodes/) | Per-training-seed outcomes, condition settings and provenance hashes |
| [summary.json](summary.json) | Derived cells, paired comparisons, delay tolerances and headline source identifiers |
| [extensions/](extensions/) | Validation and frozen evaluation records for each additional study |
| [extensions-summary.json](extensions-summary.json) | Derived selections, aggregate metrics and paired extension comparisons |
| [training.json](training.json), [study-training.json](study-training.json) | Model configurations, training durations and checkpoint identities |
| [datasets.json](datasets.json), [practice.json](practice.json) | Expert acceptance records and retained practice sequences |
| [timing/](timing/) | Per-call measurements, runtime conditions and generated timing summaries |
| [browser-parity.json](browser-parity.json) | Exported graph hashes and measured browser-to-Python numerical agreement |
| [figures/](figures/) | Plots regenerated from the compact records |

## Trace a headline or table cell

In `summary.json`, `key_results` contains the headline rows and their `source_ids`. A source can identify a cell in `cells` or an extension record. Each ordinary cell fixes `study`, `task`, `family`, `count`, `input` and `condition`. Its `source_ids` identify the per-training-seed records under `episodes/`. Append `.json` to an identifier to locate that record.

For example, `main/push/state-flow-50` aggregates the matching training-seed records under `episodes/main/push/`. The following read-only query prints that cell and verifies its source identities. Run it from the repository root with the configured Python interpreter:

```python
import json
from pathlib import Path

root = Path("results")
summary = json.loads((root / "summary.json").read_text())
cell = next(row for row in summary["cells"]
            if row["id"] == "main/push/state-flow-50")
print(cell["condition"], cell["metrics"]["success"])
for identifier in cell["source_ids"]:
    path = root / "episodes" / (identifier + ".json")
    record = json.loads(path.read_text())
    assert record["id"] == identifier
    print(path, record["training"]["seed"], len(record["episodes"]))
```

`training.seed` identifies the fitted model. An episode's `seed` identifies its scene and random stream. A record's `settings` describes execution; `provenance` binds model and numerical-code hashes where recorded. `source_sha256` identifies the raw record from which the compact record was collected. A `count` is the number of accepted training trajectories, not the number of evaluation episodes.

## Read metrics and differences

A measured metric stores `mean`, `low` and `high`, plus eligible `episodes`, `training_seeds`, `confidence` and `resamples`. Rates are fractions in JSON and percentages in rendered tables. The field named `mean` holds the reported central statistic; for lead time that statistic is a median. A `too few` status with null estimates leaves the eligible count available.

In `comparisons`, `difference` is `first` minus `second` for the named metric. Pairing uses matching training and episode seeds. Extension fields name their own subtraction direction, such as `paired_path_minus_barrier` and `paired_minus_base`; their rendered tables label the comparator. A zero-width bootstrap interval records identical observed outcomes, not a guarantee for future episodes.

The native learning cell and the exported-float deployment cell are separate evaluations. Compare INT8 with its matched deployment float reference. Compare an integer-emulation result with its study's float reference. All of these conditions retain their own identifiers and model provenance.

## Recompute or verify

After the [environment setup](../docs/reproduce.md), run these from the repository root. On Linux, replace `./run.ps1` with `sh run.sh`.

```powershell
./run.ps1 report --check
./run.ps1 figures --check
./run.ps1 timing-report --check
./run.ps1 audit-records --complete
```

The check forms compare committed outputs with recomputed values. Omitting `--check` from the report commands writes regenerated outputs. `audit-records --complete` checks completeness, frozen settings and provenance. These operations use the committed compact records and require no model training.

The `collect-results`, `collect-extension` and `collect-timing` commands import raw experiment outputs after experiments have been repeated. They are not needed to inspect a fresh checkout. See [reproduction](../docs/reproduce.md) for that workflow.
