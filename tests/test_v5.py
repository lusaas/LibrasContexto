from __future__ import annotations

import json
from pathlib import Path

from salembohm.v5 import aggregate_per_gloss_seed_summaries, make_local_only_config


def _write_metrics(path: Path, *, gloss: str, contextual: bool) -> None:
    payload = {
        "test": {
            "per_gloss_accuracy": {gloss: 0.75 if contextual else 0.5},
            "per_gloss_auroc": {gloss: 0.8 if contextual else 0.6},
            "per_gloss_confusion": {
                gloss: [[3, 1], [1, 3]] if contextual else [[2, 2], [2, 2]],
            },
            "predictions": {
                "gloss_labels": [gloss] * 8,
            },
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_make_local_only_config(tmp_path: Path) -> None:
    source = Path("/home/murilo/Documentos/SalemBohm/configs/phoenix2014t_v5_best.yaml")
    target = tmp_path / "local.yaml"
    written = make_local_only_config(source, target)
    assert written == str(target)
    payload = target.read_text(encoding="utf-8")
    assert "baseline_mode: local_only" in payload


def test_aggregate_per_gloss_seed_summaries(tmp_path: Path) -> None:
    contextual_dir = tmp_path / "contextual"
    local_dir = tmp_path / "local"
    contextual_dir.mkdir()
    local_dir.mkdir()

    ctx_metrics_13 = contextual_dir / "seed13_metrics.json"
    ctx_metrics_17 = contextual_dir / "seed17_metrics.json"
    local_metrics_13 = local_dir / "seed13_metrics.json"
    local_metrics_17 = local_dir / "seed17_metrics.json"
    _write_metrics(ctx_metrics_13, gloss="G1", contextual=True)
    _write_metrics(ctx_metrics_17, gloss="G1", contextual=True)
    _write_metrics(local_metrics_13, gloss="G1", contextual=False)
    _write_metrics(local_metrics_17, gloss="G1", contextual=False)

    contextual_summary = {
        "runs": [
            {"seed": 13, "metrics_path": str(ctx_metrics_13)},
            {"seed": 17, "metrics_path": str(ctx_metrics_17)},
        ]
    }
    local_summary = {
        "runs": [
            {"seed": 13, "metrics_path": str(local_metrics_13)},
            {"seed": 17, "metrics_path": str(local_metrics_17)},
        ]
    }
    contextual_summary_path = tmp_path / "contextual_summary.json"
    local_summary_path = tmp_path / "local_summary.json"
    contextual_summary_path.write_text(json.dumps(contextual_summary), encoding="utf-8")
    local_summary_path.write_text(json.dumps(local_summary), encoding="utf-8")

    summary = aggregate_per_gloss_seed_summaries(contextual_summary_path, local_summary_path, tmp_path / "out")
    assert summary["shared_seeds"] == [13, 17]
    assert len(summary["rows"]) == 1
    row = summary["rows"][0]
    assert row["gloss"] == "G1"
    assert row["num_examples"] == 8
    assert row["contextual_f1_mean"] > row["local_f1_mean"]
    assert row["delta_accuracy_mean"] > 0
