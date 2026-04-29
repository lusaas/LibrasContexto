from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import numpy as np
import yaml

from salembohm.config import ExperimentConfig
from salembohm.metrics import macro_f1_from_confusion
from salembohm.utils.io import ensure_dir, write_json
from salembohm.v4 import collect_embeddings, compare_seed_summaries, run_seed_sweep

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional at runtime
    plt = None


def make_local_only_config(
    base_config_path: str | Path,
    output_path: str | Path,
) -> str:
    config = ExperimentConfig.from_yaml(base_config_path)
    config.model.baseline_mode = "local_only"
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    output_path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    return str(output_path)


def _load_summary(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_test_metrics(metrics_path: str | Path) -> dict[str, Any]:
    payload = _load_summary(metrics_path)
    return payload["test"] if "test" in payload else payload


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return fmean(values)


def _safe_stdev(values: list[float]) -> float | None:
    if len(values) <= 1:
        return 0.0 if values else None
    return stdev(values)


def select_best_seed_run(summary_path: str | Path) -> dict[str, Any]:
    summary = _load_summary(summary_path)
    return max(
        summary["runs"],
        key=lambda row: (row["predicted_test"]["sense_macro_f1"], row["predicted_test"]["sense_accuracy"]),
    )


def aggregate_per_gloss_seed_summaries(
    contextual_summary_path: str | Path,
    local_summary_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    contextual = _load_summary(contextual_summary_path)
    local = _load_summary(local_summary_path)
    contextual_runs = {int(row["seed"]): row for row in contextual["runs"]}
    local_runs = {int(row["seed"]): row for row in local["runs"]}
    shared_seeds = sorted(set(contextual_runs) & set(local_runs))
    if not shared_seeds:
        raise ValueError("No overlapping seeds between contextual and local summaries")

    contextual_metrics = {seed: _load_test_metrics(contextual_runs[seed]["metrics_path"]) for seed in shared_seeds}
    local_metrics = {seed: _load_test_metrics(local_runs[seed]["metrics_path"]) for seed in shared_seeds}

    reference_counts = Counter(contextual_metrics[shared_seeds[0]]["predictions"]["gloss_labels"])
    glosses = sorted(
        set(contextual_metrics[shared_seeds[0]]["per_gloss_accuracy"])
        | set(local_metrics[shared_seeds[0]]["per_gloss_accuracy"])
    )

    rows: list[dict[str, Any]] = []
    for gloss in glosses:
        contextual_f1s: list[float] = []
        contextual_accs: list[float] = []
        local_f1s: list[float] = []
        local_accs: list[float] = []
        contextual_aurocs: list[float] = []
        local_aurocs: list[float] = []

        for seed in shared_seeds:
            contextual_confusion = np.asarray(contextual_metrics[seed]["per_gloss_confusion"][gloss], dtype=np.int64)
            local_confusion = np.asarray(local_metrics[seed]["per_gloss_confusion"][gloss], dtype=np.int64)
            contextual_f1s.append(macro_f1_from_confusion(contextual_confusion))
            local_f1s.append(macro_f1_from_confusion(local_confusion))
            contextual_accs.append(float(contextual_metrics[seed]["per_gloss_accuracy"].get(gloss, 0.0)))
            local_accs.append(float(local_metrics[seed]["per_gloss_accuracy"].get(gloss, 0.0)))

            contextual_auroc = contextual_metrics[seed]["per_gloss_auroc"].get(gloss)
            local_auroc = local_metrics[seed]["per_gloss_auroc"].get(gloss)
            if contextual_auroc is not None and not np.isnan(contextual_auroc):
                contextual_aurocs.append(float(contextual_auroc))
            if local_auroc is not None and not np.isnan(local_auroc):
                local_aurocs.append(float(local_auroc))

        delta_f1s = [contextual_f1s[idx] - local_f1s[idx] for idx in range(len(shared_seeds))]
        delta_accs = [contextual_accs[idx] - local_accs[idx] for idx in range(len(shared_seeds))]

        rows.append(
            {
                "gloss": gloss,
                "num_examples": int(reference_counts.get(gloss, 0)),
                "contextual_f1_mean": fmean(contextual_f1s),
                "contextual_f1_stdev": _safe_stdev(contextual_f1s),
                "local_f1_mean": fmean(local_f1s),
                "local_f1_stdev": _safe_stdev(local_f1s),
                "delta_f1_mean": fmean(delta_f1s),
                "delta_f1_stdev": _safe_stdev(delta_f1s),
                "contextual_accuracy_mean": fmean(contextual_accs),
                "contextual_accuracy_stdev": _safe_stdev(contextual_accs),
                "local_accuracy_mean": fmean(local_accs),
                "local_accuracy_stdev": _safe_stdev(local_accs),
                "delta_accuracy_mean": fmean(delta_accs),
                "delta_accuracy_stdev": _safe_stdev(delta_accs),
                "contextual_auroc_mean": _safe_mean(contextual_aurocs),
                "local_auroc_mean": _safe_mean(local_aurocs),
                "delta_auroc_mean": (
                    _safe_mean(contextual_aurocs) - _safe_mean(local_aurocs)
                    if _safe_mean(contextual_aurocs) is not None and _safe_mean(local_aurocs) is not None
                    else None
                ),
            }
        )

    rows.sort(key=lambda row: (row["delta_f1_mean"], row["delta_accuracy_mean"], row["gloss"]), reverse=True)

    output_dir = ensure_dir(output_dir)
    summary = {
        "contextual_summary_path": str(contextual_summary_path),
        "local_summary_path": str(local_summary_path),
        "shared_seeds": shared_seeds,
        "rows": rows,
    }
    write_json(summary, Path(output_dir) / "per_gloss_aggregate.json")
    with (Path(output_dir) / "per_gloss_aggregate.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def compare_embedding_runs(
    contextual_config_path: str | Path,
    contextual_checkpoint_path: str | Path,
    local_config_path: str | Path,
    local_checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    split: str = "test",
    projection_method: str = "umap",
) -> dict[str, Any]:
    output_dir = ensure_dir(output_dir)
    contextual_output = output_dir / "contextual"
    local_output = output_dir / "local"
    contextual_summary = collect_embeddings(
        contextual_config_path,
        contextual_checkpoint_path,
        contextual_output,
        split=split,
        projection_method=projection_method,
    )
    local_summary = collect_embeddings(
        local_config_path,
        local_checkpoint_path,
        local_output,
        split=split,
        projection_method=projection_method,
    )

    contextual_npz = np.load(contextual_output / "embeddings.npz")
    local_npz = np.load(local_output / "embeddings.npz")

    contextual_silhouette = {row["gloss"]: row["silhouette"] for row in contextual_summary["per_gloss_silhouette"]}
    local_silhouette = {row["gloss"]: row["silhouette"] for row in local_summary["per_gloss_silhouette"]}
    shared_glosses = sorted(set(contextual_silhouette) & set(local_silhouette))
    per_gloss_delta = [
        {
            "gloss": gloss,
            "contextual_silhouette": contextual_silhouette[gloss],
            "local_silhouette": local_silhouette[gloss],
            "delta": contextual_silhouette[gloss] - local_silhouette[gloss],
        }
        for gloss in shared_glosses
    ]
    per_gloss_delta.sort(key=lambda row: row["delta"], reverse=True)

    comparison = {
        "projection_method_contextual": contextual_summary["projection_method"],
        "projection_method_local": local_summary["projection_method"],
        "contextual_summary": contextual_summary,
        "local_summary": local_summary,
        "mean_silhouette_contextual": (
            fmean(row["silhouette"] for row in contextual_summary["per_gloss_silhouette"])
            if contextual_summary["per_gloss_silhouette"]
            else 0.0
        ),
        "mean_silhouette_local": (
            fmean(row["silhouette"] for row in local_summary["per_gloss_silhouette"])
            if local_summary["per_gloss_silhouette"]
            else 0.0
        ),
        "per_gloss_silhouette_delta": per_gloss_delta,
    }
    write_json(comparison, output_dir / "embedding_comparison.json")

    if plt is not None:
        contextual_projection = contextual_npz["projection"]
        local_projection = local_npz["projection"]
        contextual_labels = contextual_npz["sense_label"]
        local_labels = local_npz["sense_label"]
        label_order = sorted(set(contextual_labels.tolist()) | set(local_labels.tolist()))
        color_ids = {label: idx for idx, label in enumerate(label_order)}
        contextual_colors = [color_ids[label] for label in contextual_labels.tolist()]
        local_colors = [color_ids[label] for label in local_labels.tolist()]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].scatter(contextual_projection[:, 0], contextual_projection[:, 1], c=contextual_colors, s=14, alpha=0.75, cmap="tab20")
        axes[0].set_title("Contextual Embeddings")
        axes[0].set_xlabel("Dim 1")
        axes[0].set_ylabel("Dim 2")
        axes[1].scatter(local_projection[:, 0], local_projection[:, 1], c=local_colors, s=14, alpha=0.75, cmap="tab20")
        axes[1].set_title("Local-only Embeddings")
        axes[1].set_xlabel("Dim 1")
        axes[1].set_ylabel("Dim 2")
        fig.tight_layout()
        fig.savefig(output_dir / "embedding_comparison.png", dpi=180)
        plt.close(fig)

    return comparison


def write_v5_report(
    output_dir: str | Path,
    *,
    contextual_summary_path: str | Path,
    local_summary_path: str | Path,
    per_gloss_summary_path: str | Path,
    embedding_comparison_path: str | Path,
    compare_summary_path: str | Path,
) -> dict[str, Any]:
    output_dir = ensure_dir(output_dir)
    contextual = _load_summary(contextual_summary_path)
    local = _load_summary(local_summary_path)
    per_gloss = _load_summary(per_gloss_summary_path)
    embedding = _load_summary(embedding_comparison_path)
    compare = _load_summary(compare_summary_path)

    report = {
        "contextual_mean_predicted_f1": contextual["aggregate"]["predicted_test.sense_macro_f1"]["mean"],
        "contextual_mean_predicted_accuracy": contextual["aggregate"]["predicted_test.sense_accuracy"]["mean"],
        "contextual_mean_gold_f1": contextual["aggregate"]["gold_test.sense_macro_f1"]["mean"],
        "local_mean_predicted_f1": local["aggregate"]["predicted_test.sense_macro_f1"]["mean"],
        "local_mean_predicted_accuracy": local["aggregate"]["predicted_test.sense_accuracy"]["mean"],
        "local_mean_gold_f1": local["aggregate"]["gold_test.sense_macro_f1"]["mean"],
        "delta_predicted_f1": compare["aggregate_deltas"]["predicted_test.sense_macro_f1.delta"]["mean"],
        "delta_predicted_accuracy": compare["aggregate_deltas"]["predicted_test.sense_accuracy.delta"]["mean"],
        "delta_gold_f1": compare["aggregate_deltas"]["gold_test.sense_macro_f1.delta"]["mean"],
        "top_per_gloss_gains": per_gloss["rows"][:5],
        "bottom_per_gloss_gains": list(reversed(per_gloss["rows"][-5:])),
        "embedding_mean_silhouette_contextual": embedding["mean_silhouette_contextual"],
        "embedding_mean_silhouette_local": embedding["mean_silhouette_local"],
        "embedding_top_gloss_deltas": embedding["per_gloss_silhouette_delta"][:5],
    }
    write_json(report, Path(output_dir) / "report.json")

    lines = [
        "# V5 Report",
        "",
        "## Seed Sweep",
        f"- contextual mean predicted F1: {report['contextual_mean_predicted_f1']:.4f}",
        f"- contextual mean predicted accuracy: {report['contextual_mean_predicted_accuracy']:.4f}",
        f"- contextual mean gold F1: {report['contextual_mean_gold_f1']:.4f}",
        f"- local mean predicted F1: {report['local_mean_predicted_f1']:.4f}",
        f"- local mean predicted accuracy: {report['local_mean_predicted_accuracy']:.4f}",
        f"- local mean gold F1: {report['local_mean_gold_f1']:.4f}",
        f"- delta predicted F1: {report['delta_predicted_f1']:+.4f}",
        f"- delta predicted accuracy: {report['delta_predicted_accuracy']:+.4f}",
        f"- delta gold F1: {report['delta_gold_f1']:+.4f}",
        "",
        "## Top Per-Gloss Gains",
    ]
    for row in report["top_per_gloss_gains"]:
        lines.append(
            f"- {row['gloss']}: delta_F1={row['delta_f1_mean']:+.4f}, contextual_F1={row['contextual_f1_mean']:.4f}, "
            f"local_F1={row['local_f1_mean']:.4f}, n={row['num_examples']}"
        )
    lines.extend(
        [
            "",
            "## Embedding Comparison",
            f"- contextual mean silhouette: {report['embedding_mean_silhouette_contextual']:.4f}",
            f"- local mean silhouette: {report['embedding_mean_silhouette_local']:.4f}",
        ]
    )
    for row in report["embedding_top_gloss_deltas"]:
        lines.append(
            f"- {row['gloss']}: delta={row['delta']:+.4f}, contextual={row['contextual_silhouette']:.4f}, "
            f"local={row['local_silhouette']:.4f}"
        )
    (Path(output_dir) / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_full_v5(
    contextual_config_path: str | Path,
    output_dir: str | Path,
    *,
    seeds: list[int],
    split: str = "test",
    projection_method: str = "umap",
) -> dict[str, Any]:
    output_dir = ensure_dir(output_dir)
    local_config_path = make_local_only_config(contextual_config_path, Path(output_dir) / "local_only_config.yaml")

    contextual_summary = run_seed_sweep(
        contextual_config_path,
        Path(output_dir) / "seed_sweeps" / "contextual",
        seeds,
        split=split,
    )
    local_summary = run_seed_sweep(
        local_config_path,
        Path(output_dir) / "seed_sweeps" / "local",
        seeds,
        split=split,
    )
    compare = compare_seed_summaries(
        Path(output_dir) / "seed_sweeps" / "contextual" / "summary.json",
        Path(output_dir) / "seed_sweeps" / "local" / "summary.json",
        Path(output_dir) / "seed_compare.json",
    )
    per_gloss = aggregate_per_gloss_seed_summaries(
        Path(output_dir) / "seed_sweeps" / "contextual" / "summary.json",
        Path(output_dir) / "seed_sweeps" / "local" / "summary.json",
        Path(output_dir) / "per_gloss",
    )

    best_contextual = select_best_seed_run(Path(output_dir) / "seed_sweeps" / "contextual" / "summary.json")
    paired_local = next(
        row for row in local_summary["runs"] if int(row["seed"]) == int(best_contextual["seed"])
    )
    embedding = compare_embedding_runs(
        contextual_config_path,
        best_contextual["checkpoint_path"],
        local_config_path,
        paired_local["checkpoint_path"],
        Path(output_dir) / "embeddings",
        split=split,
        projection_method=projection_method,
    )
    report = write_v5_report(
        output_dir,
        contextual_summary_path=Path(output_dir) / "seed_sweeps" / "contextual" / "summary.json",
        local_summary_path=Path(output_dir) / "seed_sweeps" / "local" / "summary.json",
        per_gloss_summary_path=Path(output_dir) / "per_gloss" / "per_gloss_aggregate.json",
        embedding_comparison_path=Path(output_dir) / "embeddings" / "embedding_comparison.json",
        compare_summary_path=Path(output_dir) / "seed_compare.json",
    )

    summary = {
        "seeds": seeds,
        "contextual_summary": contextual_summary,
        "local_summary": local_summary,
        "seed_compare": compare,
        "per_gloss_summary": per_gloss,
        "best_contextual_seed": int(best_contextual["seed"]),
        "best_contextual_checkpoint": best_contextual["checkpoint_path"],
        "paired_local_checkpoint": paired_local["checkpoint_path"],
        "embedding_comparison": embedding,
        "report": report,
    }
    write_json(summary, Path(output_dir) / "v5_summary.json")
    return summary
