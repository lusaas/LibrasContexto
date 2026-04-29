"""Cross-Stream Attention experiment.

Allow streams to attend to each other instead of simple addition.
This addresses the architectural limitation where streams were just summed.
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


CROSS_STREAM_VARIANTS = [
    SweepVariant(
        name="cross_rgb_face_hands",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.use_face_cnn_encoder": True,
            "model.use_cross_stream_attention": True,
            "model.cross_stream_num_layers": 2,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + Face + Hands with Cross-Stream Attention",
    ),
    SweepVariant(
        name="cross_rgb_face_hands_3layers",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.use_face_cnn_encoder": True,
            "model.use_cross_stream_attention": True,
            "model.cross_stream_num_layers": 3,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + Face + Hands with 3-layer Cross-Stream Attention",
    ),
    SweepVariant(
        name="cross_rgb_face_only",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": True,
            "model.disable_pose_stream": True,
            "model.use_face_cnn_encoder": True,
            "model.use_cross_stream_attention": True,
            "model.cross_stream_num_layers": 2,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + Face only with Cross-Stream Attention",
    ),
    SweepVariant(
        name="baseline_face_cnn_no_cross",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.use_face_cnn_encoder": True,
            "model.use_cross_stream_attention": False,
            "model.attention_architecture": "legacy",
        },
        notes="Baseline: Face CNN without cross-stream (Ticket 2 best)",
    ),
]


def run_cross_stream_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, CROSS_STREAM_VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Cross-Stream Attention")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Cross-Stream Attention Experiment")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_cross_stream_sweep(args.config, args.output_dir)

    print("\n" + "="*80)
    print("CROSS-STREAM ATTENTION RESULTS")
    print("="*80)

    print("\nAll variants (sorted by pred_f1):")
    print(f"{'Name':35s}  {'pred_f1':>8s}  {'pred_acc':>9s}  {'gold_f1':>8s}")
    print("-" * 65)
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:35s}  {v['predicted_test']['sense_macro_f1']:8.4f}  "
              f"{v['predicted_test']['sense_accuracy']:9.4f}  {v['gold_test']['sense_macro_f1']:8.4f}")

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nOVERALL BEST: {best['name']}")
    print(f"  pred_f1={best['predicted_test']['sense_macro_f1']:.4f}  pred_acc={best['predicted_test']['sense_accuracy']:.4f}")
    print(f"  gold_f1={best['gold_test']['sense_macro_f1']:.4f}")

    baseline = next((v for v in summary["variants"] if v["name"] == "baseline_face_cnn_no_cross"), None)
    cross_best = max([v for v in summary["variants"] if "cross_" in v["name"]], key=lambda v: v["predicted_test"]["sense_macro_f1"])

    if baseline and cross_best:
        print("\n" + "="*80)
        print("CROSS-STREAM ATTENTION vs BASELINE (Ticket 2 best):")
        print(f"  Best Cross-Stream vs Baseline: pred_f1 delta = {cross_best['predicted_test']['sense_macro_f1'] - baseline['predicted_test']['sense_macro_f1']:+.4f}")
        print(f"  Best Cross-Stream vs Baseline: gold_f1 delta = {cross_best['gold_test']['sense_macro_f1'] - baseline['gold_test']['sense_macro_f1']:+.4f}")

    print("\n" + "="*80)
    print("BEST PER METRIC:")
    best_pred = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    best_gold = max(summary["variants"], key=lambda v: v["gold_test"]["sense_macro_f1"])
    print(f"  pred_f1: {best_pred['name']} = {best_pred['predicted_test']['sense_macro_f1']:.4f}")
    print(f"  gold_f1: {best_gold['name']} = {best_gold['gold_test']['sense_macro_f1']:.4f}")