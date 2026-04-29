"""Ticket 2: Face CNN Encoder experiment.

Test if FaceFrameEncoder captures facial expressions better than LandmarkStreamEncoder.

Variants:
1. rgb_face_cnn (FaceFrameEncoder)
2. rgb_face_hands_cnn (Face CNN + Hands)
3. rgb_face_hands_legacy (comparison - LandmarkStreamEncoder)
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


TICKET2_VARIANTS = [
    SweepVariant(
        name="rgb_face_cnn",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": True,
            "model.disable_pose_stream": True,
            "model.use_face_cnn_encoder": True,
            "model.attention_architecture": "legacy",
        },
        notes="Face CNN encoder alone",
    ),
    SweepVariant(
        name="rgb_face_hands_cnn",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.use_face_cnn_encoder": True,
            "model.attention_architecture": "legacy",
        },
        notes="Face CNN + Hands",
    ),
    SweepVariant(
        name="rgb_face_hands_legacy",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.use_face_cnn_encoder": False,
            "model.attention_architecture": "legacy",
        },
        notes="Face + Hands (legacy LandmarkStreamEncoder)",
    ),
]


def run_ticket2_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, TICKET2_VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Ticket 2: Face CNN Encoder")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ticket 2: Face CNN Encoder")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_ticket2_sweep(args.config, args.output_dir)

    print("\n" + "="*80)
    print("TICKET 2 RESULTS: FACE CNN ENCODER")
    print("="*80)

    print("\nAll variants (sorted by pred_f1):")
    print(f"{'Name':30s}  {'pred_f1':>8s}  {'pred_acc':>9s}  {'gold_f1':>8s}")
    print("-" * 60)
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:30s}  {v['predicted_test']['sense_macro_f1']:8.4f}  "
              f"{v['predicted_test']['sense_accuracy']:9.4f}  {v['gold_test']['sense_macro_f1']:8.4f}")

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nOVERALL BEST: {best['name']}")
    print(f"  pred_f1={best['predicted_test']['sense_macro_f1']:.4f}  pred_acc={best['predicted_test']['sense_accuracy']:.4f}")
    print(f"  gold_f1={best['gold_test']['sense_macro_f1']:.4f}")

    print("\n" + "="*80)
    print("BEST PER METRIC:")
    best_pred = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    best_gold = max(summary["variants"], key=lambda v: v["gold_test"]["sense_macro_f1"])
    print(f"  pred_f1: {best_pred['name']} = {best_pred['predicted_test']['sense_macro_f1']:.4f}")
    print(f"  gold_f1: {best_gold['name']} = {best_gold['gold_test']['sense_macro_f1']:.4f}")

    # Compare CNN vs Legacy
    cnn_best = max([v for v in summary["variants"] if "cnn" in v["name"]], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    legacy = next((v for v in summary["variants"] if v["name"] == "rgb_face_hands_legacy"), None)

    if cnn_best and legacy:
        print("\n" + "="*80)
        print("CNN ENCODER vs LEGACY:")
        print(f"  Best CNN vs Legacy: pred_f1 delta = {cnn_best['predicted_test']['sense_macro_f1'] - legacy['predicted_test']['sense_macro_f1']:+.4f}")
        print(f"  Best CNN vs Legacy: gold_f1 delta = {cnn_best['gold_test']['sense_macro_f1'] - legacy['gold_test']['sense_macro_f1']:+.4f}")