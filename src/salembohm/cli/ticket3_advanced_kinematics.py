"""Ticket 3: Advanced Kinematics experiment.

Test if advanced kinematics (jerk, distances) improves sense disambiguation.

Variants:
1. pose_advanced_kinematics (pose only + advanced features)
2. pose_hands_face_advanced (all landmarks + advanced features)
3. legacy_pose (baseline comparison - standard kinematics)
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


TICKET3_VARIANTS = [
    SweepVariant(
        name="pose_advanced_kinematics",
        overrides={
            "model.disable_pose_stream": False,
            "model.disable_hands_stream": True,
            "model.disable_face_stream": True,
            "model.use_advanced_kinematics": True,
            "model.attention_architecture": "legacy",
        },
        notes="Pose with advanced kinematics (jerk, distances)",
    ),
    SweepVariant(
        name="pose_hands_face_advanced",
        overrides={
            "model.disable_pose_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_face_stream": False,
            "model.use_advanced_kinematics": True,
            "model.attention_architecture": "legacy",
        },
        notes="All streams with advanced kinematics",
    ),
    SweepVariant(
        name="legacy_pose_kinematics",
        overrides={
            "model.disable_pose_stream": False,
            "model.disable_hands_stream": True,
            "model.disable_face_stream": True,
            "model.use_advanced_kinematics": False,
            "model.attention_architecture": "legacy",
        },
        notes="Baseline: standard pose kinematics",
    ),
]


def run_ticket3_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, TICKET3_VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Ticket 3: Advanced Kinematics")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ticket 3: Advanced Kinematics")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_ticket3_sweep(args.config, args.output_dir)

    print("\n" + "="*80)
    print("TICKET 3 RESULTS: ADVANCED KINEMATICS")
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

    # Compare advanced vs legacy
    advanced_best = max([v for v in summary["variants"] if "advanced" in v["name"] or "_face_" in v["name"] or "pose_" in v["name"]], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    legacy = next((v for v in summary["variants"] if v["name"] == "legacy_pose_kinematics"), None)

    if advanced_best and legacy:
        print("\n" + "="*80)
        print("ADVANCED KINEMATICS vs LEGACY:")
        print(f"  Best Advanced vs Legacy: pred_f1 delta = {advanced_best['predicted_test']['sense_macro_f1'] - legacy['predicted_test']['sense_macro_f1']:+.4f}")
        print(f"  Best Advanced vs Legacy: gold_f1 delta = {advanced_best['gold_test']['sense_macro_f1'] - legacy['gold_test']['sense_macro_f1']:+.4f}")