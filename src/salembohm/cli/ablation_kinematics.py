"""Kinematics optimization experiment.

Test if adding pose with kinematics improves over hands alone.
Variants:
1. rgb_hands (baseline) - best from previous experiments
2. rgb_hands_pose - RGB + hands + pose (with kinematics)
3. rgb_pose_kinematics - RGB + pose with kinematics only
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


KINEMATICS_VARIANTS = [
    SweepVariant(
        name="rgb_hands_baseline",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + hands (baseline)",
    ),
    SweepVariant(
        name="rgb_hands_pose_kinematics",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": False,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + hands + pose (kinematics)",
    ),
    SweepVariant(
        name="rgb_pose_kinematics",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": True,
            "model.disable_pose_stream": False,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + pose (kinematics only)",
    ),
]


def run_kinematics_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, KINEMATICS_VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Kinematics Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Kinematics optimization experiment")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_kinematics_sweep(args.config, args.output_dir)

    print("\n" + "="*70)
    print("KINEMATICS EXPERIMENT RESULTS")
    print("="*70)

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

    print("\n" + "="*70)
    print("BEST PER METRIC:")
    best_pred = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    best_gold = max(summary["variants"], key=lambda v: v["gold_test"]["sense_macro_f1"])
    print(f"  pred_f1: {best_pred['name']} = {best_pred['predicted_test']['sense_macro_f1']:.4f}")
    print(f"  gold_f1: {best_gold['name']} = {best_gold['gold_test']['sense_macro_f1']:.4f}")