"""Ticket 1: Pose Kinematics + Hands combo experiment.

Test if combining pose+kinematics with hands improves over either alone.

Variants:
1. rgb_pose_kinematics (re-test baseline from previous experiment)
2. rgb_hands (re-test baseline)
3. rgb_pose_kinematics_hands (NEW COMBO)
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


TICKET1_VARIANTS = [
    SweepVariant(
        name="rgb_pose_kinematics_baseline",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": True,
            "model.disable_pose_stream": False,
            "model.attention_architecture": "legacy",
        },
        notes="Pose + kinematics (baseline re-test)",
    ),
    SweepVariant(
        name="rgb_hands_baseline",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "legacy",
        },
        notes="Hands (baseline re-test)",
    ),
    SweepVariant(
        name="rgb_pose_kinematics_hands",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": False,
            "model.attention_architecture": "legacy",
        },
        notes="Pose + kinematics + Hands (NEW COMBO)",
    ),
]


def run_ticket1_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, TICKET1_VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Ticket 1: Pose Kinematics + Hands")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ticket 1: Pose Kinematics + Hands")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_ticket1_sweep(args.config, args.output_dir)

    print("\n" + "="*80)
    print("TICKET 1 RESULTS: POSE KINEMATICS + HANDS COMBO")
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

    print("\n" + "="*80)
    print("BEST PER METRIC:")
    best_pred = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    best_gold = max(summary["variants"], key=lambda v: v["gold_test"]["sense_macro_f1"])
    print(f"  pred_f1: {best_pred['name']} = {best_pred['predicted_test']['sense_macro_f1']:.4f}")
    print(f"  gold_f1: {best_gold['name']} = {best_gold['gold_test']['sense_macro_f1']:.4f}")

    # Compare combo vs baselines
    combo = next((v for v in summary["variants"] if v["name"] == "rgb_pose_kinematics_hands"), None)
    pose_baseline = next((v for v in summary["variants"] if v["name"] == "rgb_pose_kinematics_baseline"), None)
    hands_baseline = next((v for v in summary["variants"] if v["name"] == "rgb_hands_baseline"), None)

    if combo and pose_baseline and hands_baseline:
        print("\n" + "="*80)
        print("COMBO vs BASELINES:")
        print(f"  Combo vs Pose: pred_f1 delta = {combo['predicted_test']['sense_macro_f1'] - pose_baseline['predicted_test']['sense_macro_f1']:+.4f}")
        print(f"  Combo vs Hands: pred_f1 delta = {combo['predicted_test']['sense_macro_f1'] - hands_baseline['predicted_test']['sense_macro_f1']:+.4f}")
        print(f"  Combo vs Pose: gold_f1 delta = {combo['gold_test']['sense_macro_f1'] - pose_baseline['gold_test']['sense_macro_f1']:+.4f}")
        print(f"  Combo vs Hands: gold_f1 delta = {combo['gold_test']['sense_macro_f1'] - hands_baseline['gold_test']['sense_macro_f1']:+.4f}")