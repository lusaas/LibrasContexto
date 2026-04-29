"""Face encoder experiment.

Test face with different approaches:
1. Face alone (baseline with LandmarkStreamEncoder)
2. Face + hands combined (legacy attention)
3. Face + hands with multistream attention

Face has 4302 features - very high dimensional.
We test if different architectures help extract better representations.
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


FACE_VARIANTS = [
    SweepVariant(
        name="rgb_face_only",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": True,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + face only (baseline)",
    ),
    SweepVariant(
        name="rgb_face_hands_legacy",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + face + hands (legacy)",
    ),
    SweepVariant(
        name="rgb_face_hands_multistream",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "multistream_target_attention",
        },
        notes="RGB + face + hands (multistream)",
    ),
]


def run_face_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, FACE_VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Face Ablation Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Face encoder experiment")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_face_sweep(args.config, args.output_dir)

    print("\n" + "="*70)
    print("FACE ENCODER EXPERIMENT RESULTS")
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