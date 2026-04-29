"""Optimized multistream ablation on CUDA with RTX 5090.

Variants:
1. rgb_only - Baseline RGB-only (96x96, 48 context, d_model=128)
2. rgb_hands - RGB + hands
3. rgb_face_hands - RGB + face + hands
4. rgb_face_hands_multistream - RGB + face + hands with multistream_target_attention
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


VARIANTS = [
    # Variant 1: RGB-only baseline
    SweepVariant(
        name="rgb_only",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": True,
            "model.disable_pose_stream": True,
        },
        notes="RGB-only baseline",
    ),
    # Variant 2: RGB + hands
    SweepVariant(
        name="rgb_hands",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
        },
        notes="RGB + hands",
    ),
    # Variant 3: RGB + face + hands
    SweepVariant(
        name="rgb_face_hands",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
        },
        notes="RGB + face + hands",
    ),
    # Variant 4: RGB + face + hands with multistream_target_attention
    SweepVariant(
        name="rgb_face_hands_multistream",
        overrides={
            "model.disable_face_stream": False,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "multistream_target_attention",
        },
        notes="RGB + face + hands + multistream attention",
    ),
]


def run_multistream_optimized_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Optimized Multistream Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimized multistream ablation")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_multistream_optimized_sweep(args.config, args.output_dir)

    print("\n" + "="*80)
    print("OPTIMIZED MULTISTREAM ABLATION RESULTS")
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

    # Compare multistream vs legacy
    multistream = next((v for v in summary["variants"] if "multistream" in v["name"]), None)
    legacy = next((v for v in summary["variants"] if v["name"] == "rgb_face_hands"), None)
    if multistream and legacy:
        delta = multistream["predicted_test"]["sense_macro_f1"] - legacy["predicted_test"]["sense_macro_f1"]
        print(f"\nMultistream vs Legacy: {delta:+.4f} (pred_f1)")

    # Compare with baseline
    baseline = next((v for v in summary["variants"] if v["name"] == "rgb_only"), None)
    best_stream = max([v for v in summary["variants"] if v["name"] != "rgb_only"],
                      key=lambda x: x["predicted_test"]["sense_macro_f1"])
    if baseline and best_stream:
        delta = best_stream["predicted_test"]["sense_macro_f1"] - baseline["predicted_test"]["sense_macro_f1"]
        print(f"Best stream vs RGB-only: {delta:+.4f} (pred_f1)")