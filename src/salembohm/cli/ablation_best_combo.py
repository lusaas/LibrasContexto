"""Combined best settings experiment with fair comparison.

Best settings from all experiments:
- 96x96 frame size
- 48 context frames
- ResNet18 pretrained backbone
- hands stream
- multistream_target_attention architecture
- d_model=128

Comparison variants:
1. rgb_only (baseline) - same dataset, no streams
2. rgb_hands_legacy - hands with legacy attention
3. rgb_hands_multistream - hands with multistream attention (BEST COMBO)
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


BEST_COMBO_VARIANTS = [
    SweepVariant(
        name="rgb_only_baseline",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": True,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "legacy",
        },
        notes="RGB-only baseline",
    ),
    SweepVariant(
        name="rgb_hands_legacy",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "legacy",
        },
        notes="RGB + hands (legacy attention)",
    ),
    SweepVariant(
        name="rgb_hands_multistream",
        overrides={
            "model.disable_face_stream": True,
            "model.disable_hands_stream": False,
            "model.disable_pose_stream": True,
            "model.attention_architecture": "multistream_target_attention",
        },
        notes="RGB + hands (multistream attention) - BEST COMBO",
    ),
]


def run_best_combo_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    summary = run_variant_sweep(base_config_path, BEST_COMBO_VARIANTS, output_root)
    render_metric_curve(summary, output_root, title="Best Combo Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Best combo comparison")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_best_combo_sweep(args.config, args.output_dir)

    print("\n" + "="*80)
    print("BEST COMBO COMPARISON RESULTS")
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

    # Calculate deltas
    results = {v["name"]: v for v in summary["variants"]}
    if "rgb_only_baseline" in results and "rgb_hands_multistream" in results:
        delta_pred = results["rgb_hands_multistream"]["predicted_test"]["sense_macro_f1"] - results["rgb_only_baseline"]["predicted_test"]["sense_macro_f1"]
        delta_gold = results["rgb_hands_multistream"]["gold_test"]["sense_macro_f1"] - results["rgb_only_baseline"]["gold_test"]["sense_macro_f1"]
        print(f"\nrgb_hands_multistream vs rgb_only_baseline:")
        print(f"  pred_f1 delta: {delta_pred:+.4f}")
        print(f"  gold_f1 delta: {delta_gold:+.4f}")