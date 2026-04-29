"""Frame resolution ablation: test higher resolutions."""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


def _frame_size_variants() -> list[SweepVariant]:
    """Variants for frame size ablation - only test higher resolutions."""
    variants = []

    for frame_size in [128, 224]:
        variants.append(
            SweepVariant(
                name=f"frame_size_{frame_size}",
                overrides={
                    "data.frame_size": frame_size,
                    "model.rgb_backbone": "resnet18",
                    "model.rgb_pretrained": True,
                    "model.rgb_freeze_backbone": True,
                    "model.rgb_unfreeze_last_block": True,
                },
                notes=f"frame_size={frame_size}x{frame_size}",
            )
        )

    return variants


def run_frame_size_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _frame_size_variants()
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="Frame Size Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Frame resolution ablation")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_frame_size_sweep(args.config, args.output_dir)

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nBest: {best['name']} = {best['predicted_test']['sense_macro_f1']:.4f} (predicted test F1)")
    print(f"       {best['predicted_test']['sense_accuracy']:.4f} (predicted test acc)")
    print(f"       {best['gold_test']['sense_macro_f1']:.4f} (gold test F1)")
    print("\nAll variants:")
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:20s}  pred_f1={v['predicted_test']['sense_macro_f1']:.4f}  "
              f"pred_acc={v['predicted_test']['sense_accuracy']:.4f}  gold_f1={v['gold_test']['sense_macro_f1']:.4f}")