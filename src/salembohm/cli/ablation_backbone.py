"""ResNet backbone ablation: sweep resnet18, resnet34, resnet50."""
from __future__ import annotations

import copy
from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


def _backbone_variants(base_config: ExperimentConfig) -> list[SweepVariant]:
    """Variants for backbone ablation.

    Tests: small_cnn, resnet18, resnet34, resnet50
    """
    variants = []

    for backbone in ["small_cnn", "resnet18", "resnet34", "resnet50"]:
        pretrained = backbone != "small_cnn"
        freeze = backbone != "small_cnn"
        unfreeze = backbone != "small_cnn"
        overrides = {
            "model.rgb_backbone": backbone,
            "model.rgb_pretrained": pretrained,
            "model.rgb_freeze_backbone": freeze,
            "model.rgb_unfreeze_last_block": unfreeze,
        }
        notes = f"{backbone}" + (" (pretrained)" if pretrained else " (from scratch)")
        variants.append(
            SweepVariant(
                name=f"backbone_{backbone}",
                overrides=overrides,
                notes=notes,
            )
        )

    return variants


def run_backbone_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _backbone_variants(base_config)
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="ResNet Backbone Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ResNet backbone ablation")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_backbone_sweep(args.config, args.output_dir)

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nBest: {best['name']} = {best['predicted_test']['sense_macro_f1']:.4f} (predicted test F1)")
    print(f"       {best['predicted_test']['sense_accuracy']:.4f} (predicted test acc)")
    print(f"       {best['gold_test']['sense_macro_f1']:.4f} (gold test F1)")
    print("\nAll variants:")
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:20s}  notes={v.get('notes',''):30s}  pred_f1={v['predicted_test']['sense_macro_f1']:.4f}  "
              f"pred_acc={v['predicted_test']['sense_accuracy']:.4f}  gold_f1={v['gold_test']['sense_macro_f1']:.4f}")