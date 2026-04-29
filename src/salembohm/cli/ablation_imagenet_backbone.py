"""ImageNet pretrained backbone ablation.

Tests various ImageNet pretrained backbones vs from-scratch baselines.
Compares: resnet18, resnet50, efficientnet_b0, efficientnet_b2, mobilenet_v3_small
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


def _imagenet_backbone_variants() -> list[SweepVariant]:
    """Variants for ImageNet pretrained backbone ablation."""
    variants = []

    backbones = [
        ("resnet18", "ResNet18 (ImageNet)"),
        ("resnet50", "ResNet50 (ImageNet)"),
        ("efficientnet_b0", "EfficientNet-B0 (ImageNet)"),
        ("efficientnet_b2", "EfficientNet-B2 (ImageNet)"),
        ("mobilenet_v3_small", "MobileNetV3-Small (ImageNet)"),
        ("densenet121", "DenseNet121 (ImageNet)"),
        ("densenet169", "DenseNet169 (ImageNet)"),
        ("densenet201", "DenseNet201 (ImageNet)"),
    ]

    for backbone, notes in backbones:
        variants.append(
            SweepVariant(
                name=f"imgnet_{backbone}",
                overrides={
                    "model.rgb_backbone": backbone,
                    "model.rgb_pretrained": True,
                    "model.rgb_freeze_backbone": True,
                    "model.rgb_unfreeze_last_block": True,
                },
                notes=notes,
            )
        )

    return variants


def run_imagenet_backbone_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _imagenet_backbone_variants()
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="ImageNet Pretrained Backbone Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ImageNet pretrained backbone ablation")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_imagenet_backbone_sweep(args.config, args.output_dir)

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nBest: {best['name']} = {best['predicted_test']['sense_macro_f1']:.4f} (predicted test F1)")
    print(f"       {best['predicted_test']['sense_accuracy']:.4f} (predicted test acc)")
    print(f"       {best['gold_test']['sense_macro_f1']:.4f} (gold test F1)")
    print("\nAll variants:")
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:30s}  pred_f1={v['predicted_test']['sense_macro_f1']:.4f}  "
              f"pred_acc={v['predicted_test']['sense_accuracy']:.4f}  gold_f1={v['gold_test']['sense_macro_f1']:.4f}")