"""Context window ablation: sweep left/right context frames."""
from __future__ import annotations

import copy
from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


def _context_window_variants(base_config: ExperimentConfig) -> list[SweepVariant]:
    """Variants for context window size ablation.

    Baseline: 24 frames each side (~1.9s at 12.5 fps)
    Test:     48 frames each side (~3.8s at 12.5 fps)
              96 frames each side (~7.7s at 12.5 fps)
    """
    fps = base_config.data.target_fps
    variants = []

    for context_frames in [24, 48, 96]:
        variants.append(
            SweepVariant(
                name=f"context_{context_frames}",
                overrides={
                    "data.context_mode": "window",
                    "data.left_context": context_frames,
                    "data.right_context": context_frames,
                    "data.max_frames": context_frames * 2 + 32,
                },
                notes=f"{context_frames} frames (~{context_frames/fps:.1f}s) each side",
            )
        )

    return variants


def run_context_window_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _context_window_variants(base_config)
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="Context Window Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Context window ablation")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_context_window_sweep(args.config, args.output_dir)

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nBest: {best['name']} = {best['predicted_test']['sense_macro_f1']:.4f} (predicted test F1)")
    print(f"       {best['predicted_test']['sense_accuracy']:.4f} (predicted test acc)")
    print(f"       {best['gold_test']['sense_macro_f1']:.4f} (gold test F1)")
    print("\nAll variants:")
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:20s}  pred_f1={v['predicted_test']['sense_macro_f1']:.4f}  "
              f"pred_acc={v['predicted_test']['sense_accuracy']:.4f}  gold_f1={v['gold_test']['sense_macro_f1']:.4f}")