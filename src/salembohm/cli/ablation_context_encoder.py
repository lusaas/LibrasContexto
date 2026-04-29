"""Context encoder ablation: BiLSTM vs Transformer + multistream attention."""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


def _context_encoder_variants() -> list[SweepVariant]:
    """Variants for context encoder comparison."""
    variants = [
        SweepVariant(
            name="bilstm_legacy",
            overrides={
                "model.context_encoder": "bilstm",
                "model.attention_architecture": "legacy",
            },
            notes="BiLSTM with legacy attention",
        ),
        SweepVariant(
            name="transformer_multistream",
            overrides={
                "model.context_encoder": "transformer",
                "model.attention_architecture": "multistream_target_attention",
            },
            notes="Transformer with multistream target attention",
        ),
        SweepVariant(
            name="transformer_legacy",
            overrides={
                "model.context_encoder": "transformer",
                "model.attention_architecture": "legacy",
            },
            notes="Transformer with legacy attention",
        ),
    ]
    return variants


def run_context_encoder_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _context_encoder_variants()
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="Context Encoder Sweep")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Context encoder ablation")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_context_encoder_sweep(args.config, args.output_dir)

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nBest: {best['name']} = {best['predicted_test']['sense_macro_f1']:.4f} (predicted test F1)")
    print(f"       {best['predicted_test']['sense_accuracy']:.4f} (predicted test acc)")
    print(f"       {best['gold_test']['sense_macro_f1']:.4f} (gold test F1)")
    print("\nAll variants:")
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:30s}  pred_f1={v['predicted_test']['sense_macro_f1']:.4f}  "
              f"pred_acc={v['predicted_test']['sense_accuracy']:.4f}  gold_f1={v['gold_test']['sense_macro_f1']:.4f}")