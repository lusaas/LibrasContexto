"""Multistream ablation: stream combinations with best architecture.

Tests 6 stream combinations with legacy+bilstm:
- RGB only (baseline)
- RGB + face
- RGB + hands
- RGB + pose
- RGB + face + hands
- RGB + face + hands + pose (all)
"""
from __future__ import annotations

from pathlib import Path

from salembohm.config import ExperimentConfig
from salembohm.v4 import SweepVariant, run_variant_sweep, render_metric_curve


STREAM_CONFIGS = [
    ("rgb_only", {"model.disable_face_stream": True, "model.disable_hands_stream": True, "model.disable_pose_stream": True}),
    ("rgb_face", {"model.disable_face_stream": False, "model.disable_hands_stream": True, "model.disable_pose_stream": True}),
    ("rgb_hands", {"model.disable_face_stream": True, "model.disable_hands_stream": False, "model.disable_pose_stream": True}),
    ("rgb_pose", {"model.disable_face_stream": True, "model.disable_hands_stream": True, "model.disable_pose_stream": False}),
    ("rgb_face_hands", {"model.disable_face_stream": False, "model.disable_hands_stream": False, "model.disable_pose_stream": True}),
    ("rgb_all", {"model.disable_face_stream": False, "model.disable_hands_stream": False, "model.disable_pose_stream": False}),
]


def _stream_variants() -> list[SweepVariant]:
    """Generate stream variants with best architecture (legacy+bilstm)."""
    base_overrides = {"model.context_encoder": "bilstm", "model.attention_architecture": "legacy"}
    variants = []
    for stream_name, stream_overrides in STREAM_CONFIGS:
        name = f"{stream_name}_legacy_bilstm"
        overrides = {**stream_overrides, **base_overrides}
        variants.append(SweepVariant(name=name, overrides=overrides, notes=f"{stream_name} + legacy_bilstm"))
    return variants


def run_multistream_stream_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
) -> dict:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _stream_variants()
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="Multistream - Stream Ablation")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multistream stream ablation")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    summary = run_multistream_stream_sweep(args.config, args.output_dir)

    print("\n" + "="*80)
    print("MULTISTREAM STREAM ABLATION RESULTS")
    print("="*80)

    print("\nStream configurations (all with legacy_bilstm):")
    stream_vars = [v for v in summary["variants"]]
    for v in sorted(stream_vars, key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        stream_name = v["name"].replace("_legacy_bilstm", "")
        print(f"  {stream_name:20s}: pred_f1={v['predicted_test']['sense_macro_f1']:.4f}  "
              f"pred_acc={v['predicted_test']['sense_accuracy']:.4f}  gold_f1={v['gold_test']['sense_macro_f1']:.4f}")

    best = max(summary["variants"], key=lambda v: v["predicted_test"]["sense_macro_f1"])
    print(f"\nOVERALL BEST: {best['name'].replace('_legacy_bilstm', '')}")
    print(f"  pred_f1={best['predicted_test']['sense_macro_f1']:.4f}  pred_acc={best['predicted_test']['sense_accuracy']:.4f}")
    print(f"  gold_f1={best['gold_test']['sense_macro_f1']:.4f}")

    print("\nAll variants (sorted by pred_f1):")
    print(f"{'Name':25s}  {'pred_f1':>8s}  {'pred_acc':>9s}  {'gold_f1':>8s}")
    print("-" * 55)
    for v in sorted(summary["variants"], key=lambda x: x["predicted_test"]["sense_macro_f1"], reverse=True):
        print(f"  {v['name']:25s}  {v['predicted_test']['sense_macro_f1']:8.4f}  "
              f"{v['predicted_test']['sense_accuracy']:9.4f}  {v['gold_test']['sense_macro_f1']:8.4f}")