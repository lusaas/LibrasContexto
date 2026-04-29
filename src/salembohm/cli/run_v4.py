from __future__ import annotations

import argparse
from pathlib import Path

from salembohm.v4 import (
    build_standard_transform_suite,
    calibration_report,
    collect_embeddings,
    compare_seed_summaries,
    confusion_analysis,
    evaluate_transform_suite,
    gold_conditioning_gap_report,
    per_gloss_study,
    run_context_baseline_suite,
    run_context_curve,
    run_learning_curve,
    run_left_right_sweep,
    run_seed_sweep,
    run_target_mask_suite,
    write_variant_comparison_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v4 sweeps and analysis for SalemBohm.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    context_curve = subparsers.add_parser("context-curve", help="Train the context-radius sweep.")
    context_curve.add_argument("--config", required=True)
    context_curve.add_argument("--output-dir", required=True)
    context_curve.add_argument("--manifest-3s")
    context_curve.add_argument("--manifest-sentence")

    left_right = subparsers.add_parser("left-right-sweep", help="Train the asymmetric context sweep.")
    left_right.add_argument("--config", required=True)
    left_right.add_argument("--output-dir", required=True)

    baselines = subparsers.add_parser("context-baselines", help="Train local/context/context+target baselines.")
    baselines.add_argument("--config", required=True)
    baselines.add_argument("--output-dir", required=True)

    target_mask = subparsers.add_parser("target-mask", help="Train target-mask ablation.")
    target_mask.add_argument("--config", required=True)
    target_mask.add_argument("--output-dir", required=True)

    learning = subparsers.add_parser("learning-curve", help="Train learning-curve sweep.")
    learning.add_argument("--config", required=True)
    learning.add_argument("--output-dir", required=True)
    learning.add_argument("--manifests-dir", required=True)
    learning.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 0.75, 1.0])
    learning.add_argument(
        "--baseline-mode",
        choices=["target_context", "local_only", "context_only", "left_context_only", "right_context_only"],
    )

    transforms = subparsers.add_parser("transform-suite", help="Evaluate robustness and counterfactual transforms.")
    transforms.add_argument("--config", required=True)
    transforms.add_argument("--checkpoint", required=True)
    transforms.add_argument("--output-dir", required=True)
    transforms.add_argument("--split", choices=["train", "val", "test"], default="test")
    transforms.add_argument("--gold", action="store_true")

    per_gloss = subparsers.add_parser("per-gloss", help="Compare local vs contextual per-gloss.")
    per_gloss.add_argument("--contextual-metrics", required=True)
    per_gloss.add_argument("--local-metrics", required=True)
    per_gloss.add_argument("--output-dir", required=True)

    confusion = subparsers.add_parser("confusion", help="Write per-gloss confusion analysis.")
    confusion.add_argument("--metrics", required=True)
    confusion.add_argument("--output-dir", required=True)

    calibration = subparsers.add_parser("calibration", help="Write calibration report and reliability diagram.")
    calibration.add_argument("--metrics", required=True)
    calibration.add_argument("--output-dir", required=True)
    calibration.add_argument("--bins", type=int, default=10)

    embeddings = subparsers.add_parser("embeddings", help="Dump embeddings and projection plots.")
    embeddings.add_argument("--config", required=True)
    embeddings.add_argument("--checkpoint", required=True)
    embeddings.add_argument("--output-dir", required=True)
    embeddings.add_argument("--split", choices=["train", "val", "test"], default="test")
    embeddings.add_argument("--gold", action="store_true")
    embeddings.add_argument("--projection-method", choices=["auto", "umap", "tsne", "pca"], default="auto")

    seed_sweep = subparsers.add_parser("seed-sweep", help="Train repeated runs with different seeds.")
    seed_sweep.add_argument("--config", required=True)
    seed_sweep.add_argument("--output-dir", required=True)
    seed_sweep.add_argument("--seeds", nargs="+", type=int, required=True)
    seed_sweep.add_argument(
        "--baseline-mode",
        choices=["target_context", "local_only", "context_only", "left_context_only", "right_context_only"],
    )

    compare = subparsers.add_parser("compare-seeds", help="Compare contextual and local seed sweeps.")
    compare.add_argument("--contextual-summary", required=True)
    compare.add_argument("--local-summary", required=True)
    compare.add_argument("--output-path", required=True)

    delta = subparsers.add_parser("delta-report", help="Compare all variants in a sweep to a baseline variant.")
    delta.add_argument("--summary", required=True)
    delta.add_argument("--baseline-name", required=True)
    delta.add_argument("--output-path", required=True)

    gold_gap = subparsers.add_parser("gold-gap", help="Compare predicted-gloss and gold-gloss metrics.")
    gold_gap.add_argument("--predicted-metrics", required=True)
    gold_gap.add_argument("--gold-metrics", required=True)
    gold_gap.add_argument("--output-path", required=True)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "context-curve":
        summary = run_context_curve(
            args.config,
            args.output_dir,
            manifest_3s=args.manifest_3s,
            manifest_sentence=args.manifest_sentence,
        )
        print(f"Best predicted test F1: {max(row['predicted_test']['sense_macro_f1'] for row in summary['variants']):.4f}")
        return
    if args.command == "left-right-sweep":
        summary = run_left_right_sweep(args.config, args.output_dir)
        print(f"Best predicted test F1: {max(row['predicted_test']['sense_macro_f1'] for row in summary['variants']):.4f}")
        return
    if args.command == "context-baselines":
        summary = run_context_baseline_suite(args.config, args.output_dir)
        print(f"Best predicted test F1: {max(row['predicted_test']['sense_macro_f1'] for row in summary['variants']):.4f}")
        return
    if args.command == "target-mask":
        summary = run_target_mask_suite(args.config, args.output_dir)
        print(f"Best predicted test F1: {max(row['predicted_test']['sense_macro_f1'] for row in summary['variants']):.4f}")
        return
    if args.command == "learning-curve":
        overrides = {"model.baseline_mode": args.baseline_mode} if args.baseline_mode else None
        summary = run_learning_curve(
            args.config,
            args.output_dir,
            fractions=args.fractions,
            manifests_root=args.manifests_dir,
            extra_overrides=overrides,
        )
        print(f"Best predicted test F1: {max(row['predicted_test']['sense_macro_f1'] for row in summary['variants']):.4f}")
        return
    if args.command == "transform-suite":
        suite = evaluate_transform_suite(
            args.config,
            args.checkpoint,
            args.output_dir,
            build_standard_transform_suite(),
            split=args.split,
            use_gold=args.gold,
        )
        best = max(suite.items(), key=lambda item: item[1]["sense_macro_f1"])
        print(f"Best transform: {best[0]} ({best[1]['sense_macro_f1']:.4f})")
        return
    if args.command == "per-gloss":
        summary = per_gloss_study(args.contextual_metrics, args.local_metrics, args.output_dir)
        print(f"Rows: {len(summary['rows'])}")
        return
    if args.command == "confusion":
        summary = confusion_analysis(args.metrics, args.output_dir)
        print(f"Rows: {len(summary['rows'])}")
        return
    if args.command == "calibration":
        summary = calibration_report(args.metrics, args.output_dir, bins=args.bins)
        print(f"ECE: {summary['ece']:.4f}")
        return
    if args.command == "embeddings":
        summary = collect_embeddings(
            args.config,
            args.checkpoint,
            args.output_dir,
            split=args.split,
            use_gold=args.gold,
            projection_method=args.projection_method,
        )
        print(f"Samples: {summary['num_samples']}")
        return
    if args.command == "seed-sweep":
        overrides = {"model.baseline_mode": args.baseline_mode} if args.baseline_mode else None
        summary = run_seed_sweep(args.config, args.output_dir, args.seeds, overrides=overrides)
        print(f"Mean predicted test F1: {summary['aggregate']['predicted_test.sense_macro_f1']['mean']:.4f}")
        return
    if args.command == "compare-seeds":
        summary = compare_seed_summaries(args.contextual_summary, args.local_summary, args.output_path)
        print(f"Contextual delta F1: {summary['aggregate_deltas']['predicted_test.sense_macro_f1.delta']['mean']:.4f}")
        return
    if args.command == "delta-report":
        summary = write_variant_comparison_report(args.summary, args.output_path, baseline_name=args.baseline_name)
        print(f"Compared against: {summary['baseline']['name']}")
        return
    if args.command == "gold-gap":
        summary = gold_conditioning_gap_report(args.predicted_metrics, args.gold_metrics, args.output_path)
        print(f"Gold minus predicted F1: {summary['delta_gold_minus_predicted']['sense_macro_f1']:.4f}")
        return
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
