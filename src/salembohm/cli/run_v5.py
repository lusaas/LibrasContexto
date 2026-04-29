from __future__ import annotations

import argparse

from salembohm.v5 import (
    aggregate_per_gloss_seed_summaries,
    compare_embedding_runs,
    make_local_only_config,
    run_full_v5,
    write_v5_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v5 analysis bundle for SalemBohm.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    full = subparsers.add_parser("full", help="Run the full v5 bundle.")
    full.add_argument("--config", required=True)
    full.add_argument("--output-dir", required=True)
    full.add_argument("--seeds", nargs="+", type=int, required=True)
    full.add_argument("--split", choices=["train", "val", "test"], default="test")
    full.add_argument("--projection-method", choices=["auto", "umap", "tsne", "pca"], default="umap")

    local_cfg = subparsers.add_parser("make-local-config", help="Write a local_only version of a config.")
    local_cfg.add_argument("--config", required=True)
    local_cfg.add_argument("--output-path", required=True)

    per_gloss = subparsers.add_parser("aggregate-per-gloss", help="Aggregate per-gloss results across seed summaries.")
    per_gloss.add_argument("--contextual-summary", required=True)
    per_gloss.add_argument("--local-summary", required=True)
    per_gloss.add_argument("--output-dir", required=True)

    embed = subparsers.add_parser("embedding-compare", help="Compare contextual vs local embeddings.")
    embed.add_argument("--contextual-config", required=True)
    embed.add_argument("--contextual-checkpoint", required=True)
    embed.add_argument("--local-config", required=True)
    embed.add_argument("--local-checkpoint", required=True)
    embed.add_argument("--output-dir", required=True)
    embed.add_argument("--split", choices=["train", "val", "test"], default="test")
    embed.add_argument("--projection-method", choices=["auto", "umap", "tsne", "pca"], default="umap")

    report = subparsers.add_parser("write-report", help="Write a report from existing v5 artifacts.")
    report.add_argument("--output-dir", required=True)
    report.add_argument("--contextual-summary", required=True)
    report.add_argument("--local-summary", required=True)
    report.add_argument("--per-gloss-summary", required=True)
    report.add_argument("--embedding-comparison", required=True)
    report.add_argument("--seed-compare", required=True)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "full":
        summary = run_full_v5(
            args.config,
            args.output_dir,
            seeds=args.seeds,
            split=args.split,
            projection_method=args.projection_method,
        )
        report = summary["report"]
        print(f"Contextual mean F1: {report['contextual_mean_predicted_f1']:.4f}")
        print(f"Local mean F1: {report['local_mean_predicted_f1']:.4f}")
        print(f"Delta F1: {report['delta_predicted_f1']:+.4f}")
        return
    if args.command == "make-local-config":
        path = make_local_only_config(args.config, args.output_path)
        print(path)
        return
    if args.command == "aggregate-per-gloss":
        summary = aggregate_per_gloss_seed_summaries(args.contextual_summary, args.local_summary, args.output_dir)
        print(f"Rows: {len(summary['rows'])}")
        return
    if args.command == "embedding-compare":
        summary = compare_embedding_runs(
            args.contextual_config,
            args.contextual_checkpoint,
            args.local_config,
            args.local_checkpoint,
            args.output_dir,
            split=args.split,
            projection_method=args.projection_method,
        )
        print(f"Contextual silhouette mean: {summary['mean_silhouette_contextual']:.4f}")
        print(f"Local silhouette mean: {summary['mean_silhouette_local']:.4f}")
        return
    if args.command == "write-report":
        report = write_v5_report(
            args.output_dir,
            contextual_summary_path=args.contextual_summary,
            local_summary_path=args.local_summary,
            per_gloss_summary_path=args.per_gloss_summary,
            embedding_comparison_path=args.embedding_comparison,
            compare_summary_path=args.seed_compare,
        )
        print(f"Delta F1: {report['delta_predicted_f1']:+.4f}")
        return
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
