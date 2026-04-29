from __future__ import annotations

import argparse
from pathlib import Path

from salembohm.data.manifest import (
    assign_grouped_splits,
    filter_candidates,
    flatten_sentence_annotations,
    save_manifest,
    summarize_splits,
)
from salembohm.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a token-level contextual disambiguation manifest.")
    parser.add_argument("--annotations", required=True, help="JSON/JSONL input with token rows or sentence rows.")
    parser.add_argument("--output-manifest", required=True, help="Output .jsonl manifest path.")
    parser.add_argument("--summary-path", help="Optional JSON summary path.")
    parser.add_argument("--min-frequency", type=int, default=20)
    parser.add_argument("--min-segment-frames", type=int, default=2)
    parser.add_argument("--max-occlusion", type=float, default=1.0)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--group-by",
        nargs="+",
        default=["sentence_id"],
        help="Fields that must stay in the same split to avoid leakage.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = flatten_sentence_annotations(args.annotations)
    records = filter_candidates(
        rows,
        min_frequency=args.min_frequency,
        min_segment_frames=args.min_segment_frames,
        max_occlusion=args.max_occlusion,
    )
    records = assign_grouped_splits(
        records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        group_by=tuple(args.group_by),
    )
    save_manifest(records, args.output_manifest)
    summary = summarize_splits(records)
    summary_path = Path(args.summary_path) if args.summary_path else Path(args.output_manifest).with_suffix(".summary.json")
    write_json(
        {
            "train": summary.train,
            "val": summary.val,
            "test": summary.test,
            "by_gloss": summary.by_gloss,
        },
        summary_path,
    )
    print(f"Wrote {len(records)} samples to {args.output_manifest}")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
