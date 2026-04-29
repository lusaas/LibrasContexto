from __future__ import annotations

import argparse
from pathlib import Path

from salembohm.data.manifest import load_manifest, save_manifest
from salembohm.data.sense_induction import apply_induced_senses, induce_binary_contextual_senses
from salembohm.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Induce binary contextual sense labels for ambiguous RWTH-PHOENIX-Weather 2014T glosses."
    )
    parser.add_argument("--manifest", required=True, help="Input token-level PHOENIX manifest (.jsonl).")
    parser.add_argument("--output-manifest", required=True, help="Output derived manifest restricted to selected ambiguous glosses.")
    parser.add_argument("--summary-path", help="Optional JSON audit report path.")
    parser.add_argument("--sense-map-path", help="Optional KEY=SENSE output path keyed by sample_id.")
    parser.add_argument("--include-gloss", action="append", default=[], help="Restrict induction to the given gloss. Repeatable.")
    parser.add_argument("--exclude-gloss", action="append", default=[], help="Exclude a gloss from induction. Repeatable.")
    parser.add_argument("--min-occurrences", type=int, default=80)
    parser.add_argument("--min-cluster-size", type=int, default=20)
    parser.add_argument("--min-train-count", type=int, default=8)
    parser.add_argument("--min-val-count", type=int, default=2)
    parser.add_argument("--min-test-count", type=int, default=2)
    parser.add_argument("--silhouette-threshold", type=float, default=0.04)
    parser.add_argument("--gloss-window", type=int, default=2, help="Number of neighboring glosses to include on each side.")
    parser.add_argument("--max-glosses", type=int, help="Keep only the top-N accepted glosses by cluster quality.")
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_manifest(args.manifest)
    candidates = induce_binary_contextual_senses(
        records,
        include_glosses=set(args.include_gloss) if args.include_gloss else None,
        exclude_glosses=set(args.exclude_gloss),
        min_occurrences=args.min_occurrences,
        min_cluster_size=args.min_cluster_size,
        min_train_count=args.min_train_count,
        min_val_count=args.min_val_count,
        min_test_count=args.min_test_count,
        silhouette_threshold=args.silhouette_threshold,
        gloss_window=args.gloss_window,
        max_glosses=args.max_glosses,
        seed=args.seed,
    )
    derived, sense_map = apply_induced_senses(records, candidates)
    save_manifest(derived, args.output_manifest)

    summary_path = Path(args.summary_path) if args.summary_path else Path(args.output_manifest).with_suffix(".summary.json")
    summary = {
        "input_samples": len(records),
        "output_samples": len(derived),
        "accepted_glosses": [candidate.gloss for candidate in candidates if candidate.accepted],
        "accepted_count": sum(candidate.accepted for candidate in candidates),
        "candidate_audit": [candidate.to_summary_dict() for candidate in candidates],
    }
    write_json(summary, summary_path)

    sense_map_path = Path(args.sense_map_path) if args.sense_map_path else Path(args.output_manifest).with_suffix(".sense_map.txt")
    with sense_map_path.open("w", encoding="utf-8") as handle:
        for sample_id, sense_label in sorted(sense_map.items()):
            handle.write(f"{sample_id}={sense_label}\n")

    print(f"Wrote {len(derived)} induced-sense PHOENIX samples to {args.output_manifest}")
    print(f"Accepted glosses: {summary['accepted_glosses']}")


if __name__ == "__main__":
    main()
