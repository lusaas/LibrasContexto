from __future__ import annotations

import argparse
from pathlib import Path

from salembohm.data.manifest import save_manifest
from salembohm.data.phoenix import collect_phoenix_isolated_csvs, load_sense_map, parse_phoenix_isolated_csv
from salembohm.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import RWTH-PHOENIX-Weather 2014T isolated annotations into a token manifest.")
    parser.add_argument("--dataset-root", required=True, help="Root directory containing PHOENIX extracted files.")
    parser.add_argument("--output-manifest", required=True, help="Output token-level manifest (.jsonl).")
    parser.add_argument("--video-root", help="Optional base directory for AVI paths. Defaults to each CSV directory.")
    parser.add_argument("--default-split", default="train")
    parser.add_argument("--sense-map", help="Optional text file with KEY=SENSE lines, keyed by sample_id or gloss.")
    parser.add_argument("--summary-path", help="Optional JSON summary path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_files = collect_phoenix_isolated_csvs(args.dataset_root)
    if not csv_files:
        raise SystemExit(f"No *.isolated.csv files found under {args.dataset_root}")

    sense_map = load_sense_map(args.sense_map)
    manifest = []
    probe_cache: dict[str, dict[str, float | int]] = {}
    for csv_path in csv_files:
        manifest.extend(
            parse_phoenix_isolated_csv(
                csv_path,
                video_root=args.video_root,
                default_split=args.default_split,
                sense_map=sense_map,
                probe_cache=probe_cache,
            )
        )

    save_manifest(manifest, args.output_manifest)
    summary = {
        "samples": len(manifest),
        "csv_files": len(csv_files),
        "videos": len(probe_cache),
        "glosses": len({row.target_gloss for row in manifest}),
        "senses": len({row.sense_label for row in manifest}),
    }
    if args.summary_path:
        write_json(summary, args.summary_path)
    print(f"Wrote {len(manifest)} PHOENIX token samples to {args.output_manifest}")
    print(summary)


if __name__ == "__main__":
    main()
