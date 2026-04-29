from __future__ import annotations

import argparse
from pathlib import Path

from salembohm.data.manifest import save_manifest
from salembohm.data.phoenix import load_sense_map, parse_phoenix2014t_alignment_bundle
from salembohm.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a token-level manifest from RWTH-PHOENIX-Weather 2014T corpus CSVs and frame alignments.")
    parser.add_argument("--dataset-root", required=True, help="Root extraction directory of phoenix-2014-T.v3.tar.gz.")
    parser.add_argument("--alignments-root", required=True, help="Directory extracted from phoenix2014T-multi-stream-alignments.tar.gz.")
    parser.add_argument("--output-manifest", required=True, help="Output .jsonl path.")
    parser.add_argument("--sense-map", help="Optional KEY=SENSE mapping keyed by sample_id or gloss.")
    parser.add_argument("--keep-special-glosses", action="store_true", help="Keep __ON__/__OFF__/garbage-style labels.")
    parser.add_argument("--summary-path", help="Optional JSON summary path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sense_map = load_sense_map(args.sense_map)
    records = parse_phoenix2014t_alignment_bundle(
        args.dataset_root,
        args.alignments_root,
        sense_map=sense_map,
        keep_special_glosses=args.keep_special_glosses,
    )
    save_manifest(records, args.output_manifest)
    summary = {
        "samples": len(records),
        "sentences": len({record.sentence_id for record in records}),
        "glosses": len({record.target_gloss for record in records}),
        "senses": len({record.sense_label for record in records}),
        "splits": {
            split: sum(1 for record in records if record.split == split)
            for split in ("train", "val", "test")
        },
    }
    summary_path = Path(args.summary_path) if args.summary_path else Path(args.output_manifest).with_suffix(".summary.json")
    write_json(summary, summary_path)
    print(f"Wrote {len(records)} PHOENIX 2014T token samples to {args.output_manifest}")
    print(summary)


if __name__ == "__main__":
    main()
