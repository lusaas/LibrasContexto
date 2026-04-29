from __future__ import annotations

import argparse

from salembohm.data.landmark_extraction import extract_landmarks_for_manifest
from salembohm.data.manifest import load_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract pose/face/hands landmarks and update a manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit-sources", type=int)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_manifest(args.manifest)
    summary = extract_landmarks_for_manifest(
        records,
        output_manifest=args.output_manifest,
        output_dir=args.output_dir,
        model_path=args.model_path,
        workers=args.workers,
        skip_existing=args.skip_existing,
        limit_sources=args.limit_sources,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    print(f"Updated manifest: {args.output_manifest}")
    print(f"Sources: {summary['sources']}")
    print(f"Coverage pose/face/left/right: {summary['coverage']['pose']:.3f} / {summary['coverage']['face']:.3f} / {summary['coverage']['left_hand']:.3f} / {summary['coverage']['right_hand']:.3f}")


if __name__ == "__main__":
    main()
