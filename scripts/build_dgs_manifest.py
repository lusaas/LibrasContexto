from __future__ import annotations

import csv
from pathlib import Path

from salembohm.data.schema import SampleRecord
from salembohm.data.manifest import save_manifest


PHOENIX_ROOT = Path("PHOENIX-2014-T-release-v3/PHOENIX-2014-T")
ANNOTATIONS_DIR = PHOENIX_ROOT / "annotations" / "manual"
FEATURES_DIR = PHOENIX_ROOT / "features" / "fullFrame-210x260px"


def parse_sentence_bounds(sentence_id: str) -> tuple[float, float] | None:
    import re
    pattern = re.compile(r"(.+?)_(\d{10})_(\d{10})$")
    match = pattern.match(sentence_id)
    if match is None:
        return None
    start_ms = int(match.group(2))
    end_ms = int(match.group(3))
    return start_ms / 1000.0, end_ms / 1000.0


def load_corpus_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        return {row["name"]: row for row in reader}


def build_dgs_manifest(
    dataset_root: str | Path = "PHOENIX-2014-T-release-v3",
    output_path: str | Path = "data/manifests/dgs_manifest.jsonl",
) -> list[SampleRecord]:
    dataset_root = Path(dataset_root)
    features_root = dataset_root / "PHOENIX-2014-T" / "features" / "fullFrame-210x260px"
    annotations_root = dataset_root / "PHOENIX-2014-T" / "annotations" / "manual"

    corpus_files = {
        "train": annotations_root / "PHOENIX-2014-T.train.corpus.csv",
        "val": annotations_root / "PHOENIX-2014-T.dev.corpus.csv",
        "test": annotations_root / "PHOENIX-2014-T.test.corpus.csv",
    }

    features_split_names = {
        "train": "train",
        "val": "dev",
        "test": "test",
    }

    all_records: list[SampleRecord] = []
    for split, corpus_path in corpus_files.items():
        print(f"Processing {split} split...")
        corpus_rows = load_corpus_rows(corpus_path)

        frame_dirs = sorted((features_root / features_split_names[split]).iterdir())
        for frame_dir in frame_dirs:
            if not frame_dir.is_dir():
                continue
            sample_name = frame_dir.name
            if sample_name not in corpus_rows:
                continue

            row = corpus_rows[sample_name]
            num_frames = len(list(frame_dir.glob("*.png")))
            if num_frames == 0:
                continue

            sentence_id = sample_name
            sentence_bounds = parse_sentence_bounds(sentence_id)
            start_seconds = 0.0
            end_seconds = num_frames / 25.0

            if sentence_bounds is not None:
                start_seconds, end_seconds = sentence_bounds

            start_frame = 0
            end_frame = num_frames - 1

            all_records.append(
                SampleRecord(
                    sample_id=sample_name,
                    split=split,
                    sentence_id=sentence_id,
                    target_gloss="",
                    sense_label="",
                    start_frame=start_frame,
                    end_frame=end_frame,
                    num_frames=num_frames,
                    fps=25.0,
                    signer_id=row.get("speaker") or "UNKNOWN",
                    context_template=row.get("translation"),
                    frame_dir_path=str(frame_dir.resolve()),
                    source_dataset="phoenix2014t",
                    metadata={
                        "orth": row.get("orth", ""),
                        "translation": row.get("translation", ""),
                    },
                )
            )

    save_manifest(all_records, output_path)
    print(f"Saved {len(all_records)} records to {output_path}")
    return all_records


if __name__ == "__main__":
    records = build_dgs_manifest()
    print(f"Total records: {len(records)}")
    by_split = {"train": 0, "val": 0, "test": 0}
    for r in records:
        by_split[r.split] += 1
    print(f"Splits: {by_split}")