from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from salembohm.data.schema import SampleRecord
from salembohm.data.video import probe_video


SEGMENT_PATTERN = re.compile(r"(.+?)_(\d{10})_(\d{10})$")
SPECIAL_GLOSSES = {"garbage", "__ON__", "__OFF__", "__PU__", "__EMP__", "__HOLD__", "__LEFTHAND__"}


def infer_split_from_path(path: Path, default_split: str = "train") -> str:
    normalized = {part.lower() for part in path.parts}
    if "train" in normalized:
        return "train"
    if "dev" in normalized or "val" in normalized or "validation" in normalized:
        return "val"
    if "test" in normalized:
        return "test"
    return default_split


def load_sense_map(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    source = Path(path)
    mapping: dict[str, str] = {}
    with source.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            key, value = line.split("=", maxsplit=1)
            mapping[key.strip()] = value.strip()
    return mapping


def parse_phoenix_isolated_csv(
    csv_path: str | Path,
    *,
    video_root: str | Path | None = None,
    default_split: str = "train",
    sense_map: dict[str, str] | None = None,
    probe_cache: dict[str, dict[str, float | int]] | None = None,
) -> list[SampleRecord]:
    source = Path(csv_path)
    split = infer_split_from_path(source, default_split=default_split)
    root = Path(video_root) if video_root else source.parent
    sense_lookup = sense_map or {}
    cache = probe_cache if probe_cache is not None else {}

    rows: list[SampleRecord] = []
    with source.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            gloss = row["orth"].strip()
            if gloss == "[SEG]":
                continue
            video_path = (root / row["video"]).resolve()
            cache_key = str(video_path)
            if cache_key not in cache:
                cache[cache_key] = probe_video(video_path)
            info = cache[cache_key]
            fps = float(info["fps"])
            num_frames = int(info["nb_frames"]) if info["nb_frames"] else int(round(float(info["duration"]) * fps))
            start_seconds = float(row["start"])
            end_seconds = float(row["end"])
            start_frame = int(math.floor(start_seconds * fps))
            end_frame = max(start_frame, int(math.ceil(end_seconds * fps)) - 1)
            sample_id = row["name"].strip()
            sentence_id = sample_id.rsplit("-", maxsplit=1)[0]
            sentence_bounds = _parse_sentence_bounds(sentence_id)
            sense_label = sense_lookup.get(sample_id, sense_lookup.get(gloss, gloss))
            metadata: dict[str, Any] = {
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "isolated_csv": str(source.resolve()),
            }
            if sentence_bounds is not None:
                metadata["sentence_start_seconds"] = sentence_bounds[0]
                metadata["sentence_end_seconds"] = sentence_bounds[1]
            rows.append(
                SampleRecord(
                    sample_id=sample_id,
                    split=split,
                    sentence_id=sentence_id,
                    target_gloss=gloss,
                    sense_label=sense_label,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    num_frames=num_frames,
                    fps=fps,
                    signer_id=row.get("speaker") or "UNKNOWN",
                    context_template=None,
                    video_path=str(video_path),
                    source_dataset="phoenix2014t",
                    metadata=metadata,
                )
            )
    return rows


def collect_phoenix_isolated_csvs(dataset_root: str | Path) -> list[Path]:
    root = Path(dataset_root)
    return sorted(root.rglob("*.isolated.csv"))


def load_gloss_map(path: str | Path) -> dict[int, str]:
    source = Path(path)
    mapping: dict[int, str] = {}
    with source.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            mapping[int(row["classnumber"])] = row["gloss"]
    return mapping


def load_corpus_rows(path: str | Path) -> dict[str, dict[str, str]]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        return {row["name"]: row for row in reader}


def parse_phoenix2014t_alignment_bundle(
    dataset_root: str | Path,
    alignments_root: str | Path,
    *,
    sense_map: dict[str, str] | None = None,
    keep_special_glosses: bool = False,
) -> list[SampleRecord]:
    dataset_root = Path(dataset_root)
    alignments_root = Path(alignments_root)
    corpus_root = dataset_root / "PHOENIX-2014-T" / "annotations" / "manual"
    features_root = dataset_root / "PHOENIX-2014-T" / "features" / "fullFrame-210x260px"
    gloss_map = load_gloss_map(alignments_root / "stream-0.gloss-output.map")
    corpus_rows = {
        "train": load_corpus_rows(corpus_root / "PHOENIX-2014-T.train.corpus.csv"),
        "val": load_corpus_rows(corpus_root / "PHOENIX-2014-T.dev.corpus.csv"),
        "test": load_corpus_rows(corpus_root / "PHOENIX-2014-T.test.corpus.csv"),
    }
    alignment_files = {
        "train": alignments_root / "Phoenix2014T.PAMI2019.3stream.221-241.train.framealignment",
        "val": alignments_root / "Phoenix2014T.PAMI2019.3stream.221-241.dev.framealignment",
        "test": alignments_root / "Phoenix2014T.PAMI2019.3stream.221-241.test.framealignment",
    }

    all_records: list[SampleRecord] = []
    for split, alignment_path in alignment_files.items():
        all_records.extend(
            _parse_alignment_file(
                alignment_path,
                split=split,
                corpus_rows=corpus_rows[split],
                gloss_map=gloss_map,
                features_root=features_root,
                sense_map=sense_map or {},
                keep_special_glosses=keep_special_glosses,
            )
        )
    return all_records


def _parse_sentence_bounds(sentence_id: str) -> tuple[float, float] | None:
    match = SEGMENT_PATTERN.match(sentence_id)
    if match is None:
        return None
    start_ms = int(match.group(2))
    end_ms = int(match.group(3))
    return start_ms / 1000.0, end_ms / 1000.0


def _parse_alignment_file(
    path: Path,
    *,
    split: str,
    corpus_rows: dict[str, dict[str, str]],
    gloss_map: dict[int, str],
    features_root: Path,
    sense_map: dict[str, str],
    keep_special_glosses: bool,
    token_level: bool = True,
) -> list[SampleRecord]:
    grouped_labels: dict[str, list[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            frame_path, class_triplet = line.split(maxsplit=1)
            sample_name = Path(frame_path).parent.name
            gloss_id = int(class_triplet.split(",", maxsplit=1)[0])
            grouped_labels[sample_name].append(gloss_map[gloss_id])

    records: list[SampleRecord] = []
    for sample_name, frame_labels in grouped_labels.items():
        if sample_name not in corpus_rows:
            continue
        frame_dir = features_root / split_alias(split) / sample_name
        row = corpus_rows[sample_name]

        collapsed = collapse_alignment(frame_labels)
        sign_starts = [s for s, _, _ in collapsed]
        sign_ends = [e for _, e, _ in collapsed]

        if token_level:
            token_index = 0
            for start_frame, end_frame, gloss in collapsed:
                if not keep_special_glosses and gloss in SPECIAL_GLOSSES:
                    continue
                sample_id = f"{sample_name}::{token_index:05d}"
                sense_label = sense_map.get(sample_id, sense_map.get(gloss, gloss))
                records.append(
                    SampleRecord(
                        sample_id=sample_id,
                        split=split,
                        sentence_id=sample_name,
                        target_gloss=gloss,
                        sense_label=sense_label,
                        start_frame=start_frame,
                        end_frame=end_frame,
                        num_frames=len(frame_labels),
                        fps=25.0,
                        signer_id=row.get("speaker") or "UNKNOWN",
                        context_template=row.get("translation"),
                        frame_dir_path=str(frame_dir.resolve()),
                        source_dataset="phoenix2014t",
                        metadata={
                            "translation": row.get("translation", ""),
                            "orth": row.get("orth", ""),
                            "frame_alignment": str(path.resolve()),
                            "video_pattern": row.get("video", ""),
                            "token_index": token_index,
                            "sign_starts": sign_starts,
                            "sign_ends": sign_ends,
                        },
                        sign_starts=sign_starts,
                        sign_ends=sign_ends,
                    )
                )
                token_index += 1
        else:
            if not keep_special_glosses:
                filtered_collapsed = [(s, e, g) for s, e, g in collapsed if g not in SPECIAL_GLOSSES]
                if filtered_collapsed:
                    sign_starts = [s for s, _, _ in filtered_collapsed]
                    sign_ends = [e for _, e, _ in filtered_collapsed]
                else:
                    sign_starts = [0]
                    sign_ends = [len(frame_labels) - 1]

            records.append(
                SampleRecord(
                    sample_id=sample_name,
                    split=split,
                    sentence_id=sample_name,
                    target_gloss="",
                    sense_label="",
                    start_frame=0,
                    end_frame=len(frame_labels) - 1,
                    num_frames=len(frame_labels),
                    fps=25.0,
                    signer_id=row.get("speaker") or "UNKNOWN",
                    context_template=row.get("translation"),
                    frame_dir_path=str(frame_dir.resolve()),
                    source_dataset="phoenix2014t",
                    metadata={
                        "translation": row.get("translation", ""),
                        "orth": row.get("orth", ""),
                        "frame_alignment": str(path.resolve()),
                        "video_pattern": row.get("video", ""),
                        "all_glosses": [g for _, _, g in collapsed],
                    },
                    sign_starts=sign_starts,
                    sign_ends=sign_ends,
                )
            )
    return records


def collapse_alignment(labels: list[str]) -> list[tuple[int, int, str]]:
    if not labels:
        return []
    segments: list[tuple[int, int, str]] = []
    start = 0
    current = labels[0]
    for index, label in enumerate(labels[1:], start=1):
        if label != current:
            segments.append((start, index - 1, current))
            start = index
            current = label
    segments.append((start, len(labels) - 1, current))
    return segments


def split_alias(split: str) -> str:
    return "dev" if split == "val" else split
