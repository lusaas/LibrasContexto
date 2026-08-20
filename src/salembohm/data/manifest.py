from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from salembohm.data.schema import SampleRecord
from salembohm.utils.io import write_json, write_jsonl


REQUIRED_FIELDS = {
    "sample_id",
    "sentence_id",
    "target_gloss",
    "sense_label",
    "start_frame",
    "end_frame",
    "num_frames",
    "fps",
}


def _to_record(payload: dict[str, Any]) -> SampleRecord:
    missing = REQUIRED_FIELDS - payload.keys()
    if missing:
        raise ValueError(f"Manifest row missing required fields: {sorted(missing)}")
    sign_starts = payload.get("sign_starts")
    sign_ends = payload.get("sign_ends")
    if sign_starts is not None:
        sign_starts = [int(x) for x in sign_starts]
    if sign_ends is not None:
        sign_ends = [int(x) for x in sign_ends]
    return SampleRecord(
        sample_id=str(payload["sample_id"]),
        split=str(payload.get("split", "unassigned")),
        sentence_id=str(payload["sentence_id"]),
        target_gloss=str(payload["target_gloss"]),
        sense_label=str(payload["sense_label"]),
        start_frame=int(payload["start_frame"]),
        end_frame=int(payload["end_frame"]),
        num_frames=int(payload["num_frames"]),
        fps=float(payload["fps"]),
        signer_id=payload.get("signer_id"),
        context_template=payload.get("context_template"),
        video_path=payload.get("video_path"),
        frame_dir_path=payload.get("frame_dir_path"),
        rgb_path=payload.get("rgb_path"),
        landmarks_path=payload.get("landmarks_path"),
        source_dataset=payload.get("source_dataset"),
        metadata=payload.get("metadata", {}),
        sign_starts=sign_starts,
        sign_ends=sign_ends,
    )


def load_manifest(path: str | Path) -> list[SampleRecord]:
    source = Path(path)
    if source.suffix == ".json":
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return [_to_record(row) for row in payload]
    if source.suffix == ".jsonl":
        rows: list[SampleRecord] = []
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(_to_record(json.loads(line)))
        return rows
    if source.suffix == ".csv":
        with source.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            return [_to_record(row) for row in reader]
    raise ValueError(f"Unsupported manifest format: {source}")


def save_manifest(records: list[SampleRecord], path: str | Path) -> None:
    rows = [record.to_dict() for record in records]
    output = Path(path)
    if output.suffix == ".json":
        write_json(rows, output)
        return
    if output.suffix == ".jsonl":
        write_jsonl(rows, output)
        return
    raise ValueError("Manifest output must be .json or .jsonl")


def flatten_sentence_annotations(path: str | Path) -> list[dict[str, Any]]:
    rows = load_json_rows(path)
    flattened: list[dict[str, Any]] = []
    for row in rows:
        if "tokens" not in row:
            flattened.append(row)
            continue
        base = {k: v for k, v in row.items() if k != "tokens"}
        for idx, token in enumerate(row["tokens"]):
            payload = dict(base)
            payload.update(token)
            payload.setdefault("sample_id", f"{row.get('sentence_id', 'sample')}-{idx}")
            flattened.append(payload)
    return flattened


def load_json_rows(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix == ".json":
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            return payload["rows"]
        return payload
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def filter_candidates(
    rows: Iterable[dict[str, Any]],
    *,
    min_frequency: int = 20,
    min_segment_frames: int = 2,
    max_occlusion: float = 1.0,
) -> list[SampleRecord]:
    materialized = [dict(row) for row in rows]
    freq = Counter(str(row["target_gloss"]) for row in materialized)
    sense_counts: dict[str, set[str]] = defaultdict(set)
    for row in materialized:
        sense_counts[str(row["target_gloss"])].add(str(row["sense_label"]))

    filtered: list[SampleRecord] = []
    for row in materialized:
        gloss = str(row["target_gloss"])
        segment = int(row["end_frame"]) - int(row["start_frame"]) + 1
        occlusion = float(row.get("metadata", {}).get("hand_occlusion", 0.0))
        if freq[gloss] < min_frequency:
            continue
        if len(sense_counts[gloss]) < 2:
            continue
        if segment < min_segment_frames:
            continue
        if occlusion > max_occlusion:
            continue
        filtered.append(_to_record(row))
    return filtered


@dataclass(slots=True)
class SplitSummary:
    train: int
    val: int
    test: int
    by_gloss: dict[str, dict[str, int]]


def assign_grouped_splits(
    records: list[SampleRecord],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 13,
    group_by: tuple[str, ...] = ("sentence_id",),
) -> list[SampleRecord]:
    groups: dict[tuple[str, ...], list[SampleRecord]] = defaultdict(list)
    for record in records:
        key = tuple(str(getattr(record, name) or record.metadata.get(name, "")) for name in group_by)
        groups[key].append(record)

    rng = random.Random(seed)
    grouped_items = list(groups.items())
    grouped_items.sort(key=lambda item: item[0])
    rng.shuffle(grouped_items)

    total = len(records)
    train_target = int(total * train_ratio)
    val_target = int(total * val_ratio)
    assigned = {"train": 0, "val": 0, "test": 0}

    for _, rows in grouped_items:
        split: str
        if assigned["train"] < train_target:
            split = "train"
        elif assigned["val"] < val_target:
            split = "val"
        else:
            split = "test"
        assigned[split] += len(rows)
        for row in rows:
            row.split = split
    return records


def summarize_splits(records: list[SampleRecord]) -> SplitSummary:
    counters = Counter(record.split for record in records)
    by_gloss: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for record in records:
        by_gloss[record.target_gloss][record.split] += 1
    return SplitSummary(
        train=counters.get("train", 0),
        val=counters.get("val", 0),
        test=counters.get("test", 0),
        by_gloss=dict(by_gloss),
    )
