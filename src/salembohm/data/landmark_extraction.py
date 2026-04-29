from __future__ import annotations

import hashlib
import multiprocessing
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from salembohm.data.manifest import save_manifest
from salembohm.data.schema import SampleRecord
from salembohm.data.video import decode_video_to_numpy, load_frame_dir_to_numpy
from salembohm.utils.io import ensure_dir, write_json


DEFAULT_HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
DEFAULT_MODEL_PATH = ".cache/salembohm/models/holistic_landmarker.task"

_LANDMARKER = None
_MEDIAPIPE = None
_TIMESTAMP_OFFSET_MS = 0


@dataclass(slots=True, frozen=True)
class SourceJob:
    source_key: str
    source_kind: str
    source_path: str
    source_id: str
    fps: float
    output_path: str


def ensure_holistic_model(model_path: str | Path | None = None) -> str:
    target = Path(model_path or DEFAULT_MODEL_PATH)
    if target.exists():
        return str(target)
    ensure_dir(target.parent)
    urllib.request.urlretrieve(DEFAULT_HOLISTIC_MODEL_URL, target)
    return str(target)


def build_source_jobs(records: list[SampleRecord], output_dir: str | Path) -> tuple[list[SourceJob], dict[str, list[SampleRecord]]]:
    grouped: dict[str, list[SampleRecord]] = {}
    for record in records:
        source_kind, source_path = _resolve_record_source(record)
        source_key = f"{source_kind}:{source_path}"
        grouped.setdefault(source_key, []).append(record)

    jobs: list[SourceJob] = []
    landmark_dir = ensure_dir(Path(output_dir) / "landmarks")
    for source_key, grouped_records in sorted(grouped.items()):
        source_kind, source_path = source_key.split(":", 1)
        source_id = _build_source_id(grouped_records[0], source_path)
        jobs.append(
            SourceJob(
                source_key=source_key,
                source_kind=source_kind,
                source_path=source_path,
                source_id=source_id,
                fps=float(grouped_records[0].fps),
                output_path=str(landmark_dir / f"{source_id}.npz"),
            )
        )
    return jobs, grouped


def extract_landmarks_for_manifest(
    records: list[SampleRecord],
    *,
    output_manifest: str | Path,
    output_dir: str | Path,
    model_path: str | Path | None = None,
    workers: int = 1,
    skip_existing: bool = False,
    limit_sources: int | None = None,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> dict[str, Any]:
    resolved_model_path = ensure_holistic_model(model_path)
    jobs, grouped = build_source_jobs(records, output_dir)
    if limit_sources is not None:
        jobs = jobs[: max(0, limit_sources)]
    grouped = {job.source_key: grouped[job.source_key] for job in jobs}

    stats: list[dict[str, Any]] = []
    if workers <= 1:
        _init_landmarker_worker(resolved_model_path, min_detection_confidence, min_tracking_confidence)
        for index, job in enumerate(jobs, start=1):
            stats.append(_extract_source_job(job, skip_existing))
            if index % 25 == 0 or index == len(jobs):
                print(f"[extract_landmarks] processed {index}/{len(jobs)} sources")
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_landmarker_worker,
            initargs=(resolved_model_path, min_detection_confidence, min_tracking_confidence),
        ) as pool:
            for index, result in enumerate(pool.map(_extract_source_job_with_skip, [(job, skip_existing) for job in jobs]), start=1):
                stats.append(result)
                if index % 25 == 0 or index == len(jobs):
                    print(f"[extract_landmarks] processed {index}/{len(jobs)} sources")

    stats_by_key = {row["source_key"]: row for row in stats}
    for source_key, grouped_records in grouped.items():
        landmark_path = stats_by_key[source_key]["output_path"]
        coverage = stats_by_key[source_key]["coverage"]
        for record in grouped_records:
            record.metadata["landmark_extractor"] = "mediapipe_holistic"
            record.metadata["landmark_coverage"] = coverage
            record.landmarks_path = landmark_path

    save_manifest(records, output_manifest)
    summary = _build_summary(stats)
    write_json(summary, Path(output_dir) / "summary.json")
    return summary


def _build_summary(stats: list[dict[str, Any]]) -> dict[str, Any]:
    total_sources = len(stats)
    total_frames = sum(int(row["num_frames"]) for row in stats)
    pose_frames = sum(int(row["pose_frames"]) for row in stats)
    face_frames = sum(int(row["face_frames"]) for row in stats)
    left_hand_frames = sum(int(row["left_hand_frames"]) for row in stats)
    right_hand_frames = sum(int(row["right_hand_frames"]) for row in stats)
    source_kinds = Counter(row["source_kind"] for row in stats)
    return {
        "sources": total_sources,
        "frames": total_frames,
        "source_kinds": dict(source_kinds),
        "coverage": {
            "pose": pose_frames / max(total_frames, 1),
            "face": face_frames / max(total_frames, 1),
            "left_hand": left_hand_frames / max(total_frames, 1),
            "right_hand": right_hand_frames / max(total_frames, 1),
        },
        "per_source": stats,
    }


def _resolve_record_source(record: SampleRecord) -> tuple[str, str]:
    if record.frame_dir_path:
        return "frame_dir", record.frame_dir_path
    if record.video_path:
        return "video", record.video_path
    if record.rgb_path:
        return "rgb", record.rgb_path
    raise ValueError(f"Record {record.sample_id} has no video, frame_dir, or rgb source for landmark extraction")


def _build_source_id(record: SampleRecord, source_path: str) -> str:
    stem = Path(source_path).stem or record.sample_id
    digest = hashlib.sha1(source_path.encode("utf-8")).hexdigest()[:10]
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem)
    return f"{safe}-{digest}"


def _init_landmarker_worker(model_path: str, min_detection_confidence: float, min_tracking_confidence: float) -> None:
    global _LANDMARKER, _MEDIAPIPE, _TIMESTAMP_OFFSET_MS
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=min_detection_confidence,
        min_face_landmarks_confidence=min_tracking_confidence,
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_landmarks_confidence=min_tracking_confidence,
        min_hand_landmarks_confidence=min_tracking_confidence,
    )
    _MEDIAPIPE = mp
    _LANDMARKER = vision.HolisticLandmarker.create_from_options(options)
    _TIMESTAMP_OFFSET_MS = 0


def _extract_source_job_with_skip(payload: tuple[SourceJob, bool]) -> dict[str, Any]:
    job, skip_existing = payload
    return _extract_source_job(job, skip_existing)


def _extract_source_job(job: SourceJob, skip_existing: bool) -> dict[str, Any]:
    global _TIMESTAMP_OFFSET_MS
    if skip_existing and Path(job.output_path).exists():
        arrays = np.load(job.output_path)
        pose = np.asarray(arrays["pose"], dtype=np.float32)
        face = np.asarray(arrays["face"], dtype=np.float32)
        hands = np.asarray(arrays["hands"], dtype=np.float32)
        return _summarize_job(job, pose, face, hands)

    frames = _load_source_frames(job.source_kind, job.source_path)
    pose = np.full((frames.shape[0], 33, 4), np.nan, dtype=np.float32)
    face = np.full((frames.shape[0], 478, 3), np.nan, dtype=np.float32)
    hands = np.full((frames.shape[0], 42, 3), np.nan, dtype=np.float32)

    timestamp_step_ms = 40 if job.fps <= 0 else max(1, int(round(1000.0 / job.fps)))
    base_timestamp_ms = _TIMESTAMP_OFFSET_MS
    for frame_idx, frame in enumerate(frames):
        mp_image = _MEDIAPIPE.Image(image_format=_MEDIAPIPE.ImageFormat.SRGB, data=frame)
        result = _LANDMARKER.detect_for_video(mp_image, base_timestamp_ms + frame_idx * timestamp_step_ms)
        pose[frame_idx] = _landmarks_to_array(result.pose_landmarks, 33, include_visibility=True)
        face[frame_idx] = _landmarks_to_array(result.face_landmarks, 478, include_visibility=False)
        left = _landmarks_to_array(result.left_hand_landmarks, 21, include_visibility=False)
        right = _landmarks_to_array(result.right_hand_landmarks, 21, include_visibility=False)
        hands[frame_idx] = np.concatenate([left, right], axis=0)
    _TIMESTAMP_OFFSET_MS = base_timestamp_ms + frames.shape[0] * timestamp_step_ms + 1

    np.savez_compressed(job.output_path, pose=pose, face=face, hands=hands)
    return _summarize_job(job, pose, face, hands)


def _load_source_frames(source_kind: str, source_path: str) -> np.ndarray:
    if source_kind == "frame_dir":
        frames = load_frame_dir_to_numpy(source_path)
    elif source_kind == "video":
        frames = decode_video_to_numpy(source_path)
    elif source_kind == "rgb":
        frames = np.load(source_path)
    else:
        raise ValueError(f"Unsupported source kind: {source_kind}")
    if frames.ndim != 4:
        raise ValueError(f"Expected frame tensor [T,H,W,C] or [T,C,H,W], got {frames.shape}")
    if frames.shape[1] == 3 and frames.shape[-1] != 3:
        frames = np.transpose(frames, (0, 2, 3, 1))
    if frames.dtype != np.uint8:
        frames = np.asarray(np.clip(frames * 255.0 if frames.max() <= 1.0 else frames, 0, 255), dtype=np.uint8)
    return np.ascontiguousarray(frames)


def _landmarks_to_array(landmarks: list[Any], expected_points: int, *, include_visibility: bool) -> np.ndarray:
    dims = 4 if include_visibility else 3
    output = np.full((expected_points, dims), np.nan, dtype=np.float32)
    for idx, landmark in enumerate(landmarks[:expected_points]):
        output[idx, 0] = float(landmark.x)
        output[idx, 1] = float(landmark.y)
        output[idx, 2] = float(landmark.z)
        if include_visibility:
            visibility = getattr(landmark, "visibility", None)
            output[idx, 3] = np.nan if visibility is None else float(visibility)
    return output


def _count_valid_frames(array: np.ndarray) -> int:
    return int(np.any(~np.isnan(array[..., 0]), axis=1).sum())


def _summarize_job(job: SourceJob, pose: np.ndarray, face: np.ndarray, hands: np.ndarray) -> dict[str, Any]:
    left_hand_frames = _count_valid_frames(hands[:, :21])
    right_hand_frames = _count_valid_frames(hands[:, 21:])
    return {
        "source_key": job.source_key,
        "source_kind": job.source_kind,
        "source_path": job.source_path,
        "output_path": job.output_path,
        "num_frames": int(pose.shape[0]),
        "pose_frames": _count_valid_frames(pose),
        "face_frames": _count_valid_frames(face),
        "left_hand_frames": left_hand_frames,
        "right_hand_frames": right_hand_frames,
        "coverage": {
            "pose": _count_valid_frames(pose) / max(int(pose.shape[0]), 1),
            "face": _count_valid_frames(face) / max(int(face.shape[0]), 1),
            "left_hand": left_hand_frames / max(int(hands.shape[0]), 1),
            "right_hand": right_hand_frames / max(int(hands.shape[0]), 1),
        },
    }
