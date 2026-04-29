from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from salembohm.data.landmarks import load_raw_landmark_arrays
from salembohm.data.manifest import load_manifest, save_manifest
from salembohm.data.video import decode_video_to_numpy, load_frame_dir_to_numpy
from salembohm.utils.io import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raw videos and landmarks into cached numpy arrays.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fps", type=float, default=12.5)
    parser.add_argument("--frame-size", type=int, default=64)
    parser.add_argument("--clip-mode", choices=["full", "sentence", "target_window"], default="full")
    parser.add_argument("--context-left-seconds", type=float, default=2.0)
    parser.add_argument("--context-right-seconds", type=float, default=2.0)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_manifest(args.manifest)
    output_dir = ensure_dir(args.output_dir)
    rgb_dir = ensure_dir(output_dir / "rgb")
    landmarks_dir = ensure_dir(output_dir / "landmarks")

    for index, record in enumerate(records, start=1):
        if record.video_path:
            target = rgb_dir / f"{record.sample_id}.npy"
            if not target.exists() or not args.skip_existing:
                crop = None
                if "bbox" in record.metadata:
                    bbox = record.metadata["bbox"]
                    crop = (bbox["x"], bbox["y"], bbox["width"], bbox["height"])
                start_time, duration = _resolve_clip(record, args.clip_mode, args.context_left_seconds, args.context_right_seconds)
                frames = decode_video_to_numpy(
                    record.video_path,
                    fps=args.fps,
                    start_time=start_time,
                    duration=duration,
                    crop=crop,
                    resize=(args.frame_size, args.frame_size),
                )
                np.save(target, frames)
            else:
                start_time, _ = _resolve_clip(record, args.clip_mode, args.context_left_seconds, args.context_right_seconds)
                frames = np.load(target, mmap_mode="r")
            _rebase_record_to_clip(record, len(frames), args.fps, start_time)
            record.rgb_path = str(target)
            record.fps = args.fps
        elif record.frame_dir_path:
            target = rgb_dir / f"{record.sample_id}.npy"
            start_frame, end_frame = _resolve_frame_bounds(record, args.clip_mode, args.context_left_seconds, args.context_right_seconds)
            if not target.exists() or not args.skip_existing:
                frames = load_frame_dir_to_numpy(
                    record.frame_dir_path,
                    resize=(args.frame_size, args.frame_size),
                    start_frame=start_frame,
                    end_frame=end_frame,
                )
                np.save(target, frames)
            else:
                frames = np.load(target, mmap_mode="r")
            _rebase_record_to_frame_clip(record, len(frames), start_frame)
            record.rgb_path = str(target)

        if record.landmarks_path:
            target = landmarks_dir / f"{record.sample_id}.npz"
            if not target.exists() or not args.skip_existing:
                arrays = _prepare_landmark_arrays(
                    record,
                    clip_mode=args.clip_mode,
                    left_seconds=args.context_left_seconds,
                    right_seconds=args.context_right_seconds,
                    target_fps=args.fps,
                )
                np.savez(target, **arrays)
            record.metadata["raw_landmarks_path"] = record.landmarks_path
            record.landmarks_path = str(target)
        if index % 100 == 0 or index == len(records):
            print(f"[preprocess] processed {index}/{len(records)} samples", flush=True)

    save_manifest(records, args.output_manifest)
    print(f"Preprocessed manifest written to {args.output_manifest}")


def _resolve_clip(record, clip_mode: str, left_seconds: float, right_seconds: float) -> tuple[float | None, float | None]:
    metadata = record.metadata
    if clip_mode == "sentence":
        if "sentence_start_seconds" not in metadata or "sentence_end_seconds" not in metadata:
            return None, None
        start_time = float(metadata["sentence_start_seconds"])
        end_time = float(metadata["sentence_end_seconds"])
        return start_time, max(0.001, end_time - start_time)
    if clip_mode == "target_window":
        if "start_seconds" not in metadata or "end_seconds" not in metadata:
            return None, None
        start_time = max(0.0, float(metadata["start_seconds"]) - left_seconds)
        end_time = float(metadata["end_seconds"]) + right_seconds
        return start_time, max(0.001, end_time - start_time)
    return None, None


def _rebase_record_to_clip(record, clip_frames: int, fps: float, clip_start_seconds: float | None) -> None:
    if clip_start_seconds is None:
        record.num_frames = clip_frames
        return
    start_seconds = float(record.metadata.get("start_seconds", record.start_frame / fps)) - clip_start_seconds
    end_seconds = float(record.metadata.get("end_seconds", (record.end_frame + 1) / fps)) - clip_start_seconds
    record.start_frame = max(0, int(math.floor(start_seconds * fps)))
    record.end_frame = max(record.start_frame, int(math.ceil(end_seconds * fps)) - 1)
    record.num_frames = clip_frames
    record.metadata["clip_start_seconds"] = clip_start_seconds
    record.metadata["clip_end_seconds"] = clip_start_seconds + clip_frames / fps


def _resolve_frame_bounds(record, clip_mode: str, left_seconds: float, right_seconds: float) -> tuple[int | None, int | None]:
    if clip_mode == "sentence":
        return 0, record.num_frames - 1
    if clip_mode == "target_window":
        left_frames = int(round(left_seconds * record.fps))
        right_frames = int(round(right_seconds * record.fps))
        return max(0, record.start_frame - left_frames), min(record.num_frames - 1, record.end_frame + right_frames)
    return None, None


def _rebase_record_to_frame_clip(record, clip_frames: int, clip_start_frame: int | None) -> None:
    if clip_start_frame is None:
        record.num_frames = clip_frames
        return
    record.start_frame = max(0, record.start_frame - clip_start_frame)
    record.end_frame = max(record.start_frame, record.end_frame - clip_start_frame)
    record.num_frames = clip_frames
    record.metadata["clip_start_frame"] = clip_start_frame
    record.metadata["clip_end_frame"] = clip_start_frame + clip_frames - 1


def _prepare_landmark_arrays(record, *, clip_mode: str, left_seconds: float, right_seconds: float, target_fps: float) -> dict[str, np.ndarray]:
    arrays = load_raw_landmark_arrays(record.landmarks_path)
    start_frame, end_frame = _resolve_landmark_bounds(record, clip_mode, left_seconds, right_seconds, arrays)
    clipped = {key: value[start_frame : end_frame + 1] for key, value in arrays.items()}
    if record.video_path and record.fps > 0 and abs(record.fps - target_fps) > 1e-6:
        clipped = {key: _resample_landmarks(value, record.fps, target_fps) for key, value in clipped.items()}
    return clipped


def _resolve_landmark_bounds(record, clip_mode: str, left_seconds: float, right_seconds: float, arrays: dict[str, np.ndarray]) -> tuple[int, int]:
    first_key = next(iter(arrays))
    total_frames = int(arrays[first_key].shape[0])
    if record.frame_dir_path:
        start_frame, end_frame = _resolve_frame_bounds(record, clip_mode, left_seconds, right_seconds)
    else:
        start_time, duration = _resolve_clip(record, clip_mode, left_seconds, right_seconds)
        if start_time is None or duration is None:
            start_frame, end_frame = 0, total_frames - 1
        else:
            start_frame = int(math.floor(start_time * record.fps))
            end_time = start_time + duration
            end_frame = int(math.ceil(end_time * record.fps)) - 1
    start = 0 if start_frame is None else max(0, min(total_frames - 1, int(start_frame)))
    end = total_frames - 1 if end_frame is None else max(start, min(total_frames - 1, int(end_frame)))
    return start, end


def _resample_landmarks(array: np.ndarray, original_fps: float, target_fps: float) -> np.ndarray:
    original_length = int(array.shape[0])
    target_length = max(1, int(round(original_length * target_fps / original_fps)))
    indices = np.linspace(0, original_length - 1, target_length)
    indices = np.clip(np.round(indices).astype(np.int64), 0, original_length - 1)
    return np.asarray(array[indices], dtype=np.float32)


if __name__ == "__main__":
    main()
