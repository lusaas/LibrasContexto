from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def probe_video(path: str | Path) -> dict[str, float | int]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    payload = subprocess.check_output(command, text=True)
    stream = json.loads(payload)["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    fps_num, fps_den = stream["r_frame_rate"].split("/")
    fps = float(fps_num) / float(fps_den)
    duration = float(stream.get("duration", 0.0) or 0.0)
    nb_frames = int(stream.get("nb_frames", 0) or 0)
    return {"width": width, "height": height, "fps": fps, "duration": duration, "nb_frames": nb_frames}


def decode_video_to_numpy(
    path: str | Path,
    *,
    fps: float | None = None,
    start_time: float | None = None,
    duration: float | None = None,
    crop: tuple[int, int, int, int] | None = None,
    resize: tuple[int, int] | None = None,
) -> np.ndarray:
    info = probe_video(path)
    filters: list[str] = []
    if fps:
        filters.append(f"fps={fps}")
    if crop:
        x, y, width, height = crop
        filters.append(f"crop={width}:{height}:{x}:{y}")
    if resize:
        width, height = resize
        filters.append(f"scale={width}:{height}")
    command = ["ffmpeg"]
    if start_time is not None:
        command.extend(["-ss", f"{start_time:.3f}"])
    command.extend(["-i", str(path)])
    if duration is not None:
        command.extend(["-t", f"{duration:.3f}"])
    command.extend(["-f", "rawvideo", "-pix_fmt", "rgb24"])
    if filters:
        command.extend(["-vf", ",".join(filters)])
    command.extend(["pipe:1", "-v", "error"])
    raw = subprocess.check_output(command)
    width = resize[0] if resize else int(info["width"])
    height = resize[1] if resize else int(info["height"])
    frame_bytes = width * height * 3
    if len(raw) % frame_bytes:
        raise ValueError(f"Decoded video bytes do not align with frame size for {path}")
    frames = len(raw) // frame_bytes
    array = np.frombuffer(raw, dtype=np.uint8).reshape(frames, height, width, 3)
    return array


def load_frame_dir_to_numpy(
    frame_dir: str | Path,
    *,
    resize: tuple[int, int] | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> np.ndarray:
    source = Path(frame_dir)
    frame_paths = sorted(source.glob("*.png"))
    if not frame_paths:
        raise ValueError(f"No PNG frames found in {frame_dir}")
    start = 0 if start_frame is None else max(0, start_frame)
    end = len(frame_paths) - 1 if end_frame is None else min(len(frame_paths) - 1, end_frame)
    selected = frame_paths[start : end + 1]
    frames: list[np.ndarray] = []
    target_size = resize[::-1] if resize is not None else None
    for path in selected:
        with Image.open(path) as image:
            image = image.convert("RGB")
            if target_size is not None:
                image = image.resize(target_size, Image.Resampling.BILINEAR)
            frames.append(np.asarray(image, dtype=np.uint8))
    return np.stack(frames, axis=0)
