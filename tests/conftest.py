from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from salembohm.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig


def _build_sample_arrays(gloss: str, sense: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    frames = np.zeros((12, 16, 16, 3), dtype=np.uint8)
    start, end = 5, 6
    gloss_value = 60 if gloss == "G1" else 210
    channel = 0 if gloss == "G1" else 2
    frames[start : end + 1, 4:12, 4:12, channel] = gloss_value
    if sense.endswith("L"):
        frames[:start, :, :, 1] = 160
    else:
        frames[end + 1 :, :, :, 1] = 220
    frames = np.clip(frames + rng.integers(0, 4, size=frames.shape, dtype=np.uint8), 0, 255)

    pose = np.zeros((12, 4, 2), dtype=np.float32)
    pose[:] = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )

    face = np.tile(
        np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        (12, 1, 1),
    )
    if sense.endswith("L"):
        face[:start, 1, 0] = 2.0
    else:
        face[end + 1 :, 2, 1] = 2.0

    hands = np.tile(
        np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        (12, 1, 1),
    )
    if gloss == "G1":
        hands[start : end + 1, 1, 0] = 2.0
        hands[start : end + 1, 2, 1] = 1.5
    else:
        hands[start : end + 1, 1, 0] = -2.0
        hands[start : end + 1, 2, 1] = -1.5
    return frames, pose, face, hands


@pytest.fixture()
def synthetic_experiment(tmp_path: Path) -> ExperimentConfig:
    data_dir = tmp_path / "synthetic"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.jsonl"
    rows = []
    splits = ["train"] * 24 + ["val"] * 8 + ["test"] * 8
    for idx, split in enumerate(splits):
        gloss = "G1" if idx % 2 == 0 else "G2"
        sense_suffix = "L" if (idx // 2) % 2 == 0 else "R"
        sense = f"{gloss}_{sense_suffix}"
        frames, pose, face, hands = _build_sample_arrays(gloss, sense_suffix, idx)
        rgb_path = data_dir / f"{idx}_rgb.npy"
        landmarks_path = data_dir / f"{idx}_landmarks.npz"
        np.save(rgb_path, frames)
        np.savez(landmarks_path, pose=pose, face=face, hands=hands)
        row = {
            "sample_id": f"sample-{idx}",
            "split": split,
            "sentence_id": f"sent-{idx}",
            "target_gloss": gloss,
            "sense_label": sense,
            "start_frame": 5,
            "end_frame": 6,
            "num_frames": 12,
            "fps": 12.5,
            "signer_id": f"signer-{idx % 3}",
            "rgb_path": str(rgb_path),
            "landmarks_path": str(landmarks_path),
            "metadata": {"hand_occlusion": 0.0},
        }
        rows.append(row)
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")

    return ExperimentConfig(
        data=DataConfig(
            manifest_path=str(manifest_path),
            output_dir=str(tmp_path / "artifacts" / "contextual"),
            frame_size=16,
            max_frames=12,
            train_batch_size=8,
            eval_batch_size=8,
            context_mode="sentence",
            spatial_jitter=0.0,
            blur_probability=0.0,
            temporal_mask_probability=0.0,
            landmark_dropout_probability=0.0,
            normalize_rgb=False,
        ),
        model=ModelConfig(
            baseline_mode="target_context",
            context_encoder="bilstm",
            d_model=32,
            rgb_hidden_dim=32,
            landmark_hidden_dim=16,
            num_heads=4,
            lstm_layers=1,
            dropout=0.0,
            cross_attention=True,
        ),
        train=TrainConfig(
            device="cpu",
            epochs=8,
            learning_rate=0.001,
            warmup_steps=1,
            early_stopping_patience=3,
            bootstrap_iterations=16,
            lambda_gloss=0.3,
            lambda_sense=1.0,
            lambda_triplet=0.1,
        ),
    )
