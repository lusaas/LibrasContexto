from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from salembohm.config import DataConfig
from salembohm.data.landmarks import load_landmarks
from salembohm.data.manifest import load_manifest
from salembohm.data.schema import SampleRecord
from salembohm.data.transforms import (
    landmark_dropout,
    mild_blur,
    random_spatial_jitter,
    resize_frames,
    temporal_mask,
)
from salembohm.data.video import decode_video_to_numpy, load_frame_dir_to_numpy


def build_vocab(values: list[str]) -> dict[str, int]:
    unique = sorted(set(values))
    return {value: idx for idx, value in enumerate(unique)}


@dataclass(slots=True)
class DatasetBundle:
    train: "DisambiguationDataset"
    val: "DisambiguationDataset"
    test: "DisambiguationDataset"
    gloss_to_id: dict[str, int]
    sense_to_id: dict[str, int]
    sense_ids_by_gloss: dict[int, list[int]]
    input_dims: dict[str, int]


class DisambiguationDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: list[SampleRecord],
        *,
        config: DataConfig,
        gloss_to_id: dict[str, int],
        sense_to_id: dict[str, int],
        split: str,
        training: bool,
    ) -> None:
        self.records = [record for record in records if record.split == split]
        self.config = config
        self.gloss_to_id = gloss_to_id
        self.sense_to_id = sense_to_id
        self.training = training

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        rgb = self._load_rgb(record)
        landmarks = self._load_landmarks(record)
        rgb, landmarks, start, end = self._crop_context(record, rgb, landmarks)
        target_mask = torch.zeros(rgb.shape[0], dtype=torch.bool)
        target_mask[start : end + 1] = True
        valid_mask = torch.ones(rgb.shape[0], dtype=torch.bool)

        if self.training:
            rgb = random_spatial_jitter(rgb, self.config.frame_size, self.config.spatial_jitter)
            rgb = mild_blur(rgb, self.config.blur_probability)
            rgb = temporal_mask(rgb, self.config.temporal_mask_probability, self.config.temporal_mask_span)
            landmarks = {
                key: landmark_dropout(value, self.config.landmark_dropout_probability)
                for key, value in landmarks.items()
            }
        else:
            rgb = resize_frames(rgb, self.config.frame_size)

        if self.config.normalize_rgb and rgb.numel():
            mean = torch.tensor(self.config.rgb_mean, dtype=rgb.dtype).view(1, 3, 1, 1)
            std = torch.tensor(self.config.rgb_std, dtype=rgb.dtype).view(1, 3, 1, 1)
            rgb = (rgb - mean) / std

        return {
            "sample_id": record.sample_id,
            "sentence_id": record.sentence_id,
            "signer_id": record.signer_id or "",
            "target_gloss": record.target_gloss,
            "sense_label": record.sense_label,
            "rgb": rgb,
            "pose": landmarks.get("pose", torch.zeros(rgb.shape[0], 0)),
            "face": landmarks.get("face", torch.zeros(rgb.shape[0], 0)),
            "hands": landmarks.get("hands", torch.zeros(rgb.shape[0], 0)),
            "target_mask": target_mask,
            "valid_mask": valid_mask,
            "target_span": torch.tensor([start, end], dtype=torch.long),
            "gloss_id": torch.tensor(self.gloss_to_id[record.target_gloss], dtype=torch.long),
            "sense_id": torch.tensor(self.sense_to_id[record.sense_label], dtype=torch.long),
        }

    def _load_rgb(self, record: SampleRecord) -> torch.Tensor:
        if self.config.use_rgb:
            if record.rgb_path:
                data = np.load(record.rgb_path)
            elif record.frame_dir_path:
                data = load_frame_dir_to_numpy(
                    record.frame_dir_path,
                    resize=(self.config.frame_size, self.config.frame_size),
                )
            elif record.video_path:
                crop = None
                if "bbox" in record.metadata:
                    bbox = record.metadata["bbox"]
                    crop = (bbox["x"], bbox["y"], bbox["width"], bbox["height"])
                data = decode_video_to_numpy(
                    record.video_path,
                    fps=self.config.target_fps,
                    crop=crop,
                    resize=(self.config.frame_size, self.config.frame_size),
                )
            else:
                raise ValueError(f"Sample {record.sample_id} has no rgb source")
            tensor = torch.tensor(data, dtype=torch.float32)
            if tensor.ndim != 4:
                raise ValueError(f"RGB tensor for {record.sample_id} must have shape [T,H,W,C] or [T,C,H,W]")
            if tensor.shape[-1] == 3:
                tensor = tensor.permute(0, 3, 1, 2)
            tensor = tensor / 255.0 if tensor.max() > 1.0 else tensor
        else:
            tensor = torch.zeros(record.num_frames, 3, self.config.frame_size, self.config.frame_size)

        return self._resample_temporal(tensor, record.fps)

    def _load_landmarks(self, record: SampleRecord) -> dict[str, torch.Tensor]:
        if not record.landmarks_path:
            return {}
        arrays = load_landmarks(
            record.landmarks_path,
            root_index=self.config.root_landmark_index,
            scale_pair=self.config.scale_pair,
            add_kinematics=self.config.use_kinematics,
            use_advanced_kinematics=self.config.use_advanced_kinematics,
        )
        return {
            key: self._resample_temporal(torch.tensor(value, dtype=torch.float32), record.fps)
            for key, value in arrays.items()
        }

    def _crop_context(
        self,
        record: SampleRecord,
        rgb: torch.Tensor,
        landmarks: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], int, int]:
        scale = self.config.target_fps / record.fps if record.fps else 1.0
        if rgb.shape[0] == 0:
            raise ValueError(f"Sample {record.sample_id} produced an empty RGB tensor")
        start = int(round(record.start_frame * scale))
        end = int(round(record.end_frame * scale))
        start = max(0, min(start, rgb.shape[0] - 1))
        end = max(start, min(end, rgb.shape[0] - 1))
        if self.config.context_mode == "window":
            clip_start = max(0, start - self.config.left_context)
            clip_end = min(rgb.shape[0] - 1, end + self.config.right_context)
        else:
            clip_start = 0
            clip_end = rgb.shape[0] - 1

        if clip_end - clip_start + 1 > self.config.max_frames:
            if self.config.context_mode == "window":
                clip_end = clip_start + self.config.max_frames - 1
            else:
                target_center = (start + end) // 2
                clip_start = max(0, min(target_center - self.config.max_frames // 2, rgb.shape[0] - self.config.max_frames))
                clip_end = clip_start + self.config.max_frames - 1

        rgb = rgb[clip_start : clip_end + 1]
        cropped_landmarks = {key: value[clip_start : clip_end + 1] for key, value in landmarks.items()}
        start -= clip_start
        end -= clip_start
        start = max(0, min(start, rgb.shape[0] - 1))
        end = max(start, min(end, rgb.shape[0] - 1))
        return rgb, cropped_landmarks, start, end

    def _resample_temporal(self, tensor: torch.Tensor, original_fps: float) -> torch.Tensor:
        if original_fps <= 0 or abs(original_fps - self.config.target_fps) < 1e-6:
            return tensor
        original_length = tensor.shape[0]
        target_length = max(1, int(round(original_length * self.config.target_fps / original_fps)))
        indices = torch.linspace(0, original_length - 1, target_length)
        indices = torch.round(indices).long().clamp(0, original_length - 1)
        return tensor.index_select(0, indices)


class SequenceCollator:
    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(item["rgb"].shape[0] for item in batch)
        rgb_shape = batch[0]["rgb"].shape[1:]
        pose_dim = max(item["pose"].shape[-1] for item in batch)
        face_dim = max(item["face"].shape[-1] for item in batch)
        hands_dim = max(item["hands"].shape[-1] for item in batch)

        rgb = torch.zeros(len(batch), max_len, *rgb_shape)
        pose = torch.zeros(len(batch), max_len, pose_dim)
        face = torch.zeros(len(batch), max_len, face_dim)
        hands = torch.zeros(len(batch), max_len, hands_dim)
        target_mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
        valid_mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
        target_span = torch.zeros(len(batch), 2, dtype=torch.long)
        gloss_ids = torch.zeros(len(batch), dtype=torch.long)
        sense_ids = torch.zeros(len(batch), dtype=torch.long)

        sample_ids: list[str] = []
        sentence_ids: list[str] = []
        signer_ids: list[str] = []
        gloss_labels: list[str] = []
        sense_labels: list[str] = []

        for idx, item in enumerate(batch):
            length = item["rgb"].shape[0]
            rgb[idx, :length] = item["rgb"]
            if item["pose"].numel():
                pose[idx, :length, : item["pose"].shape[-1]] = item["pose"]
            if item["face"].numel():
                face[idx, :length, : item["face"].shape[-1]] = item["face"]
            if item["hands"].numel():
                hands[idx, :length, : item["hands"].shape[-1]] = item["hands"]
            target_mask[idx, :length] = item["target_mask"]
            valid_mask[idx, :length] = item["valid_mask"]
            target_span[idx] = item["target_span"]
            gloss_ids[idx] = item["gloss_id"]
            sense_ids[idx] = item["sense_id"]
            sample_ids.append(item["sample_id"])
            sentence_ids.append(item["sentence_id"])
            signer_ids.append(item["signer_id"])
            gloss_labels.append(item["target_gloss"])
            sense_labels.append(item["sense_label"])

        return {
            "sample_id": sample_ids,
            "sentence_id": sentence_ids,
            "signer_id": signer_ids,
            "target_gloss": gloss_labels,
            "sense_label": sense_labels,
            "rgb": rgb,
            "pose": pose,
            "face": face,
            "hands": hands,
            "target_mask": target_mask,
            "valid_mask": valid_mask,
            "target_span": target_span,
            "gloss_id": gloss_ids,
            "sense_id": sense_ids,
        }


class BalancedGlossSenseBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset: DisambiguationDataset,
        *,
        gloss_to_id: dict[str, int],
        sense_to_id: dict[str, int],
        glosses_per_batch: int,
        samples_per_sense: int,
        seed: int,
    ) -> None:
        self.dataset = dataset
        self.gloss_to_id = gloss_to_id
        self.sense_to_id = sense_to_id
        self.glosses_per_batch = max(1, glosses_per_batch)
        self.samples_per_sense = max(1, samples_per_sense)
        self.seed = seed

        self.indices_by_gloss_and_sense: dict[int, dict[int, list[int]]] = {}
        for index, record in enumerate(dataset.records):
            gloss_id = gloss_to_id[record.target_gloss]
            sense_id = sense_to_id[record.sense_label]
            self.indices_by_gloss_and_sense.setdefault(gloss_id, {}).setdefault(sense_id, []).append(index)

        self.eligible_glosses = sorted(
            gloss_id
            for gloss_id, per_sense in self.indices_by_gloss_and_sense.items()
            if len(per_sense) >= 2
        )
        if not self.eligible_glosses:
            raise ValueError("BalancedGlossSenseBatchSampler requires at least one gloss with two or more senses")
        senses_per_gloss = min(len(self.indices_by_gloss_and_sense[gloss_id]) for gloss_id in self.eligible_glosses)
        self.batch_size = self.glosses_per_batch * self.samples_per_sense * senses_per_gloss
        self.num_batches = max(1, int(np.ceil(len(dataset) / max(self.batch_size, 1))))
        self.epoch = 0

    def __len__(self) -> int:
        return self.num_batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        eligible = np.asarray(self.eligible_glosses, dtype=np.int64)
        for _ in range(self.num_batches):
            replace_gloss = len(eligible) < self.glosses_per_batch
            selected_glosses = rng.choice(eligible, size=self.glosses_per_batch, replace=replace_gloss)
            batch_indices: list[int] = []
            for gloss_id in selected_glosses.tolist():
                per_sense = self.indices_by_gloss_and_sense[int(gloss_id)]
                for sense_id in sorted(per_sense):
                    pool = np.asarray(per_sense[sense_id], dtype=np.int64)
                    replace = len(pool) < self.samples_per_sense
                    chosen = rng.choice(pool, size=self.samples_per_sense, replace=replace)
                    batch_indices.extend(int(index) for index in chosen.tolist())
            rng.shuffle(batch_indices)
            yield batch_indices


def infer_input_dims(dataset: DisambiguationDataset) -> dict[str, int]:
    if not dataset:
        raise ValueError("Cannot infer input dimensions from empty dataset")
    sample = dataset[0]
    return {
        "pose": sample["pose"].shape[-1],
        "face": sample["face"].shape[-1],
        "hands": sample["hands"].shape[-1],
    }


def build_dataset_bundle(config: DataConfig) -> DatasetBundle:
    records = load_manifest(config.manifest_path)
    gloss_to_id = build_vocab([record.target_gloss for record in records])
    sense_to_id = build_vocab([record.sense_label for record in records])
    sense_ids_by_gloss: dict[int, set[int]] = {gloss_id: set() for gloss_id in gloss_to_id.values()}
    for record in records:
        gloss_id = gloss_to_id[record.target_gloss]
        sense_ids_by_gloss[gloss_id].add(sense_to_id[record.sense_label])
    train = DisambiguationDataset(
        records,
        config=config,
        gloss_to_id=gloss_to_id,
        sense_to_id=sense_to_id,
        split=config.train_on_split,
        training=True,
    )
    val = DisambiguationDataset(
        records,
        config=config,
        gloss_to_id=gloss_to_id,
        sense_to_id=sense_to_id,
        split=config.val_on_split,
        training=False,
    )
    test = DisambiguationDataset(
        records,
        config=config,
        gloss_to_id=gloss_to_id,
        sense_to_id=sense_to_id,
        split=config.test_on_split,
        training=False,
    )
    input_dims = infer_input_dims(train if len(train) else val if len(val) else test)
    return DatasetBundle(
        train=train,
        val=val,
        test=test,
        gloss_to_id=gloss_to_id,
        sense_to_id=sense_to_id,
        sense_ids_by_gloss={gloss_id: sorted(sense_ids) for gloss_id, sense_ids in sense_ids_by_gloss.items()},
        input_dims=input_dims,
    )
