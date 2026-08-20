from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from salembohm.config import DataConfig
from salembohm.data.landmarks import load_landmarks
from salembohm.data.manifest import load_manifest
from salembohm.data.schema import SampleRecord
from salembohm.data.video import decode_video_to_numpy


@dataclass(slots=True)
class SegmentationSample:
    sample_id: str
    sentence_id: str
    signer_id: str | None
    video_path: str | None
    landmarks_path: str | None
    pose: torch.Tensor
    face: torch.Tensor
    hands: torch.Tensor
    sign_labels: torch.Tensor
    sentence_labels: torch.Tensor
    valid_mask: torch.Tensor
    fps: float


class SignSegmentationDataset(Dataset[dict]):
    def __init__(
        self,
        records: list[SampleRecord],
        config: DataConfig,
        split: str,
        max_len: int = 512,
        enable_augmentation: bool = False,
        fps_aug_min: float = 25.0,
        fps_aug_max: float = 50.0,
        fps_aug_enabled: bool = False,
        frame_dropout_prob: float = 0.0,
        frame_dropout_enabled: bool = False,
        body_part_dropout_prob: float = 0.0,
        body_part_dropout_enabled: bool = False,
        no_face: bool = False,
    ) -> None:
        self.records = records
        self.config = config
        self.split = split
        self.max_len = max_len
        self.enable_augmentation = enable_augmentation and split == "train"
        self.fps_aug_min = fps_aug_min
        self.fps_aug_max = fps_aug_max
        self.fps_aug_enabled = fps_aug_enabled
        self.frame_dropout_prob = frame_dropout_prob
        self.frame_dropout_enabled = frame_dropout_enabled
        self.body_part_dropout_prob = body_part_dropout_prob
        self.body_part_dropout_enabled = body_part_dropout_enabled
        self.no_face = no_face

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        pose, face, hands = self._load_landmarks(record)
        sign_labels, sentence_labels, valid_mask = self._create_labels(record, pose.shape[0])

        pose, face, hands, sign_labels, sentence_labels, valid_mask, aug_fps = self._apply_fps_aug(
            pose, face, hands, sign_labels, sentence_labels, valid_mask, record.fps
        )

        pose, face, hands, sign_labels, sentence_labels, valid_mask = self._apply_frame_dropout(
            pose, face, hands, sign_labels, sentence_labels, valid_mask
        )

        pose, face, hands = self._apply_body_part_dropout(pose, face, hands)

        orig_len = pose.shape[0]
        step = max(1, orig_len // self.max_len)
        indices = torch.linspace(0, orig_len - 1, min(orig_len, self.max_len)).long()
        pose = pose[indices]
        face = face[indices]
        hands = hands[indices]
        sign_labels = sign_labels[indices]
        sentence_labels = sentence_labels[indices]
        valid_mask = valid_mask[indices]

        ground_truth_bounds = None
        if record.sign_starts and record.sign_ends:
            gt_bounds = []
            for s_start, s_end in zip(record.sign_starts, record.sign_ends):
                if s_start >= record.start_frame and s_end <= record.end_frame:
                    local_start = s_start - record.start_frame
                    local_end = s_end - record.start_frame
                    local_start_idx = min(int(local_start * len(indices) / orig_len), len(indices) - 1)
                    local_end_idx = min(int(local_end * len(indices) / orig_len), len(indices) - 1)
                    if local_start_idx <= local_end_idx:
                        gt_bounds.append({"start": local_start_idx, "end": local_end_idx})
            ground_truth_bounds = gt_bounds if gt_bounds else None

        return {
            "sample_id": record.sample_id,
            "sentence_id": record.sentence_id,
            "signer_id": record.signer_id or "",
            "pose": pose,
            "face": face,
            "hands": hands,
            "sign_labels": sign_labels,
            "sentence_labels": sentence_labels,
            "valid_mask": valid_mask,
            "fps": aug_fps if self.fps_aug_enabled else record.fps,
            "ground_truth_bounds": ground_truth_bounds,
        }

    def _apply_frame_dropout(self, pose: torch.Tensor, face: torch.Tensor, hands: torch.Tensor, sign_labels: torch.Tensor, sentence_labels: torch.Tensor, valid_mask: torch.Tensor) -> tuple:
        if not self.enable_augmentation or not self.frame_dropout_enabled:
            return pose, face, hands, sign_labels, sentence_labels, valid_mask

        num_frames = pose.shape[0]
        dropout_mask = torch.rand(num_frames) > self.frame_dropout_prob
        valid_mask = valid_mask & dropout_mask

        return pose, face, hands, sign_labels, sentence_labels, valid_mask

    def _apply_body_part_dropout(self, pose: torch.Tensor, face: torch.Tensor, hands: torch.Tensor) -> tuple:
        if not self.enable_augmentation or not self.body_part_dropout_enabled:
            return pose, face, hands

        if torch.rand(1).item() < self.body_part_dropout_prob:
            num_hands = hands.shape[-1] // 3 if hands.shape[-1] > 0 else 0
            if num_hands > 0:
                hands_left_end = num_hands // 2
                if torch.rand(1).item() < 0.5:
                    hands[:, :hands_left_end] = 0
                else:
                    hands[:, hands_left_end:] = 0

        if torch.rand(1).item() < self.body_part_dropout_prob:
            num_pose = pose.shape[-1]
            if num_pose > 0:
                pose[:, :num_pose // 2] = 0

        return pose, face, hands

    def _apply_fps_aug(self, pose: torch.Tensor, face: torch.Tensor, hands: torch.Tensor, sign_labels: torch.Tensor, sentence_labels: torch.Tensor, valid_mask: torch.Tensor, record_fps: float) -> tuple:
        if not self.enable_augmentation or not self.fps_aug_enabled:
            return pose, face, hands, sign_labels, sentence_labels, valid_mask, record_fps

        aug_fps = torch.FloatTensor(1).uniform_(self.fps_aug_min, self.fps_aug_max).item()
        aug_fps = max(1.0, min(aug_fps, 60.0))

        if abs(record_fps - aug_fps) > 1e-6:
            original_length = pose.shape[0]
            target_length = max(1, int(round(original_length * aug_fps / record_fps)))
            indices = torch.linspace(0, original_length - 1, target_length)
            indices = torch.round(indices).long().clamp(0, original_length - 1)

            pose = pose[indices]
            face = face[indices]
            hands = hands[indices]
            sign_labels = sign_labels[indices]
            sentence_labels = sentence_labels[indices]
            valid_mask = valid_mask[indices]

        return pose, face, hands, sign_labels, sentence_labels, valid_mask, aug_fps

    def _load_landmarks(self, record: SampleRecord) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if record.landmarks_path:
            arrays = load_landmarks(
                record.landmarks_path,
                root_index=self.config.root_landmark_index,
                scale_pair=self.config.scale_pair,
                add_kinematics=self.config.use_kinematics,
                use_advanced_kinematics=self.config.use_advanced_kinematics,
            )
            pose = torch.tensor(arrays.get("pose", np.zeros((record.num_frames, 0), dtype=np.float32)), dtype=torch.float32)
            face = torch.tensor(arrays.get("face", np.zeros((record.num_frames, 0), dtype=np.float32)), dtype=torch.float32) if not self.no_face else torch.zeros(record.num_frames, 0, dtype=torch.float32)
            hands = torch.tensor(arrays.get("hands", np.zeros((record.num_frames, 0), dtype=np.float32)), dtype=torch.float32)
        else:
            pose = torch.zeros(record.num_frames, 0, dtype=torch.float32)
            face = torch.zeros(record.num_frames, 0, dtype=torch.float32)
            hands = torch.zeros(record.num_frames, 0, dtype=torch.float32)

        pose = self._resample_temporal(pose, record.fps)
        face = self._resample_temporal(face, record.fps)
        hands = self._resample_temporal(hands, record.fps)

        return pose, face, hands

    def _create_labels(
        self,
        record: SampleRecord,
        num_frames: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sign_labels = torch.zeros(num_frames, dtype=torch.long)
        sentence_labels = torch.zeros(num_frames, dtype=torch.long)

        start = max(0, min(record.start_frame, num_frames - 1))
        end = max(start, min(record.end_frame, num_frames - 1))

        if hasattr(record, "sign_starts") and hasattr(record, "sign_ends"):
            for s_start, s_end in zip(record.sign_starts, record.sign_ends):
                if s_start >= record.start_frame and s_end <= record.end_frame:
                    local_start = s_start - record.start_frame
                    local_end = s_end - record.start_frame
                    local_start = max(0, min(local_start, num_frames - 1))
                    local_end = max(local_start, min(local_end, num_frames - 1))
                    if local_start <= local_end:
                        sign_labels[local_start] = 1
                        if local_end > local_start:
                            sign_labels[local_start + 1 : local_end + 1] = 2
        else:
            if start <= end:
                sign_labels[start] = 1
                if end > start:
                    sign_labels[start + 1 : end + 1] = 2

        sentence_labels[start] = 1
        if end > start:
            sentence_labels[start + 1 : end + 1] = 2

        valid_mask = torch.ones(num_frames, dtype=torch.bool)
        return sign_labels, sentence_labels, valid_mask

    def _resample_temporal(self, tensor: torch.Tensor, original_fps: float) -> torch.Tensor:
        if original_fps <= 0 or abs(original_fps - self.config.target_fps) < 1e-6:
            return tensor
        original_length = tensor.shape[0]
        target_length = max(1, int(round(original_length * self.config.target_fps / original_fps)))
        indices = torch.linspace(0, original_length - 1, target_length)
        indices = torch.round(indices).long().clamp(0, original_length - 1)
        return tensor.index_select(0, indices)

    def _temporal_jitter(self, pose: torch.Tensor, face: torch.Tensor, hands: torch.Tensor, sign_labels: torch.Tensor, sentence_labels: torch.Tensor, valid_mask: torch.Tensor) -> tuple:
        if not self.enable_augmentation or torch.rand(1).item() > 0.3:
            return pose, face, hands, sign_labels, sentence_labels, valid_mask

        num_frames = pose.shape[0]
        jitter_amount = int(num_frames * 0.1)
        if jitter_amount > 0:
            jitter = torch.randint(-jitter_amount, jitter_amount + 1, (3,))
        else:
            jitter = torch.zeros(3, dtype=torch.long)

        def shift_tensor(tensor: torch.Tensor, offset: int) -> torch.Tensor:
            if offset > 0:
                return torch.nn.functional.pad(tensor[offset:], (0, 0), value=0)
            elif offset < 0:
                return torch.nn.functional.pad(tensor[:offset], (0, 0), value=0)
            return tensor

        pose = shift_tensor(pose, jitter[0].item())
        face = shift_tensor(face, jitter[1].item())
        hands = shift_tensor(hands, jitter[2].item())

        if pose.shape[0] < num_frames:
            pose = torch.nn.functional.pad(pose, (0, 0, 0, num_frames - pose.shape[0]), value=0)
            face = torch.nn.functional.pad(face, (0, 0, 0, num_frames - face.shape[0]), value=0)
            hands = torch.nn.functional.pad(hands, (0, 0, 0, num_frames - hands.shape[0]), value=0)
        elif pose.shape[0] > num_frames:
            pose = pose[:num_frames]
            face = face[:num_frames]
            hands = hands[:num_frames]

        return pose, face, hands, sign_labels, sentence_labels, valid_mask

    def _temporal_scale(self, pose: torch.Tensor, face: torch.Tensor, hands: torch.Tensor, sign_labels: torch.Tensor, sentence_labels: torch.Tensor, valid_mask: torch.Tensor) -> tuple:
        if not self.enable_augmentation or torch.rand(1).item() > 0.3:
            return pose, face, hands, sign_labels, sentence_labels, valid_mask

        scale_factor = torch.FloatTensor(1).uniform_(0.9, 1.1).item()
        num_frames = int(pose.shape[0] * scale_factor)
        num_frames = max(1, min(num_frames, self.max_len))

        indices = torch.linspace(0, pose.shape[0] - 1, num_frames).long()
        pose = pose[indices]
        face = face[indices]
        hands = hands[indices]
        sign_labels = sign_labels[indices]
        sentence_labels = sentence_labels[indices]
        valid_mask = valid_mask[indices]

        return pose, face, hands, sign_labels, sentence_labels, valid_mask


class SegmentationCollator:
    def __call__(self, batch: list[dict]) -> dict:
        max_len = max(item["pose"].shape[0] for item in batch)
        pose_dim = max(item["pose"].shape[-1] for item in batch)
        face_dim = max(item["face"].shape[-1] for item in batch)
        hands_dim = max(item["hands"].shape[-1] for item in batch)

        pose = torch.zeros(len(batch), max_len, pose_dim)
        face = torch.zeros(len(batch), max_len, face_dim)
        hands = torch.zeros(len(batch), max_len, hands_dim)
        sign_labels = torch.zeros(len(batch), max_len, dtype=torch.long)
        sentence_labels = torch.zeros(len(batch), max_len, dtype=torch.long)
        valid_mask = torch.zeros(len(batch), max_len, dtype=torch.bool)

        sample_ids: list[str] = []
        sentence_ids: list[str] = []
        signer_ids: list[str] = []

        for idx, item in enumerate(batch):
            length = item["pose"].shape[0]
            pose[idx, :length, : item["pose"].shape[-1]] = item["pose"]
            face[idx, :length, : item["face"].shape[-1]] = item["face"]
            hands[idx, :length, : item["hands"].shape[-1]] = item["hands"]
            sign_labels[idx, :length] = item["sign_labels"]
            sentence_labels[idx, :length] = item["sentence_labels"]
            valid_mask[idx, :length] = item["valid_mask"]
            sample_ids.append(item["sample_id"])
            sentence_ids.append(item["sentence_id"])
            signer_ids.append(item["signer_id"])

        ground_truth_bounds_list = [item.get("ground_truth_bounds") for item in batch]

        return {
            "sample_id": sample_ids,
            "sentence_id": sentence_ids,
            "signer_id": signer_ids,
            "pose": pose,
            "face": face,
            "hands": hands,
            "sign_labels": sign_labels,
            "sentence_labels": sentence_labels,
            "valid_mask": valid_mask,
            "ground_truth_bounds": ground_truth_bounds_list,
        }