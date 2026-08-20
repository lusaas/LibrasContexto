from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml


T = TypeVar("T")


def _coerce_dataclass(cls: type[T], payload: dict[str, Any]) -> T:
    kwargs: dict[str, Any] = {}
    for item in fields(cls):
        if item.name not in payload:
            continue
        value = payload[item.name]
        if is_dataclass(item.type) and isinstance(value, dict):
            kwargs[item.name] = _coerce_dataclass(item.type, value)
        else:
            kwargs[item.name] = value
    return cls(**kwargs)


@dataclass(slots=True)
class DataConfig:
    manifest_path: str
    output_dir: str = "artifacts/default"
    cache_dir: str = ".cache/salembohm"
    target_fps: float = 12.5
    max_frames: int = 96
    context_mode: str = "sentence"
    left_context: int = 24
    right_context: int = 24
    frame_size: int = 64
    num_workers: int = 0
    train_batch_size: int = 8
    eval_batch_size: int = 8
    balanced_sampling: bool = False
    balanced_glosses_per_batch: int = 2
    balanced_samples_per_sense: int = 2
    train_on_split: str = "train"
    val_on_split: str = "val"
    test_on_split: str = "test"
    use_rgb: bool = True
    use_pose: bool = True
    use_face: bool = True
    use_hands: bool = True
    use_kinematics: bool = True
    root_landmark_index: int = 0
    scale_pair: tuple[int, int] | None = (1, 2)
    mask_embedding_dim: int = 16
    spatial_jitter: float = 0.08
    blur_probability: float = 0.1
    temporal_mask_probability: float = 0.15
    temporal_mask_span: int = 4
    landmark_dropout_probability: float = 0.1
    normalize_rgb: bool = True
    rgb_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    rgb_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    use_advanced_kinematics: bool = False


@dataclass(slots=True)
class SegmentationConfig:
    fps_aug_min: float = 25.0
    fps_aug_max: float = 50.0
    fps_aug_enabled: bool = False
    frame_dropout_prob: float = 0.15
    frame_dropout_enabled: bool = False
    body_part_dropout_prob: float = 0.1
    body_part_dropout_enabled: bool = False
    no_face: bool = False
    use_attention_mask: bool = False


@dataclass(slots=True)
class ModelConfig:
    baseline_mode: str = "target_context"
    context_encoder: str = "bilstm"
    attention_architecture: str = "legacy"
    rgb_channels: int = 3
    rgb_backbone: str = "small_cnn"
    rgb_pretrained: bool = False
    rgb_freeze_backbone: bool = False
    rgb_unfreeze_last_block: bool = False
    rgb_hidden_dim: int = 96
    landmark_hidden_dim: int = 64
    d_model: int = 128
    num_heads: int = 4
    transformer_layers: int = 2
    lstm_layers: int = 2
    tcn_layers: int = 3
    tcn_kernel_size: int = 3
    dropout: float = 0.1
    cross_attention: bool = True
    use_target_mask: bool = True
    disable_face_stream: bool = False
    disable_hands_stream: bool = False
    disable_pose_stream: bool = False
    use_face_cnn_encoder: bool = False
    use_advanced_kinematics: bool = False
    use_cross_stream_attention: bool = False
    cross_stream_num_layers: int = 2
    left_context_enabled: bool = True
    right_context_enabled: bool = True
    sense_head_mode: str = "global"
    sense_train_gloss_source: str = "gold"
    sense_eval_gloss_source: str = "predicted"
    gloss_head_weight: float = 0.5
    sense_head_weight: float = 1.0


@dataclass(slots=True)
class TrainConfig:
    seed: int = 13
    device: str = "cpu"
    epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 50
    scheduler: str = "cosine"
    cosine_min_lr: float = 1e-5
    plateau_factor: float = 0.5
    plateau_patience: int = 2
    early_stopping_patience: int = 6
    grad_clip_norm: float | None = 1.0
    lambda_gloss: float = 0.5
    lambda_sense: float = 1.0
    lambda_triplet: float = 0.1
    triplet_margin: float = 0.3
    use_focal_loss: bool = False
    gloss_use_focal_loss: bool = False
    sense_use_focal_loss: bool = False
    focal_gamma: float = 2.0
    monitor_metric: str = "sense_macro_f1"
    bootstrap_iterations: int = 200
    save_predictions: bool = True


@dataclass(slots=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperimentConfig":
        return cls(
            data=_coerce_dataclass(DataConfig, payload.get("data", {})),
            segmentation=_coerce_dataclass(SegmentationConfig, payload.get("segmentation", {})),
            model=_coerce_dataclass(ModelConfig, payload.get("model", {})),
            train=_coerce_dataclass(TrainConfig, payload.get("train", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)