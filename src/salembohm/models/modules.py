from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def masked_mean(sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.float().unsqueeze(-1)
    denom = weights.sum(dim=1).clamp_min(1.0)
    return (sequence * weights).sum(dim=1) / denom


def derive_side_masks(target_mask: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, steps = target_mask.shape
    positions = torch.arange(steps, device=target_mask.device).unsqueeze(0).expand(batch, -1)
    start = target_mask.float().argmax(dim=1)
    end = steps - 1 - target_mask.flip(dims=(1,)).float().argmax(dim=1)
    left = valid_mask & (positions < start.unsqueeze(1))
    right = valid_mask & (positions > end.unsqueeze(1))
    return left, right


class RGBFrameEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float,
        *,
        backbone: str = "small_cnn",
        pretrained: bool = False,
        freeze_backbone: bool = False,
        unfreeze_last_block: bool = False,
        input_size: int = 64,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.input_size = input_size
        if backbone == "small_cnn":
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            feature_dim = hidden_dim
        elif backbone == "resnet18":
            try:
                from torchvision import models
            except ModuleNotFoundError as exc:
                raise RuntimeError("rgb_backbone='resnet18' requires torchvision to be installed") from exc
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
            self.net = nn.Sequential(*list(model.children())[:-1])
            feature_dim = model.fc.in_features
            if freeze_backbone:
                for parameter in self.net.parameters():
                    parameter.requires_grad = False
                if unfreeze_last_block:
                    for parameter in self.net[7].parameters():
                        parameter.requires_grad = True
        elif backbone == "resnet34":
            try:
                from torchvision import models
            except ModuleNotFoundError as exc:
                raise RuntimeError("rgb_backbone='resnet34' requires torchvision to be installed") from exc
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            model = models.resnet34(weights=weights)
            self.net = nn.Sequential(*list(model.children())[:-1])
            feature_dim = model.fc.in_features
            if freeze_backbone:
                for parameter in self.net.parameters():
                    parameter.requires_grad = False
                if unfreeze_last_block:
                    for parameter in self.net[7].parameters():
                        parameter.requires_grad = True
        elif backbone == "resnet50":
            try:
                from torchvision import models
            except ModuleNotFoundError as exc:
                raise RuntimeError("rgb_backbone='resnet50' requires torchvision to be installed") from exc
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
            self.net = nn.Sequential(*list(model.children())[:-1])
            feature_dim = model.fc.in_features
            if freeze_backbone:
                for parameter in self.net.parameters():
                    parameter.requires_grad = False
                if unfreeze_last_block:
                    for parameter in self.net[7].parameters():
                        parameter.requires_grad = True
        elif backbone.startswith("efficientnet_"):
            try:
                from torchvision import models
            except ModuleNotFoundError as exc:
                raise RuntimeError(f"rgb_backbone='{backbone}' requires torchvision to be installed") from exc
            weight_map = {
                "efficientnet_b0": models.EfficientNet_B0_Weights,
                "efficientnet_b2": models.EfficientNet_B2_Weights,
            }
            weights_cls = weight_map.get(backbone)
            weights = weights_cls.DEFAULT if weights_cls and pretrained else None
            model = getattr(models, backbone)(weights=weights)
            self.net = nn.Sequential(*list(model.children())[:-1])
            if freeze_backbone:
                for parameter in self.net.parameters():
                    parameter.requires_grad = False
                if unfreeze_last_block:
                    for parameter in self.net[-1].parameters():
                        parameter.requires_grad = True
        elif backbone.startswith("mobilenet_v3"):
            try:
                from torchvision import models
            except ModuleNotFoundError as exc:
                raise RuntimeError(f"rgb_backbone='{backbone}' requires torchvision to be installed") from exc
            weight_map = {
                "mobilenet_v3_small": models.MobileNet_V3_Small_Weights,
                "mobilenet_v3_large": models.MobileNet_V3_Large_Weights,
            }
            weights_cls = weight_map.get(backbone)
            weights = weights_cls.DEFAULT if weights_cls and pretrained else None
            model = getattr(models, backbone)(weights=weights)
            self.net = nn.Sequential(*list(model.children())[:-1])
            if freeze_backbone:
                for parameter in self.net.parameters():
                    parameter.requires_grad = False
                if unfreeze_last_block:
                    for parameter in self.net[-1].parameters():
                        parameter.requires_grad = True
        elif backbone.startswith("densenet"):
            try:
                from torchvision import models
            except ModuleNotFoundError as exc:
                raise RuntimeError(f"rgb_backbone='{backbone}' requires torchvision to be installed") from exc
            weight_map = {
                "densenet121": models.DenseNet121_Weights,
                "densenet169": models.DenseNet169_Weights,
                "densenet201": models.DenseNet201_Weights,
            }
            weights_cls = weight_map.get(backbone)
            weights = weights_cls.DEFAULT if weights_cls and pretrained else None
            dense_net = getattr(models, backbone)(weights=weights)
            self.features_net = dense_net.features
            self.pool_net = nn.AdaptiveAvgPool2d((1, 1))
            self.net = nn.Sequential(
                dense_net.features,
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            if freeze_backbone:
                for parameter in self.features_net.parameters():
                    parameter.requires_grad = False
                if unfreeze_last_block:
                    for parameter in self.features_net[-1].parameters():
                        parameter.requires_grad = True
        else:
            raise ValueError(f"Unknown rgb backbone: {backbone}")

        self.dropout = nn.Dropout(dropout)
        dummy = torch.zeros(1, in_channels, input_size, input_size)
        with torch.no_grad():
            dummy_out = self.net(dummy).flatten(1)
        self._raw_feature_dim = dummy_out.shape[1]
        self.proj = nn.Linear(self._raw_feature_dim, out_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        batch, steps, channels, height, width = frames.shape
        encoded = self.net(frames.reshape(batch * steps, channels, height, width)).flatten(1)
        encoded = self.dropout(encoded)
        encoded = self.proj(encoded)
        return encoded.reshape(batch, steps, -1)


class LandmarkStreamEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.enabled = input_dim > 0
        if self.enabled:
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not self.enabled or features.shape[-1] == 0:
            return torch.zeros(*features.shape[:-1], 0, device=features.device, dtype=features.dtype)
        return self.net(features)


class FaceFrameEncoder(nn.Module):
    """Face encoder that processes face landmarks with multi-scale 1D convolutions.

    Uses multiple kernel sizes to capture facial expression patterns at different temporal scales.
    Preserves sequence structure [batch, steps, features] like LandmarkStreamEncoder.
    """

    def __init__(
        self,
        landmark_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.enabled = landmark_dim > 0

        if self.enabled:
            self.landmark_norm = nn.LayerNorm(landmark_dim)

            self.input_proj = nn.Sequential(
                nn.Linear(landmark_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.conv1 = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.conv2 = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.conv3 = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.fusion_proj = nn.Sequential(
                nn.Linear(hidden_dim * 3, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self._output_dim = out_dim
        else:
            self._output_dim = 0

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        if not self.enabled or landmarks.shape[-1] == 0:
            return torch.zeros(*landmarks.shape[:-1], self._output_dim, device=landmarks.device, dtype=landmarks.dtype)

        x = self.landmark_norm(landmarks)

        x = self.input_proj(x)

        x = x.transpose(1, 2)

        out1 = self.conv1(x)
        out2 = self.conv2(x)
        out3 = self.conv3(x)

        out1 = out1.transpose(1, 2)
        out2 = out2.transpose(1, 2)
        out3 = out3.transpose(1, 2)

        x = torch.cat([out1, out2, out3], dim=-1)

        x = self.fusion_proj(x)

        return x


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class BiLSTMContextEncoder(nn.Module):
    def __init__(self, d_model: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        lengths = valid_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        return self.proj(out)


class TemporalConvEncoder(nn.Module):
    def __init__(self, d_model: int, layers: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        blocks = []
        for _ in range(layers):
            blocks.extend(
                [
                    nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
        self.net = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        y = self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(y) * valid_mask.unsqueeze(-1)


class TransformerContextEncoder(nn.Module):
    def __init__(self, d_model: int, layers: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.positional = SinusoidalPositionalEncoding(d_model)
        self.encoder = nn.TransformerEncoder(block, num_layers=layers)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x = self.positional(x)
        return self.encoder(x, src_key_padding_mask=~valid_mask)


class CrossStreamAttention(nn.Module):
    """Allow streams to attend to each other.

    Each stream can attend to all other streams, learning inter-dependencies.
    This helps capture relationships like "hands interacting with face" or
    "pose influencing RGB features".
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                f"attn_{stream}": nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                for stream in ("rgb", "face", "hands", "pose")
            })
            for _ in range(num_layers)
        ])

        self_norms = {}
        ffn_norms = {}
        ffns = {}
        for stream in ("rgb", "face", "hands", "pose"):
            self_norms[stream] = nn.LayerNorm(d_model)
            ffn_norms[stream] = nn.LayerNorm(d_model)
            ffns[stream] = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )

        self.self_norms = nn.ModuleDict(self_norms)
        self.ffn_norms = nn.ModuleDict(ffn_norms)
        self.ffns = nn.ModuleDict(ffns)

    def forward(
        self,
        stream_embeddings: dict[str, torch.Tensor],
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            stream_embeddings: dict of [B, T, D] tensors
            valid_mask: [B, T] bool tensor (optional, for padding mask)

        Returns:
            dict of refined tensors [B, T, D] with cross-stream information
        """
        outputs = dict(stream_embeddings)

        for layer_idx in range(self.num_layers):
            new_outputs = {}
            stream_names = list(outputs.keys())
            seq_len = outputs[stream_names[0]].shape[1]

            for target_stream in stream_names:
                target = outputs[target_stream]
                other_streams = [outputs[s] for s in stream_names if s != target_stream]

                if not other_streams:
                    new_outputs[target_stream] = target
                    continue

                other_concat = torch.cat(other_streams, dim=1)

                key_padding_mask = None
                if valid_mask is not None:
                    num_other = len(other_streams)
                    repeated_mask = valid_mask.unsqueeze(1).expand(-1, num_other, -1).reshape(-1, seq_len * num_other)
                    key_padding_mask = ~repeated_mask

                attn_out, _ = self.layers[layer_idx][f"attn_{target_stream}"](
                    target,
                    other_concat,
                    other_concat,
                    key_padding_mask=key_padding_mask,
                    average_attn_weights=False,
                )

                target = self.self_norms[target_stream](target + attn_out)
                target = self.ffn_norms[target_stream](target + self.ffns[target_stream](target))
                new_outputs[target_stream] = target

            outputs = new_outputs

        return outputs
