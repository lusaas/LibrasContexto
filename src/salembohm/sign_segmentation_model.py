from __future__ import annotations

import torch
import torch.nn as nn

from salembohm.segmentation import LinearTransformerEncoder


class SignSegmentationCNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.spatial_compress = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.temporal_downsample = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, features = x.shape
        x = self.spatial_compress(x)
        x = x.transpose(1, 2)
        x = self.temporal_downsample(x)
        x = x.transpose(1, 2)
        return x


class BoundaryDetectionHead(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.boundary_features = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.boundary_logits = nn.Linear(d_model // 2, 1)

    def forward(self, temporal_features: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        boundary_feats = self.boundary_features(temporal_features)
        boundary_logits = self.boundary_logits(boundary_feats).squeeze(-1)
        boundary_logits = boundary_logits.masked_fill(~valid_mask, float("-inf"))
        return boundary_logits


class SignSegmentationModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        cnn_hidden_dim: int = 128,
        d_model: int = 384,
        encoder_depth: int = 4,
        num_heads: int = 8,
        num_classes: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.cnn = SignSegmentationCNN(input_dim, cnn_hidden_dim)

        self.proj = nn.Sequential(
            nn.Linear(cnn_hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )

        self.transformer = LinearTransformerEncoder(
            d_model=d_model,
            num_layers=encoder_depth,
            num_heads=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
        )

        self.sign_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        self.sentence_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        self.boundary_head = BoundaryDetectionHead(d_model, dropout)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_boundary: bool = True,
    ) -> dict[str, torch.Tensor]:
        x = self.cnn(x)

        if padding_mask is not None:
            mask_len = x.shape[1]
            if padding_mask.shape[1] > mask_len:
                padding_mask = padding_mask[:, :mask_len]
            elif padding_mask.shape[1] < mask_len:
                pad_len = mask_len - padding_mask.shape[1]
                padding_mask = torch.nn.functional.pad(padding_mask, (0, pad_len), value=True)

        x = self.proj(x)

        x = self.transformer(x, padding_mask)

        sign_logits = self.sign_head(x)
        sentence_logits = self.sentence_head(x)

        result = {
            "sign_logits": sign_logits,
            "sentence_logits": sentence_logits,
            "temporal_features": x,
        }

        if return_boundary and padding_mask is not None:
            valid_mask = ~padding_mask
            boundary_logits = self.boundary_head(x, valid_mask)
            result["boundary_logits"] = boundary_logits

        return result