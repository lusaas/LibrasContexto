from __future__ import annotations

import torch
from torch import nn

from salembohm.config import DataConfig, ModelConfig
from salembohm.models.modules import (
    BiLSTMContextEncoder,
    CrossStreamAttention,
    FaceFrameEncoder,
    LandmarkStreamEncoder,
    RGBFrameEncoder,
    TemporalConvEncoder,
    TransformerContextEncoder,
    derive_side_masks,
    masked_mean,
)


class ContextualDisambiguationModel(nn.Module):
    STREAM_NAMES = ("rgb", "face", "hands", "pose")

    def __init__(
        self,
        *,
        model_config: ModelConfig,
        data_config: DataConfig,
        input_dims: dict[str, int],
        num_glosses: int,
        num_senses: int,
        sense_ids_by_gloss: dict[int, list[int]],
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.data_config = data_config
        self.num_glosses = num_glosses
        self.num_senses = num_senses
        self.sense_ids_by_gloss = {int(gloss_id): list(sense_ids) for gloss_id, sense_ids in sense_ids_by_gloss.items()}

        self.rgb_encoder = RGBFrameEncoder(
            in_channels=model_config.rgb_channels,
            hidden_dim=model_config.rgb_hidden_dim,
            out_dim=model_config.d_model,
            dropout=model_config.dropout,
            backbone=model_config.rgb_backbone,
            pretrained=model_config.rgb_pretrained,
            freeze_backbone=model_config.rgb_freeze_backbone,
            unfreeze_last_block=model_config.rgb_unfreeze_last_block,
            input_size=data_config.frame_size,
        )
        self.pose_encoder = LandmarkStreamEncoder(
            0 if model_config.disable_pose_stream else input_dims.get("pose", 0),
            model_config.landmark_hidden_dim,
            model_config.d_model,
            model_config.dropout,
        )
        if model_config.use_face_cnn_encoder:
            self.face_encoder = FaceFrameEncoder(
                landmark_dim=0 if model_config.disable_face_stream else input_dims.get("face", 0),
                hidden_dim=model_config.landmark_hidden_dim,
                out_dim=model_config.d_model,
                dropout=model_config.dropout,
            )
        else:
            self.face_encoder = LandmarkStreamEncoder(
                0 if model_config.disable_face_stream else input_dims.get("face", 0),
                model_config.landmark_hidden_dim,
                model_config.d_model,
                model_config.dropout,
            )
        self.hands_encoder = LandmarkStreamEncoder(
            0 if model_config.disable_hands_stream else input_dims.get("hands", 0),
            model_config.landmark_hidden_dim,
            model_config.d_model,
            model_config.dropout,
        )
        self.mask_embedding = nn.Embedding(2, model_config.d_model)
        self.dropout = nn.Dropout(model_config.dropout)
        self.stream_norms = nn.ModuleDict({name: nn.LayerNorm(model_config.d_model) for name in self.STREAM_NAMES})

        if model_config.use_cross_stream_attention:
            self.cross_stream_attention = CrossStreamAttention(
                d_model=model_config.d_model,
                num_heads=model_config.num_heads,
                dropout=model_config.dropout,
                num_layers=model_config.cross_stream_num_layers,
            )
        else:
            self.cross_stream_attention = None

        if model_config.attention_architecture == "legacy":
            self.context_encoder = self._build_context_encoder()
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=model_config.d_model,
                num_heads=model_config.num_heads,
                dropout=model_config.dropout,
                batch_first=True,
            )
            self.stream_context_encoders = None
            self.stream_cross_attention = None
            self.target_query = None
            self.fusion_norm = nn.LayerNorm(model_config.d_model)
            representation_dim = model_config.d_model * 4
        elif model_config.attention_architecture == "multistream_target_attention":
            self.context_encoder = None
            self.cross_attention = None
            self.stream_context_encoders = nn.ModuleDict(
                {name: self._build_context_encoder() for name in self.STREAM_NAMES}
            )
            self.stream_cross_attention = nn.ModuleDict(
                {
                    name: nn.MultiheadAttention(
                        embed_dim=model_config.d_model,
                        num_heads=model_config.num_heads,
                        dropout=model_config.dropout,
                        batch_first=True,
                    )
                    for name in self.STREAM_NAMES
                }
            )
            self.target_query = nn.Sequential(
                nn.LayerNorm(model_config.d_model),
                nn.Linear(model_config.d_model, model_config.d_model),
                nn.GELU(),
                nn.Dropout(model_config.dropout),
            )
            self.fusion_norm = None
            representation_dim = model_config.d_model * 5
        else:
            raise ValueError(f"Unknown attention architecture: {model_config.attention_architecture}")
        self.representation = nn.Sequential(
            nn.LayerNorm(representation_dim),
            nn.Linear(representation_dim, representation_dim),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
        )
        self.gloss_classifier = nn.Linear(representation_dim, num_glosses)
        if model_config.sense_head_mode == "global":
            self.sense_classifier = nn.Linear(representation_dim, num_senses)
            self.sense_heads = None
        elif model_config.sense_head_mode == "per_gloss_binary":
            self.sense_classifier = None
            self.sense_heads = nn.ModuleDict(
                {
                    str(gloss_id): nn.Linear(representation_dim, len(sense_ids))
                    for gloss_id, sense_ids in self.sense_ids_by_gloss.items()
                }
            )
        else:
            raise ValueError(f"Unknown sense head mode: {model_config.sense_head_mode}")

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        target_mask = batch["target_mask"]
        valid_mask = batch["valid_mask"]
        left_mask, right_mask = derive_side_masks(target_mask, valid_mask)
        stream_embeddings = self._encode_streams(batch, valid_mask)
        if self.model_config.attention_architecture == "legacy":
            embedding, attention, stream_attention, contextualized = self._forward_legacy(
                stream_embeddings,
                valid_mask,
                target_mask,
                left_mask,
                right_mask,
            )
        else:
            embedding, attention, stream_attention, contextualized = self._forward_multistream_target_attention(
                stream_embeddings,
                valid_mask,
                target_mask,
                left_mask,
                right_mask,
            )
        gloss_logits = self.gloss_classifier(embedding)
        sense_logits = self._compute_sense_logits(embedding, gloss_logits, batch)
        return {
            "gloss_logits": gloss_logits,
            "sense_logits": sense_logits,
            "embedding": embedding,
            "attention_weights": attention,
            "stream_attention_weights": stream_attention,
            "context_sequence": contextualized,
        }

    def _build_context_encoder(self) -> nn.Module:
        if self.model_config.context_encoder == "bilstm":
            return BiLSTMContextEncoder(self.model_config.d_model, self.model_config.lstm_layers, self.model_config.dropout)
        if self.model_config.context_encoder == "transformer":
            return TransformerContextEncoder(
                self.model_config.d_model,
                self.model_config.transformer_layers,
                self.model_config.num_heads,
                self.model_config.dropout,
            )
        if self.model_config.context_encoder == "tcn":
            return TemporalConvEncoder(
                self.model_config.d_model,
                self.model_config.tcn_layers,
                self.model_config.tcn_kernel_size,
                self.model_config.dropout,
            )
        raise ValueError(f"Unknown context encoder: {self.model_config.context_encoder}")

    def _encode_streams(
        self,
        batch: dict[str, torch.Tensor],
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        streams = {"rgb": self.rgb_encoder(batch["rgb"])}
        pose_encoded = self.pose_encoder(batch["pose"])
        if pose_encoded.shape[-1]:
            streams["pose"] = pose_encoded
        face_encoded = self.face_encoder(batch["face"])
        if face_encoded.shape[-1]:
            streams["face"] = face_encoded
        hands_encoded = self.hands_encoder(batch["hands"])
        if hands_encoded.shape[-1]:
            streams["hands"] = hands_encoded

        if self.cross_stream_attention is not None:
            streams = self.cross_stream_attention(streams, valid_mask)

        return streams

    def _forward_legacy(
        self,
        stream_embeddings: dict[str, torch.Tensor],
        valid_mask: torch.Tensor,
        target_mask: torch.Tensor,
        left_mask: torch.Tensor,
        right_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        fused = next(iter(stream_embeddings.values())).new_zeros(
            target_mask.shape[0],
            target_mask.shape[1],
            self.model_config.d_model,
        )
        for value in stream_embeddings.values():
            fused += value
        if self.model_config.use_target_mask and self.model_config.baseline_mode != "context_only":
            fused += self.mask_embedding(target_mask.long())

        keep_mask = self._build_keep_mask(valid_mask, target_mask, left_mask, right_mask)
        fused = self.fusion_norm(fused)
        fused = self.dropout(fused)
        fused = fused * keep_mask.unsqueeze(-1)

        contextualized = self.context_encoder(fused, valid_mask)
        contextualized = contextualized * keep_mask.unsqueeze(-1)

        zero = contextualized.new_zeros(contextualized.shape[0], self.model_config.d_model)
        h_left = masked_mean(contextualized, left_mask) if self.model_config.left_context_enabled else zero
        h_target = masked_mean(contextualized, target_mask)
        h_right = masked_mean(contextualized, right_mask) if self.model_config.right_context_enabled else zero
        h_ctx = zero
        attention = contextualized.new_zeros(contextualized.shape[0], contextualized.shape[1])

        if self.model_config.baseline_mode == "context_only":
            h_left = zero
            h_target = zero
            h_right = zero
            h_ctx = masked_mean(contextualized, valid_mask)
        elif self.model_config.baseline_mode == "local_only":
            h_left = zero
            h_right = zero
        elif self.model_config.baseline_mode == "left_context_only":
            h_right = zero
        elif self.model_config.baseline_mode == "right_context_only":
            h_left = zero
        elif self.model_config.cross_attention:
            attn_out, attn_weights = self.cross_attention(
                h_target.unsqueeze(1),
                contextualized,
                contextualized,
                key_padding_mask=~valid_mask,
                need_weights=True,
                average_attn_weights=False,
            )
            h_ctx = attn_out.squeeze(1)
            attention = attn_weights.mean(dim=1).squeeze(1)

        embedding = self.representation(torch.cat([h_left, h_target, h_right, h_ctx], dim=-1))
        stream_attention = {name: attention.clone() for name in self.STREAM_NAMES}
        return embedding, attention, stream_attention, contextualized

    def _forward_multistream_target_attention(
        self,
        stream_embeddings: dict[str, torch.Tensor],
        valid_mask: torch.Tensor,
        target_mask: torch.Tensor,
        left_mask: torch.Tensor,
        right_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        memory_mask = self._build_stream_memory_mask(valid_mask, target_mask, left_mask, right_mask)
        query_mask = target_mask if self.model_config.baseline_mode != "context_only" else memory_mask
        reference = next(iter(stream_embeddings.values()))
        zero_context = reference.new_zeros(reference.shape[0], self.model_config.d_model)
        zero_attention = reference.new_zeros(reference.shape[0], reference.shape[1])

        contextualized_streams: dict[str, torch.Tensor] = {}
        attention_by_stream: dict[str, torch.Tensor] = {name: zero_attention.clone() for name in self.STREAM_NAMES}
        query_source = reference.new_zeros(reference.shape[0], reference.shape[1], self.model_config.d_model)

        for name, value in stream_embeddings.items():
            if self.model_config.use_target_mask and self.model_config.baseline_mode != "context_only":
                value = value + self.mask_embedding(target_mask.long())
            normalized = self.stream_norms[name](value)
            normalized = self.dropout(normalized)
            normalized = normalized * memory_mask.unsqueeze(-1)
            contextualized = self.stream_context_encoders[name](normalized, memory_mask)
            contextualized_streams[name] = contextualized * memory_mask.unsqueeze(-1)
            query_source += normalized

        target_query = masked_mean(query_source, query_mask)
        target_query = self.target_query(target_query)

        contexts: dict[str, torch.Tensor] = {}
        active_attentions: list[torch.Tensor] = []
        for name in self.STREAM_NAMES:
            if name not in contextualized_streams:
                contexts[name] = zero_context
                continue
            sequence = contextualized_streams[name]
            if self.model_config.cross_attention:
                attn_out, attn_weights = self.stream_cross_attention[name](
                    target_query.unsqueeze(1),
                    sequence,
                    sequence,
                    key_padding_mask=~memory_mask,
                    need_weights=True,
                    average_attn_weights=False,
                )
                contexts[name] = attn_out.squeeze(1)
                weights = attn_weights.mean(dim=1).squeeze(1) * memory_mask.float()
                attention_by_stream[name] = weights
                active_attentions.append(weights)
            else:
                contexts[name] = masked_mean(sequence, memory_mask)
                attention_by_stream[name] = memory_mask.float()
                active_attentions.append(attention_by_stream[name])

        attention = torch.stack(active_attentions, dim=0).mean(dim=0) if active_attentions else zero_attention
        active_sequences = list(contextualized_streams.values())
        contextualized = (
            torch.stack(active_sequences, dim=0).mean(dim=0)
            if active_sequences
            else reference.new_zeros(reference.shape[0], reference.shape[1], self.model_config.d_model)
        )
        embedding = self.representation(
            torch.cat(
                [
                    target_query,
                    contexts["rgb"],
                    contexts["face"],
                    contexts["hands"],
                    contexts["pose"],
                ],
                dim=-1,
            )
        )
        return embedding, attention, attention_by_stream, contextualized

    def _build_keep_mask(
        self,
        valid_mask: torch.Tensor,
        target_mask: torch.Tensor,
        left_mask: torch.Tensor,
        right_mask: torch.Tensor,
    ) -> torch.Tensor:
        mode = self.model_config.baseline_mode
        if mode == "local_only":
            return target_mask.float()
        if mode == "left_context_only":
            return (target_mask | left_mask).float()
        if mode == "right_context_only":
            return (target_mask | right_mask).float()
        return valid_mask.float()

    def _build_stream_memory_mask(
        self,
        valid_mask: torch.Tensor,
        target_mask: torch.Tensor,
        left_mask: torch.Tensor,
        right_mask: torch.Tensor,
    ) -> torch.Tensor:
        mode = self.model_config.baseline_mode
        if mode == "context_only":
            mask = valid_mask
        elif mode == "local_only":
            mask = target_mask
        elif mode == "left_context_only":
            mask = target_mask | left_mask
        elif mode == "right_context_only":
            mask = target_mask | right_mask
        else:
            mask = target_mask.clone()
            if self.model_config.left_context_enabled:
                mask = mask | left_mask
            if self.model_config.right_context_enabled:
                mask = mask | right_mask
        return mask & valid_mask

    def _compute_sense_logits(
        self,
        embedding: torch.Tensor,
        gloss_logits: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if self.model_config.sense_head_mode == "global":
            return self.sense_classifier(embedding)
        routed_gloss_ids = self._select_routed_gloss_ids(gloss_logits, batch)
        sense_logits = embedding.new_full((embedding.shape[0], self.num_senses), -1e9)
        for gloss_id in routed_gloss_ids.unique(sorted=True).tolist():
            gloss_id = int(gloss_id)
            mask = routed_gloss_ids == gloss_id
            if not mask.any():
                continue
            local_logits = self.sense_heads[str(gloss_id)](embedding[mask])
            gloss_sense_ids = self.sense_ids_by_gloss[gloss_id]
            routed_logits = sense_logits[mask]
            routed_logits[:, gloss_sense_ids] = local_logits
            sense_logits[mask] = routed_logits
        return sense_logits

    def _select_routed_gloss_ids(
        self,
        gloss_logits: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        source = (
            self.model_config.sense_train_gloss_source
            if self.training
            else self.model_config.sense_eval_gloss_source
        )
        if source == "gold":
            return batch["gloss_id"]
        if source == "predicted":
            return gloss_logits.argmax(dim=-1)
        raise ValueError(f"Unknown sense gloss source: {source}")
