from __future__ import annotations

from collections import Counter

import torch
import torch.nn.functional as F

from salembohm.config import TrainConfig
from salembohm.data.dataset import DisambiguationDataset


def compute_class_weights(dataset: DisambiguationDataset, key: str) -> torch.Tensor:
    values = [getattr(record, key) for record in dataset.records]
    if key == "target_gloss":
        mapping = dataset.gloss_to_id
    else:
        mapping = dataset.sense_to_id
    counts = Counter(values)
    total = sum(counts.values())
    weights = torch.ones(len(mapping), dtype=torch.float32)
    for label, idx in mapping.items():
        frequency = counts.get(label, 1)
        weights[idx] = total / (len(mapping) * frequency)
    return weights


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, reduction="none", weight=class_weights)
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def hard_triplet_loss(
    embeddings: torch.Tensor,
    gloss_targets: torch.Tensor,
    sense_targets: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    if embeddings.shape[0] < 3:
        return embeddings.new_tensor(0.0)
    normalized = F.normalize(embeddings, dim=-1)
    distances = torch.cdist(normalized, normalized, p=2)
    losses = []
    for anchor in range(embeddings.shape[0]):
        same_gloss = gloss_targets == gloss_targets[anchor]
        same_sense = sense_targets == sense_targets[anchor]
        positive_mask = same_gloss & same_sense
        positive_mask[anchor] = False
        negative_mask = same_gloss & ~same_sense
        if not positive_mask.any() or not negative_mask.any():
            continue
        hardest_positive = distances[anchor][positive_mask].max()
        hardest_negative = distances[anchor][negative_mask].min()
        losses.append(F.relu(hardest_positive - hardest_negative + margin))
    if not losses:
        return embeddings.new_tensor(0.0)
    return torch.stack(losses).mean()


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: TrainConfig,
    *,
    gloss_weights: torch.Tensor | None = None,
    sense_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    gloss_targets = batch["gloss_id"]
    sense_targets = batch["sense_id"]
    use_gloss_focal = config.use_focal_loss or config.gloss_use_focal_loss
    use_sense_focal = config.use_focal_loss or config.sense_use_focal_loss
    if use_gloss_focal:
        gloss_loss = focal_cross_entropy(outputs["gloss_logits"], gloss_targets, gamma=config.focal_gamma, class_weights=gloss_weights)
    else:
        gloss_loss = F.cross_entropy(outputs["gloss_logits"], gloss_targets, weight=gloss_weights)
    if use_sense_focal:
        sense_loss = focal_cross_entropy(outputs["sense_logits"], sense_targets, gamma=config.focal_gamma, class_weights=sense_weights)
    else:
        sense_loss = F.cross_entropy(outputs["sense_logits"], sense_targets, weight=sense_weights)

    triplet = hard_triplet_loss(outputs["embedding"], gloss_targets, sense_targets, config.triplet_margin)
    total = (
        config.lambda_gloss * gloss_loss
        + config.lambda_sense * sense_loss
        + config.lambda_triplet * triplet
    )
    return {
        "loss": total,
        "gloss_loss": gloss_loss.detach(),
        "sense_loss": sense_loss.detach(),
        "triplet_loss": triplet.detach(),
    }
