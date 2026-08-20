from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.enabled = False

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from salembohm.config import DataConfig
from salembohm.data.manifest import load_manifest
from salembohm.data.schema import SampleRecord
from salembohm.data.segmentation_dataset import SegmentationCollator, SignSegmentationDataset
from salembohm.sign_segmentation_model import SignSegmentationModel
from salembohm.utils.io import ensure_dir, write_json
from salembohm.utils.seed import seed_everything


LABEL_B = 1
LABEL_I = 2
LABEL_O = 0


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_probs.transpose(1, 2), targets, reduction="none")
        probs = torch.softmax(logits, dim=-1)
        probs_t = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        focal_weight = (1 - probs_t) ** self.gamma
        if self.alpha > 0:
            alpha_t = torch.where(targets > 0, self.alpha, 1 - self.alpha)
            focal_weight = alpha_t * focal_weight
        loss = focal_weight * nll
        if mask is not None:
            loss = (loss * mask.float()).sum() / mask.sum().clamp_min(1)
        return loss.mean()


def dice_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, num_classes: int) -> torch.Tensor:
    dice_sum = 0.0
    for c in range(num_classes):
        pred_c = pred[:, :, c]
        target_c = (target == c).float()
        intersection = (pred_c * target_c * mask.float()).sum()
        pred_sum = (pred_c * mask.float()).sum()
        target_sum = (target_c * mask.float()).sum()
        dice_sum += (2 * intersection + 1e-7) / (pred_sum + target_sum + 1e-7)
    return 1 - dice_sum / num_classes


def boundary_aware_loss(
    sign_logits: torch.Tensor,
    sign_labels: torch.Tensor,
    valid_mask: torch.Tensor,
    boundary_weight: float = 3.0,
) -> torch.Tensor:
    log_probs = F.log_softmax(sign_logits, dim=-1)
    nll = F.nll_loss(log_probs.transpose(1, 2), sign_labels, reduction="none")

    mask = valid_mask.float()
    base_loss = (nll * mask).sum() / mask.sum().clamp_min(1)

    boundary_mask = (sign_labels == 1).float() * mask
    if boundary_mask.sum() > 0:
        boundary_nll = nll * boundary_mask
        boundary_loss = boundary_nll.sum() / boundary_mask.sum()
        if torch.isfinite(boundary_loss):
            base_loss = base_loss + boundary_weight * boundary_loss

    inside_mask = (sign_labels == 2).float() * mask
    if inside_mask.sum() > 0:
        inside_nll = nll * inside_mask
        inside_loss = inside_nll.sum() / inside_mask.sum()
        if torch.isfinite(inside_loss):
            base_loss = base_loss + 0.5 * inside_loss

    return base_loss if torch.isfinite(base_loss) else torch.tensor(0.0, device=sign_logits.device)


def length_penalty_loss(
    sign_logits: torch.Tensor,
    sign_labels: torch.Tensor,
    valid_mask: torch.Tensor,
    length_weight: float = 0.5,
) -> torch.Tensor:
    pred_probs = torch.softmax(sign_logits, dim=-1)

    pred_lengths = []
    target_lengths = []
    batch_size, seq_len, _ = sign_logits.shape

    for i in range(batch_size):
        pred_inside = pred_probs[i, :, 2] > pred_probs[i, :, 0]
        target_inside = sign_labels[i] == 2

        pred_lens = []
        in_sign = False
        count = 0
        for j in range(seq_len):
            if valid_mask[i, j]:
                if pred_inside[j]:
                    count += 1
                    in_sign = True
                elif in_sign:
                    pred_lens.append(count)
                    count = 0
                    in_sign = False
        if in_sign:
            pred_lens.append(count)
        if pred_lens:
            pred_lengths.extend(pred_lens)

        target_lens = []
        in_sign = False
        count = 0
        for j in range(seq_len):
            if valid_mask[i, j]:
                if target_inside[j]:
                    count += 1
                    in_sign = True
                elif in_sign:
                    target_lens.append(count)
                    count = 0
                    in_sign = False
        if in_sign:
            target_lens.append(count)
        if target_lens:
            target_lengths.extend(target_lens)

    if pred_lengths and target_lengths and len(pred_lengths) == len(target_lengths):
        pred_t = torch.tensor(pred_lengths, device=sign_logits.device).float()
        target_t = torch.tensor(target_lengths, device=sign_logits.device).float()
        length_diff = torch.abs(pred_t - target_t).mean()
        return length_weight * length_diff

    return torch.tensor(0.0, device=sign_logits.device)


def boundary_head_loss(
    boundary_logits: torch.Tensor,
    sign_labels: torch.Tensor,
    valid_mask: torch.Tensor,
    weight: float = 1.0,
) -> torch.Tensor:
    boundary_targets = (sign_labels == 1).float()
    valid = valid_mask.float()
    loss = F.binary_cross_entropy_with_logits(boundary_logits, boundary_targets, reduction="none")
    loss = (loss * valid).sum() / valid.sum().clamp_min(1)
    return weight * loss


def segmentation_loss(
    sign_logits: torch.Tensor,
    sentence_logits: torch.Tensor,
    sign_labels: torch.Tensor,
    sentence_labels: torch.Tensor,
    valid_mask: torch.Tensor,
    dice_weight: float = 1.5,
    boundary_weight: float = 3.0,
    length_weight: float = 0.5,
    focal_weight: float = 3.0,
    boundary_head_weight: float = 1.0,
    boundary_logits: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    mask = valid_mask.float()

    sign_loss = F.cross_entropy(sign_logits.transpose(1, 2), sign_labels, reduction="none")
    sign_loss = (sign_loss * mask).sum() / mask.sum().clamp_min(1)

    sentence_loss = F.cross_entropy(sentence_logits.transpose(1, 2), sentence_labels, reduction="none")
    sentence_loss = (sentence_loss * mask).sum() / mask.sum().clamp_min(1)

    sign_probs = torch.softmax(sign_logits, dim=-1)
    sign_dice = dice_loss(sign_probs, sign_labels, valid_mask, sign_logits.shape[-1])
    sentence_dice = dice_loss(torch.softmax(sentence_logits, dim=-1), sentence_labels, valid_mask, sentence_logits.shape[-1])

    boundary_loss = boundary_aware_loss(sign_logits, sign_labels, valid_mask, boundary_weight)
    length_loss = length_penalty_loss(sign_logits, sign_labels, valid_mask, length_weight)

    total_loss = focal_weight * sign_loss + sentence_loss + dice_weight * (sign_dice + sentence_dice) + boundary_loss + length_loss

    if boundary_logits is not None:
        bnd_loss = boundary_head_loss(boundary_logits, sign_labels, valid_mask, boundary_head_weight)
        total_loss = total_loss + bnd_loss
        boundary_loss = bnd_loss

    return {
        "loss": total_loss,
        "sign_focal": sign_loss,
        "sentence_loss": sentence_loss,
        "sign_dice": sign_dice,
        "sentence_dice": sentence_dice,
        "boundary_loss": boundary_loss,
        "length_loss": length_loss,
    }


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=device.type == "cuda")
        elif isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
            moved[key] = [v.to(device, non_blocking=device.type == "cuda") for v in value]
        else:
            moved[key] = value
    return moved


def train_segmentation_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    dice_weight: float = 1.5,
    boundary_weight: float = 3.0,
    length_weight: float = 0.5,
) -> dict[str, float]:
    model.train()
    losses = {"loss": 0.0, "sign_focal": 0.0, "sentence_loss": 0.0, "boundary_loss": 0.0, "length_loss": 0.0}
    steps = 0

    for batch in dataloader:
        prepared = move_batch_to_device(batch, device)
        pose = prepared["pose"]
        padding_mask = ~prepared["valid_mask"]

        combined = pose
        if prepared["face"].shape[-1] > 0:
            combined = torch.cat([combined, prepared["face"]], dim=-1)
        if prepared["hands"].shape[-1] > 0:
            combined = torch.cat([combined, prepared["hands"]], dim=-1)

        outputs = model(combined, padding_mask)

        out_len = outputs["sign_logits"].shape[1]
        sign_labels = prepared["sign_labels"][:, :out_len]
        sentence_labels = prepared["sentence_labels"][:, :out_len]
        valid_mask = prepared["valid_mask"][:, :out_len]

        boundary_logits = outputs.get("boundary_logits")
        if boundary_logits is not None:
            boundary_logits = boundary_logits[:, :out_len]

        loss_dict = segmentation_loss(
            outputs["sign_logits"],
            outputs["sentence_logits"],
            sign_labels,
            sentence_labels,
            valid_mask,
            dice_weight,
            boundary_weight,
            length_weight,
            boundary_logits=boundary_logits,
        )

        optimizer.zero_grad(set_to_none=True)
        loss_dict["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for key in losses:
            val = float(loss_dict[key].detach())
            if not torch.isfinite(loss_dict[key]):
                val = 0.0
            losses[key] += val
        steps += 1

    return {key: value / steps for key, value in losses.items()}


def evaluate_segmentation(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 3,
    compute_boundary_metrics: bool = False,
    use_attention_mask: bool = True,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0

    sign_preds_all: list[torch.Tensor] = []
    sign_labels_all: list[torch.Tensor] = []
    sign_probs_all: list[torch.Tensor] = []
    sign_mask_all: list[torch.Tensor] = []

    sentence_preds_all: list[torch.Tensor] = []
    sentence_labels_all: list[torch.Tensor] = []
    sentence_probs_all: list[torch.Tensor] = []
    sentence_mask_all: list[torch.Tensor] = []

    total_boundary_iou = 0.0
    total_onset_edit_dist = 0.0
    boundary_count = 0

    with torch.no_grad():
        for batch in dataloader:
            prepared = move_batch_to_device(batch, device)
            pose = prepared["pose"]
            padding_mask = ~prepared["valid_mask"] if use_attention_mask else None

            if prepared["face"].shape[-1] > 0:
                pose = torch.cat([pose, prepared["face"]], dim=-1)
            if prepared["hands"].shape[-1] > 0:
                pose = torch.cat([pose, prepared["hands"]], dim=-1)

            outputs = model(pose, padding_mask)

            out_len = outputs["sign_logits"].shape[1]
            sign_labels = prepared["sign_labels"][:, :out_len]
            sentence_labels = prepared["sentence_labels"][:, :out_len]
            valid_mask = prepared["valid_mask"][:, :out_len]

            boundary_logits = outputs.get("boundary_logits")
            if boundary_logits is not None:
                boundary_logits = boundary_logits[:, :out_len]

            loss_dict = segmentation_loss(
                outputs["sign_logits"],
                outputs["sentence_logits"],
                sign_labels,
                sentence_labels,
                valid_mask,
                boundary_logits=boundary_logits,
            )
            total_loss += float(loss_dict["loss"])

            mask = valid_mask
            sign_probs = torch.softmax(outputs["sign_logits"], dim=-1)
            sign_preds = outputs["sign_logits"].argmax(dim=-1)
            sentence_probs = torch.softmax(outputs["sentence_logits"], dim=-1)
            sentence_preds = outputs["sentence_logits"].argmax(dim=-1)

            out_len = min(sign_preds.shape[1], sign_labels.shape[1])
            sign_preds_all.append(sign_preds[:, :out_len].cpu())
            sign_labels_all.append(sign_labels[:, :out_len].cpu())
            sign_probs_all.append(sign_probs[:, :out_len].cpu())
            sign_mask_all.append(mask[:, :out_len].cpu())

            sentence_preds_all.append(sentence_preds[:, :out_len].cpu())
            sentence_labels_all.append(sentence_labels[:, :out_len].cpu())
            sentence_probs_all.append(sentence_probs[:, :out_len].cpu())
            sentence_mask_all.append(mask[:, :out_len].cpu())

            if compute_boundary_metrics and "ground_truth_bounds" in prepared:
                gt_bounds_list = prepared["ground_truth_bounds"]
                for i in range(outputs["sign_logits"].shape[0]):
                    pred_bounds = find_sign_boundaries(
                        outputs["sign_logits"][i],
                        mask[i],
                        threshold=0.5,
                    )
                    gt_bounds = gt_bounds_list[i]
                    if gt_bounds:
                        pred_tuples = [(b["start"], b["end"]) for b in pred_bounds]
                        gt_tuples = [(b["start"], b["end"]) for b in gt_bounds]
                        total_boundary_iou += compute_boundary_iou(pred_tuples, gt_tuples, outputs["sign_logits"].shape[1])
                        pred_starts = [b["start"] for b in pred_bounds]
                        gt_starts = [b["start"] for b in gt_bounds]
                        total_onset_edit_dist += compute_onset_edit_distance(pred_starts, gt_starts)
                        boundary_count += 1

    if not sign_preds_all:
        return {"loss": 0.0, "sign_accuracy": 0.0, "sign_dice": 0.0, "sign_iou": 0.0, "sign_precision": 0.0, "sign_recall": 0.0, "sign_f1": 0.0, "sign_auc_roc": 0.0}

    max_seq_len = max(t.shape[1] for t in sign_preds_all) if sign_preds_all else 0
    sign_preds_all_padded = []
    sign_labels_all_padded = []
    sign_probs_all_padded = []
    sign_mask_all_padded = []

    for t in sign_preds_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, pad_len))
        sign_preds_all_padded.append(t)

    for t in sign_labels_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, pad_len))
        sign_labels_all_padded.append(t)

    for t in sign_probs_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, 0, 0, pad_len))
        sign_probs_all_padded.append(t)

    for t in sign_mask_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, pad_len))
        sign_mask_all_padded.append(t)

    sign_preds_all = sign_preds_all_padded
    sign_labels_all = sign_labels_all_padded
    sign_probs_all = sign_probs_all_padded
    sign_mask_all = sign_mask_all_padded

    sentence_preds_all_padded = []
    sentence_labels_all_padded = []
    sentence_probs_all_padded = []
    sentence_mask_all_padded = []

    for t in sentence_preds_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, pad_len))
        sentence_preds_all_padded.append(t)

    for t in sentence_labels_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, pad_len))
        sentence_labels_all_padded.append(t)

    for t in sentence_probs_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, 0, 0, pad_len))
        sentence_probs_all_padded.append(t)

    for t in sentence_mask_all:
        pad_len = max_seq_len - t.shape[1]
        if pad_len > 0:
            t = F.pad(t, (0, pad_len))
        sentence_mask_all_padded.append(t)

    sentence_preds_all = sentence_preds_all_padded
    sentence_labels_all = sentence_labels_all_padded
    sentence_probs_all = sentence_probs_all_padded
    sentence_mask_all = sentence_mask_all_padded

    sign_preds_all = torch.cat(sign_preds_all, dim=0)
    sign_labels_all = torch.cat(sign_labels_all, dim=0)
    sign_probs_all = torch.cat(sign_probs_all, dim=0)
    sign_mask_all = torch.cat(sign_mask_all, dim=0)

    sentence_preds_all = torch.cat(sentence_preds_all, dim=0)
    sentence_labels_all = torch.cat(sentence_labels_all, dim=0)
    sentence_probs_all = torch.cat(sentence_probs_all, dim=0)
    sentence_mask_all = torch.cat(sentence_mask_all, dim=0)

    mask_flat = sign_mask_all.flatten().numpy()
    sign_preds_flat = sign_preds_all.flatten().numpy()[mask_flat]
    sign_labels_flat = sign_labels_all.flatten().numpy()[mask_flat]
    sign_probs_flat = sign_probs_all.flatten(0, 1).numpy()[mask_flat]

    sign_dice_per_class = []
    for c in range(num_classes):
        pred_c = (sign_preds_flat == c)
        target_c = (sign_labels_flat == c)
        intersection = (pred_c & target_c).sum()
        dice = (2 * intersection + 1e-7) / (pred_c.sum() + target_c.sum() + 1e-7)
        sign_dice_per_class.append(float(dice))
    sign_dice = np.mean(sign_dice_per_class)

    sign_iou_per_class = []
    for c in range(num_classes):
        pred_c = (sign_preds_flat == c)
        target_c = (sign_labels_flat == c)
        intersection = (pred_c & target_c).sum()
        union = (pred_c | target_c).sum()
        iou = (intersection + 1e-7) / (union + 1e-7)
        sign_iou_per_class.append(float(iou))
    sign_iou = np.mean(sign_iou_per_class)

    sign_precision = precision_score(sign_labels_flat, sign_preds_flat, average="macro", zero_division=0)
    sign_recall = recall_score(sign_labels_flat, sign_preds_flat, average="macro", zero_division=0)
    sign_f1 = f1_score(sign_labels_flat, sign_preds_flat, average="macro", zero_division=0)
    sign_accuracy = (sign_preds_flat == sign_labels_flat).mean()

    try:
        sign_auc_roc = roc_auc_score(sign_labels_flat, sign_probs_flat, multi_class="ovr", average="macro")
    except ValueError:
        sign_auc_roc = 0.0

    mask_flat_sent = sentence_mask_all.flatten().numpy()
    sent_preds_flat = sentence_preds_all.flatten().numpy()[mask_flat_sent]
    sent_labels_flat = sentence_labels_all.flatten().numpy()[mask_flat_sent]
    sent_probs_flat = sentence_probs_all.flatten(0, 1).numpy()[mask_flat_sent]

    sent_dice_per_class = []
    for c in range(num_classes):
        pred_c = (sent_preds_flat == c)
        target_c = (sent_labels_flat == c)
        intersection = (pred_c & target_c).sum()
        dice = (2 * intersection + 1e-7) / (pred_c.sum() + target_c.sum() + 1e-7)
        sent_dice_per_class.append(float(dice))
    sent_dice = np.mean(sent_dice_per_class)

    sent_iou_per_class = []
    for c in range(num_classes):
        pred_c = (sent_preds_flat == c)
        target_c = (sent_labels_flat == c)
        intersection = (pred_c & target_c).sum()
        union = (pred_c | target_c).sum()
        iou = (intersection + 1e-7) / (union + 1e-7)
        sent_iou_per_class.append(float(iou))
    sent_iou = np.mean(sent_iou_per_class)

    sent_precision = precision_score(sent_labels_flat, sent_preds_flat, average="macro", zero_division=0)
    sent_recall = recall_score(sent_labels_flat, sent_preds_flat, average="macro", zero_division=0)
    sent_f1 = f1_score(sent_labels_flat, sent_preds_flat, average="macro", zero_division=0)
    sent_accuracy = (sent_preds_flat == sent_labels_flat).mean()

    try:
        sent_auc_roc = roc_auc_score(sent_labels_flat, sent_probs_flat, multi_class="ovr", average="macro")
    except ValueError:
        sent_auc_roc = 0.0

    result = {
        "loss": total_loss / max(len(dataloader), 1),
        "sign_accuracy": float(sign_accuracy),
        "sign_dice": float(sign_dice),
        "sign_iou": float(sign_iou),
        "sign_precision": float(sign_precision),
        "sign_recall": float(sign_recall),
        "sign_f1": float(sign_f1),
        "sign_auc_roc": float(sign_auc_roc),
        "sentence_accuracy": float(sent_accuracy),
        "sentence_dice": float(sent_dice),
        "sentence_iou": float(sent_iou),
        "sentence_precision": float(sent_precision),
        "sentence_recall": float(sent_recall),
        "sentence_f1": float(sent_f1),
        "sentence_auc_roc": float(sent_auc_roc),
    }

    if compute_boundary_metrics and boundary_count > 0:
        result["boundary_iou"] = total_boundary_iou / boundary_count
        result["onset_edit_distance"] = total_onset_edit_dist / boundary_count

    return result


def compute_boundary_iou(
    predicted_bounds: list[tuple[int, int]],
    ground_truth_bounds: list[tuple[int, int]],
    num_frames: int,
    tolerance: int = 5,
) -> float:
    if not predicted_bounds and not ground_truth_bounds:
        return 1.0
    if not predicted_bounds or not ground_truth_bounds:
        return 0.0

    ious = []
    for p_start, p_end in predicted_bounds:
        max_iou = 0.0
        for g_start, g_end in ground_truth_bounds:
            overlap = min(p_end, g_end) - max(p_start, g_start) + 1
            if overlap <= 0:
                continue
            union = max(p_end, g_end) - min(p_start, g_start) + 1
            iou = overlap / union if union > 0 else 0.0
            if iou > max_iou:
                max_iou = iou
        ious.append(max_iou)

    return sum(ious) / len(ious) if ious else 0.0


def compute_onset_edit_distance(
    predicted_starts: list[int],
    ground_truth_starts: list[int],
) -> float:
    if not predicted_starts and not ground_truth_starts:
        return 0.0
    if not predicted_starts or not ground_truth_starts:
        return 1.0

    dt = {i: s for i, s in enumerate(predicted_starts)}
    dg = {i: s for i, s in enumerate(ground_truth_starts)}

    d = [[0.0] * (len(ground_truth_starts) + 1) for _ in range(len(predicted_starts) + 1)]

    for i in range(len(predicted_starts) + 1):
        d[i][0] = i
    for j in range(len(ground_truth_starts) + 1):
        d[0][j] = j

    for i in range(1, len(predicted_starts) + 1):
        for j in range(1, len(ground_truth_starts) + 1):
            cost = 0 if abs(dt[i - 1] - dg[j - 1]) <= 2 else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )

    edit_dist = d[len(predicted_starts)][len(ground_truth_starts)]
    max_len = max(len(predicted_starts), len(ground_truth_starts))
    return edit_dist / max_len if max_len > 0 else 0.0


def find_sign_boundaries(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    threshold: float = 0.5,
) -> list[dict[str, int]]:
    probs = torch.softmax(logits, dim=-1)
    starts = []
    ends = []
    current_start = None

    for i in range(probs.shape[0]):
        if not valid_mask[i]:
            continue
        if probs[i, 1] > threshold:
            if current_start is None:
                current_start = i
        elif current_start is not None:
            ends.append(i - 1)
            starts.append(current_start)
            current_start = None

    if current_start is not None:
        ends.append(probs.shape[0] - 1)
        starts.append(current_start)

    return [{"start": s, "end": e} for s, e in zip(starts, ends)]


def segment_pose(
    pose: Any,
    model: SignSegmentationModel,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    model.eval()
    with torch.no_grad():
        pose_tensor = torch.tensor(pose, dtype=torch.float32).unsqueeze(0).to(device)
        padding_mask = torch.zeros(1, pose_tensor.shape[1], dtype=torch.bool).to(device)

        outputs = model(pose_tensor, padding_mask)
        sign_segments = find_sign_boundaries(
            outputs["sign_logits"][0],
            torch.ones_like(outputs["sign_logits"][0, :, 0], dtype=torch.bool),
            threshold,
        )
        sentence_segments = find_sign_boundaries(
            outputs["sentence_logits"][0],
            torch.ones_like(outputs["sentence_logits"][0, :, 0], dtype=torch.bool),
            threshold,
        )

    return sign_segments, sentence_segments


def fit_segmentation_benchmark(
    train_records: list[SampleRecord],
    val_records: list[SampleRecord],
    test_records: list[SampleRecord],
    data_config: DataConfig,
    epochs: int = 500,
    batch_size: int = 8,
    num_frames: int = 1024,
    hidden_dim: int = 384,
    encoder_depth: int = 4,
    num_heads: int = 8,
    learning_rate: float = 3e-4,
    dice_weight: float = 1.5,
    boundary_weight: float = 3.0,
    length_weight: float = 0.5,
    focal_weight: float = 3.0,
    patience: int = 30,
    seed: int = 13,
    device: str = "cuda",
    output_dir: str = "artifacts/segmentation_benchmark",
    fps_aug_enabled: bool = False,
    fps_aug_min: float = 25.0,
    fps_aug_max: float = 50.0,
    frame_dropout_enabled: bool = False,
    frame_dropout_prob: float = 0.15,
    body_part_dropout_enabled: bool = False,
    body_part_dropout_prob: float = 0.1,
    no_face: bool = False,
    use_attention_mask: bool = True,
) -> dict[str, Any]:
    seed_everything(seed)

    train_dataset = SignSegmentationDataset(
        train_records, data_config, "train", enable_augmentation=True,
        fps_aug_enabled=fps_aug_enabled,
        fps_aug_min=fps_aug_min,
        fps_aug_max=fps_aug_max,
        frame_dropout_enabled=frame_dropout_enabled,
        frame_dropout_prob=frame_dropout_prob,
        body_part_dropout_enabled=body_part_dropout_enabled,
        body_part_dropout_prob=body_part_dropout_prob,
        no_face=no_face,
    )
    val_dataset = SignSegmentationDataset(
        val_records, data_config, "val",
        fps_aug_enabled=False,
        fps_aug_min=fps_aug_min,
        fps_aug_max=fps_aug_max,
        frame_dropout_enabled=False,
        frame_dropout_prob=0.0,
        body_part_dropout_enabled=False,
        body_part_dropout_prob=0.0,
        no_face=no_face,
    )
    test_dataset = SignSegmentationDataset(
        test_records, data_config, "train",
        fps_aug_enabled=False,
        fps_aug_min=fps_aug_min,
        fps_aug_max=fps_aug_max,
        frame_dropout_enabled=False,
        frame_dropout_prob=0.0,
        body_part_dropout_enabled=False,
        body_part_dropout_prob=0.0,
        no_face=no_face,
    )

    collator = SegmentationCollator()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=data_config.num_workers,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        collate_fn=collator,
    )

    sample = train_dataset[0]
    input_dim = sample["pose"].shape[-1]
    if sample["face"].shape[-1] > 0:
        input_dim += sample["face"].shape[-1]
    if sample["hands"].shape[-1] > 0:
        input_dim += sample["hands"].shape[-1]

    model = SignSegmentationModel(
        input_dim=input_dim,
        cnn_hidden_dim=128,
        d_model=hidden_dim,
        encoder_depth=encoder_depth,
        num_heads=num_heads,
        num_classes=3,
    )

    device_obj = torch.device(device)
    model.to(device_obj)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    output_path = Path(ensure_dir(output_dir))
    history = []
    best_val_score = float("-inf")
    best_val_metrics = {}
    best_epoch = 0
    best_path = output_path / "best.ckpt"
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_segmentation_epoch(
            model, train_loader, optimizer, device_obj,
            dice_weight=dice_weight,
            boundary_weight=boundary_weight,
            length_weight=length_weight,
        )
        val_metrics = evaluate_segmentation(model, val_loader, device_obj, use_attention_mask=use_attention_mask)

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)

        monitor = val_metrics["sign_accuracy"]
        if monitor > best_val_score:
            best_val_score = monitor
            best_val_metrics = val_metrics
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "input_dim": input_dim,
                        "hidden_dim": hidden_dim,
                        "d_model": hidden_dim,
                        "encoder_depth": encoder_depth,
                        "num_heads": num_heads,
                    },
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

        if epoch % 1 == 0:
            print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, "
                  f"val_loss={val_metrics['loss']:.4f}, "
                  f"val_sign_acc={val_metrics['sign_accuracy']:.4f}, "
                  f"val_sign_dice={val_metrics.get('sign_dice', 0):.4f}, "
                  f"val_sign_iou={val_metrics.get('sign_iou', 0):.4f}")

    print(f"\nBest model from epoch {best_epoch} (val_sign_acc={best_val_score:.4f})")
    print("Evaluating on test set...")

    checkpoint = torch.load(best_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate_segmentation(model, test_loader, device_obj, use_attention_mask=use_attention_mask)

    print(f"\nTest Set Results:")
    print(f"  sign_accuracy: {test_metrics['sign_accuracy']:.4f}")
    print(f"  sign_dice: {test_metrics['sign_dice']:.4f}")
    print(f"  sign_iou: {test_metrics['sign_iou']:.4f}")
    print(f"  sign_f1: {test_metrics['sign_f1']:.4f}")
    print(f"  sign_precision: {test_metrics['sign_precision']:.4f}")
    print(f"  sign_recall: {test_metrics['sign_recall']:.4f}")
    print(f"  sign_auc_roc: {test_metrics['sign_auc_roc']:.4f}")

    results = {
        "best_val": best_val_metrics,
        "test": test_metrics,
        "best_epoch": best_epoch,
        "total_epochs": epoch,
        "config": {
            "fps_aug_enabled": fps_aug_enabled,
            "fps_aug_min": fps_aug_min,
            "fps_aug_max": fps_aug_max,
            "frame_dropout_enabled": frame_dropout_enabled,
            "frame_dropout_prob": frame_dropout_prob,
            "body_part_dropout_enabled": body_part_dropout_enabled,
            "body_part_dropout_prob": body_part_dropout_prob,
            "no_face": no_face,
            "use_attention_mask": use_attention_mask,
        },
        "history": history,
    }

    write_json({
        "results": results,
    }, output_path / "benchmark_results.json")

    return results


def fit_segmentation(
    data_config: DataConfig,
    epochs: int = 500,
    batch_size: int = 8,
    num_frames: int = 1024,
    hidden_dim: int = 384,
    encoder_depth: int = 4,
    num_heads: int = 8,
    learning_rate: float = 3e-4,
    dice_weight: float = 1.5,
    boundary_weight: float = 3.0,
    length_weight: float = 0.5,
    focal_weight: float = 3.0,
    patience: int = 100,
    seed: int = 13,
    device: str = "cuda",
    output_dir: str = "artifacts/segmentation",
    val_data_config: DataConfig | None = None,
    fps_aug_enabled: bool = False,
    fps_aug_min: float = 25.0,
    fps_aug_max: float = 50.0,
    frame_dropout_enabled: bool = False,
    frame_dropout_prob: float = 0.15,
    body_part_dropout_enabled: bool = False,
    body_part_dropout_prob: float = 0.1,
    no_face: bool = False,
    use_attention_mask: bool = True,
) -> dict[str, Any]:
    seed_everything(seed)

    records = load_manifest(data_config.manifest_path)
    train_records = [r for r in records if r.split == "train"]
    val_records = [r for r in records if r.split == "val"]

    if val_data_config is not None:
        val_records_external = load_manifest(val_data_config.manifest_path)
        val_records = [r for r in val_records_external if r.split == "val"]

    train_dataset = SignSegmentationDataset(
        train_records, data_config, "train", enable_augmentation=True,
        fps_aug_enabled=fps_aug_enabled,
        fps_aug_min=fps_aug_min,
        fps_aug_max=fps_aug_max,
        frame_dropout_enabled=frame_dropout_enabled,
        frame_dropout_prob=frame_dropout_prob,
        body_part_dropout_enabled=body_part_dropout_enabled,
        body_part_dropout_prob=body_part_dropout_prob,
        no_face=no_face,
    )
    val_dataset = SignSegmentationDataset(
        val_records, data_config if val_data_config is None else val_data_config, "val",
        fps_aug_enabled=False,
        fps_aug_min=fps_aug_min,
        fps_aug_max=fps_aug_max,
        frame_dropout_enabled=False,
        frame_dropout_prob=0.0,
        body_part_dropout_enabled=False,
        body_part_dropout_prob=0.0,
        no_face=no_face,
    )

    collator = SegmentationCollator()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=data_config.num_workers,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        collate_fn=collator,
    )

    sample = train_dataset[0]
    input_dim = sample["pose"].shape[-1]
    if sample["face"].shape[-1] > 0:
        input_dim += sample["face"].shape[-1]
    if sample["hands"].shape[-1] > 0:
        input_dim += sample["hands"].shape[-1]

    model = SignSegmentationModel(
        input_dim=input_dim,
        cnn_hidden_dim=128,
        d_model=hidden_dim,
        encoder_depth=encoder_depth,
        num_heads=num_heads,
        num_classes=3,
    )

    device_obj = torch.device(device)
    model.to(device_obj)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    output_path = Path(ensure_dir(output_dir))
    history = []
    best_score = float("-inf")
    best_metrics = {}
    best_path = output_path / "best.ckpt"
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_segmentation_epoch(
            model, train_loader, optimizer, device_obj,
            dice_weight=dice_weight,
            boundary_weight=boundary_weight,
            length_weight=length_weight,
        )
        val_metrics = evaluate_segmentation(model, val_loader, device_obj, use_attention_mask=use_attention_mask)

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)

        monitor = val_metrics["sign_accuracy"]
        if monitor > best_score:
            best_score = monitor
            best_metrics = val_metrics
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "input_dim": input_dim,
                        "hidden_dim": hidden_dim,
                        "d_model": hidden_dim,
                        "encoder_depth": encoder_depth,
                        "num_heads": num_heads,
                    },
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

        if epoch % 1 == 0:
            print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, "
                  f"val_loss={val_metrics['loss']:.4f}, "
                  f"sign_acc={val_metrics['sign_accuracy']:.4f}, "
                  f"sign_dice={val_metrics.get('sign_dice', 0):.4f}, "
                  f"sign_iou={val_metrics.get('sign_iou', 0):.4f}, "
                  f"sign_f1={val_metrics.get('sign_f1', 0):.4f}, "
                  f"sign_precision={val_metrics.get('sign_precision', 0):.4f}, "
                  f"sign_recall={val_metrics.get('sign_recall', 0):.4f}, "
                  f"sign_auc_roc={val_metrics.get('sign_auc_roc', 0):.4f}")

    write_json(
        {
            "history": history,
            "best_val": best_metrics,
        },
        output_path / "metrics.json",
    )

    return {
        "checkpoint_path": str(best_path),
        "best_metrics": best_metrics,
        "history": history,
        "output_dir": str(output_path),
    }