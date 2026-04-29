from __future__ import annotations

from copy import deepcopy

import torch

from salembohm.training import evaluate_model, move_batch_to_device


def temporal_attention_summary(outputs: dict[str, torch.Tensor], valid_mask: torch.Tensor) -> list[list[float]]:
    weights = outputs["attention_weights"] * valid_mask.float()
    return weights.detach().cpu().tolist()


def stream_attention_summary(
    outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]],
    valid_mask: torch.Tensor,
) -> dict[str, list[list[float]]]:
    weights = outputs.get("stream_attention_weights")
    if not isinstance(weights, dict):
        return {}
    summaries: dict[str, list[list[float]]] = {}
    for name, tensor in weights.items():
        summaries[name] = (tensor * valid_mask.float()).detach().cpu().tolist()
    return summaries


def rgb_saliency(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor | list[str]],
    device: torch.device,
) -> torch.Tensor:
    prepared = move_batch_to_device(batch, device)
    prepared["rgb"] = prepared["rgb"].detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    with torch.backends.cudnn.flags(enabled=device.type != "cuda"):
        outputs = model(prepared)
    logits = outputs["sense_logits"]
    selected = logits.gather(1, prepared["sense_id"].unsqueeze(1)).sum()
    selected.backward()
    gradients = prepared["rgb"].grad.abs()
    return gradients.detach().cpu()


def _zero_face(batch: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor | list[str]]:
    modified = deepcopy(batch)
    modified["face"] = torch.zeros_like(batch["face"])
    return modified


def _zero_hands(batch: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor | list[str]]:
    modified = deepcopy(batch)
    modified["hands"] = torch.zeros_like(batch["hands"])
    return modified


def _zero_left_context(batch: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor | list[str]]:
    modified = deepcopy(batch)
    target_mask = batch["target_mask"]
    valid_mask = batch["valid_mask"]
    positions = torch.arange(target_mask.shape[1], device=target_mask.device).unsqueeze(0)
    start = target_mask.float().argmax(dim=1)
    left_mask = valid_mask & (positions < start.unsqueeze(1))
    modified["rgb"] = batch["rgb"].clone()
    modified["pose"] = batch["pose"].clone()
    modified["face"] = batch["face"].clone()
    modified["hands"] = batch["hands"].clone()
    modified["rgb"][left_mask] = 0.0
    modified["pose"][left_mask] = 0.0
    modified["face"][left_mask] = 0.0
    modified["hands"][left_mask] = 0.0
    return modified


def _zero_right_context(batch: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor | list[str]]:
    modified = deepcopy(batch)
    target_mask = batch["target_mask"]
    valid_mask = batch["valid_mask"]
    positions = torch.arange(target_mask.shape[1], device=target_mask.device).unsqueeze(0)
    end = target_mask.shape[1] - 1 - target_mask.flip(dims=(1,)).float().argmax(dim=1)
    right_mask = valid_mask & (positions > end.unsqueeze(1))
    modified["rgb"] = batch["rgb"].clone()
    modified["pose"] = batch["pose"].clone()
    modified["face"] = batch["face"].clone()
    modified["hands"] = batch["hands"].clone()
    modified["rgb"][right_mask] = 0.0
    modified["pose"][right_mask] = 0.0
    modified["face"][right_mask] = 0.0
    modified["hands"][right_mask] = 0.0
    return modified


ABLATIONS = {
    "no_face": _zero_face,
    "no_hands": _zero_hands,
    "no_left_context": _zero_left_context,
    "no_right_context": _zero_right_context,
}


def evaluate_ablation_suite(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    *,
    loss_fn,
    gloss_lookup: dict[int, str],
    sense_lookup: dict[int, str],
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> dict[str, dict[str, object]]:
    outputs: dict[str, dict[str, object]] = {}
    for name, transform in ABLATIONS.items():
        result = evaluate_model(
            model,
            dataloader,
            device,
            loss_fn=loss_fn,
            gloss_lookup=gloss_lookup,
            sense_lookup=sense_lookup,
            bootstrap_iterations=bootstrap_iterations,
            bootstrap_seed=bootstrap_seed,
            batch_transform=transform,
        )
        outputs[name] = result.to_dict()
    return outputs
