from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from salembohm.config import ExperimentConfig
from salembohm.data.dataset import BalancedGlossSenseBatchSampler, DatasetBundle, SequenceCollator, build_dataset_bundle
from salembohm.losses import compute_class_weights, multitask_loss
from salembohm.metrics import EvaluationResult, build_evaluation_result
from salembohm.models.contextual import ContextualDisambiguationModel
from salembohm.utils.io import ensure_dir, write_json
from salembohm.utils.seed import seed_everything


TensorBatch = dict[str, torch.Tensor | list[str]]


@dataclass(slots=True)
class TrainingArtifacts:
    checkpoint_path: str
    best_metrics: dict[str, Any]
    history: list[dict[str, Any]]
    output_dir: str


def _uses_cuda_device(config: ExperimentConfig) -> bool:
    return str(config.train.device).startswith("cuda")


def move_batch_to_device(batch: TensorBatch, device: torch.device) -> TensorBatch:
    moved: TensorBatch = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=device.type == "cuda")
        else:
            moved[key] = value
    return moved


def build_dataloaders(bundle: DatasetBundle, config: ExperimentConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    collator = SequenceCollator()
    loader_kwargs = {
        "num_workers": config.data.num_workers,
        "collate_fn": collator,
        "pin_memory": _uses_cuda_device(config),
    }
    if config.data.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    if config.data.balanced_sampling:
        train_sampler = BalancedGlossSenseBatchSampler(
            bundle.train,
            gloss_to_id=bundle.gloss_to_id,
            sense_to_id=bundle.sense_to_id,
            glosses_per_batch=config.data.balanced_glosses_per_batch,
            samples_per_sense=config.data.balanced_samples_per_sense,
            seed=config.train.seed,
        )
        train_loader = DataLoader(
            bundle.train,
            batch_sampler=train_sampler,
            **loader_kwargs,
        )
    else:
        train_loader = DataLoader(
            bundle.train,
            batch_size=config.data.train_batch_size,
            shuffle=True,
            **loader_kwargs,
        )
    val_loader = DataLoader(
        bundle.val,
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        bundle.test,
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, test_loader


def create_model(config: ExperimentConfig, bundle: DatasetBundle) -> ContextualDisambiguationModel:
    return ContextualDisambiguationModel(
        model_config=config.model,
        data_config=config.data,
        input_dims=bundle.input_dims,
        num_glosses=len(bundle.gloss_to_id),
        num_senses=len(bundle.sense_to_id),
        sense_ids_by_gloss=bundle.sense_ids_by_gloss,
    )


def create_optimizer_and_scheduler(
    model: torch.nn.Module,
    config: ExperimentConfig,
    steps_per_epoch: int,
) -> tuple[torch.optim.Optimizer, object]:
    optimizer = AdamW(model.parameters(), lr=config.train.learning_rate, weight_decay=config.train.weight_decay)
    if config.train.scheduler == "plateau":
        return optimizer, ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config.train.plateau_factor,
            patience=config.train.plateau_patience,
        )
    total_steps = max(1, config.train.epochs * max(1, steps_per_epoch))
    min_factor = config.train.cosine_min_lr / config.train.learning_rate

    def schedule(step: int) -> float:
        if step < config.train.warmup_steps:
            return float(step + 1) / float(max(1, config.train.warmup_steps))
        progress = (step - config.train.warmup_steps) / float(max(1, total_steps - config.train.warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_factor + (1.0 - min_factor) * cosine

    return optimizer, LambdaLR(optimizer, schedule)


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    device: torch.device,
    config: ExperimentConfig,
    *,
    gloss_weights: torch.Tensor | None = None,
    sense_weights: torch.Tensor | None = None,
) -> dict[str, float]:
    model.train()
    losses = {"loss": 0.0, "gloss_loss": 0.0, "sense_loss": 0.0, "triplet_loss": 0.0}
    steps = 0
    for batch in dataloader:
        prepared = move_batch_to_device(batch, device)
        outputs = model(prepared)
        loss_dict = multitask_loss(
            outputs,
            prepared,
            config.train,
            gloss_weights=gloss_weights.to(device) if gloss_weights is not None else None,
            sense_weights=sense_weights.to(device) if sense_weights is not None else None,
        )
        optimizer.zero_grad(set_to_none=True)
        loss_dict["loss"].backward()
        if config.train.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip_norm)
        optimizer.step()
        if isinstance(scheduler, LambdaLR):
            scheduler.step()
        for key in losses:
            losses[key] += float(loss_dict[key].detach())
        steps += 1
    if steps == 0:
        return losses
    return {key: value / steps for key, value in losses.items()}


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    *,
    loss_fn: Callable[[dict[str, torch.Tensor], dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    gloss_lookup: dict[int, str],
    sense_lookup: dict[int, str],
    bootstrap_iterations: int,
    bootstrap_seed: int,
    batch_transform: Callable[[TensorBatch], TensorBatch] | None = None,
) -> EvaluationResult:
    model.eval()
    total_loss = 0.0
    gloss_true: list[int] = []
    gloss_pred: list[int] = []
    sense_true: list[int] = []
    sense_pred: list[int] = []
    sense_prob: list[list[float]] = []
    gloss_labels: list[str] = []
    sense_labels: list[str] = []
    steps = 0
    with torch.no_grad():
        for batch in dataloader:
            if batch_transform is not None:
                batch = batch_transform(batch)
            prepared = move_batch_to_device(batch, device)
            outputs = model(prepared)
            total_loss += float(loss_fn(outputs, prepared)["loss"])
            steps += 1

            gloss_logits = outputs["gloss_logits"]
            sense_logits = outputs["sense_logits"]
            gloss_true.extend(prepared["gloss_id"].detach().cpu().tolist())
            gloss_pred.extend(gloss_logits.argmax(dim=-1).detach().cpu().tolist())
            sense_true.extend(prepared["sense_id"].detach().cpu().tolist())
            sense_pred.extend(sense_logits.argmax(dim=-1).detach().cpu().tolist())
            sense_prob.extend(F.softmax(sense_logits, dim=-1).detach().cpu().tolist())
            gloss_labels.extend(batch["target_gloss"])
            sense_labels.extend(batch["sense_label"])

    return build_evaluation_result(
        loss=total_loss / max(steps, 1),
        gloss_true=np.asarray(gloss_true, dtype=np.int64),
        gloss_pred=np.asarray(gloss_pred, dtype=np.int64),
        sense_true=np.asarray(sense_true, dtype=np.int64),
        sense_pred=np.asarray(sense_pred, dtype=np.int64),
        sense_prob=np.asarray(sense_prob, dtype=np.float32),
        gloss_labels=gloss_labels,
        sense_labels=sense_labels,
        gloss_lookup=gloss_lookup,
        sense_lookup=sense_lookup,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
    )


def fit(config: ExperimentConfig) -> TrainingArtifacts:
    seed_everything(config.train.seed)
    bundle = build_dataset_bundle(config.data)
    train_loader, val_loader, test_loader = build_dataloaders(bundle, config)
    model = create_model(config, bundle)
    device = torch.device(config.train.device)
    model.to(device)

    optimizer, scheduler = create_optimizer_and_scheduler(model, config, len(train_loader))
    gloss_weights = compute_class_weights(bundle.train, "target_gloss") if len(bundle.train) else None
    sense_weights = compute_class_weights(bundle.train, "sense_label") if len(bundle.train) else None

    gloss_lookup = {idx: label for label, idx in bundle.gloss_to_id.items()}
    sense_lookup = {idx: label for label, idx in bundle.sense_to_id.items()}

    def loss_fn(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return multitask_loss(
            outputs,
            batch,
            config.train,
            gloss_weights=gloss_weights.to(device) if gloss_weights is not None else None,
            sense_weights=sense_weights.to(device) if sense_weights is not None else None,
        )

    output_dir = ensure_dir(config.data.output_dir)
    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_metrics: dict[str, Any] = {}
    best_path = output_dir / "best_model.pt"
    patience = 0

    for epoch in range(1, config.train.epochs + 1):
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            config,
            gloss_weights=gloss_weights,
            sense_weights=sense_weights,
        )
        val_metrics = evaluate_model(
            model,
            val_loader,
            device,
            loss_fn=loss_fn,
            gloss_lookup=gloss_lookup,
            sense_lookup=sense_lookup,
            bootstrap_iterations=config.train.bootstrap_iterations,
            bootstrap_seed=config.train.seed + epoch,
        )
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics.to_dict(),
        }
        history.append(record)
        monitor = float(val_metrics.to_dict()[config.train.monitor_metric])
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(monitor)
        if monitor > best_score:
            best_score = monitor
            patience = 0
            best_metrics = val_metrics.to_dict()
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.to_dict(),
                    "gloss_to_id": bundle.gloss_to_id,
                    "sense_to_id": bundle.sense_to_id,
                    "sense_ids_by_gloss": bundle.sense_ids_by_gloss,
                    "input_dims": bundle.input_dims,
                },
                best_path,
            )
        else:
            patience += 1
            if patience >= config.train.early_stopping_patience:
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        loss_fn=loss_fn,
        gloss_lookup=gloss_lookup,
        sense_lookup=sense_lookup,
        bootstrap_iterations=config.train.bootstrap_iterations,
        bootstrap_seed=config.train.seed + 999,
    )
    write_json(
        {
            "history": history,
            "best_val": best_metrics,
            "test": test_metrics.to_dict(),
        },
        Path(output_dir) / "metrics.json",
    )
    return TrainingArtifacts(
        checkpoint_path=str(best_path),
        best_metrics={"val": best_metrics, "test": test_metrics.to_dict()},
        history=history,
        output_dir=str(output_dir),
    )


def load_checkpoint(checkpoint_path: str | Path, device: str = "cpu") -> tuple[ContextualDisambiguationModel, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    exp = ExperimentConfig.from_dict(checkpoint["config"])
    model = ContextualDisambiguationModel(
        model_config=exp.model,
        data_config=exp.data,
        input_dims=checkpoint["input_dims"],
        num_glosses=len(checkpoint["gloss_to_id"]),
        num_senses=len(checkpoint["sense_to_id"]),
        sense_ids_by_gloss=checkpoint["sense_ids_by_gloss"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(torch.device(device))
    return model, checkpoint
