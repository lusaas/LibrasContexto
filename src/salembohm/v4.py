from __future__ import annotations

import copy
import csv
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from torch.utils.data import DataLoader

from salembohm.config import ExperimentConfig
from salembohm.data.dataset import SequenceCollator, build_dataset_bundle
from salembohm.data.manifest import load_manifest, save_manifest
from salembohm.losses import compute_class_weights, multitask_loss
from salembohm.metrics import macro_f1_from_confusion
from salembohm.training import create_model, evaluate_model, fit, move_batch_to_device
from salembohm.utils.io import ensure_dir, write_json

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional at runtime
    plt = None

try:
    from umap import UMAP
except Exception:  # pragma: no cover - UMAP is optional at runtime
    UMAP = None


@dataclass(slots=True, frozen=True)
class SweepVariant:
    name: str
    overrides: dict[str, Any]
    notes: str | None = None


def seconds_to_frames(seconds: float, fps: float) -> int:
    return int(round(seconds * fps))


def apply_overrides(config: ExperimentConfig, overrides: dict[str, Any]) -> ExperimentConfig:
    updated = copy.deepcopy(config)
    for dotted_key, value in overrides.items():
        target = updated
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)
    return updated


def _loader_for_split(bundle, config: ExperimentConfig, split: str) -> DataLoader:
    dataset = {"train": bundle.train, "val": bundle.val, "test": bundle.test}[split]
    loader_kwargs = {
        "batch_size": config.data.eval_batch_size,
        "shuffle": False,
        "num_workers": config.data.num_workers,
        "collate_fn": SequenceCollator(),
        "pin_memory": str(config.train.device).startswith("cuda"),
    }
    if config.data.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    return DataLoader(dataset, **loader_kwargs)


def _make_loss_fn(bundle, config: ExperimentConfig, device: torch.device):
    gloss_weights = compute_class_weights(bundle.train, "target_gloss") if len(bundle.train) else None
    sense_weights = compute_class_weights(bundle.train, "sense_label") if len(bundle.train) else None

    def loss_fn(outputs, batch):
        return multitask_loss(
            outputs,
            batch,
            config.train,
            gloss_weights=gloss_weights.to(device) if gloss_weights is not None else None,
            sense_weights=sense_weights.to(device) if sense_weights is not None else None,
        )

    return loss_fn


def _load_checkpoint_into_model(model: torch.nn.Module, checkpoint: dict[str, Any]) -> None:
    state_dict = checkpoint["model_state_dict"]
    load_result = model.load_state_dict(state_dict, strict=False)
    unexpected = getattr(load_result, "unexpected_keys", [])
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")


def _run_gold_evaluation(config: ExperimentConfig, checkpoint_path: str | Path, *, split: str = "test") -> dict[str, Any]:
    gold_config = copy.deepcopy(config)
    gold_config.model.sense_eval_gloss_source = "gold"
    bundle = build_dataset_bundle(gold_config.data)
    loader = _loader_for_split(bundle, gold_config, split)
    model = create_model(gold_config, bundle)
    checkpoint = torch.load(checkpoint_path, map_location=gold_config.train.device, weights_only=False)
    _load_checkpoint_into_model(model, checkpoint)
    device = torch.device(gold_config.train.device)
    model.to(device)
    loss_fn = _make_loss_fn(bundle, gold_config, device)
    gloss_lookup = {idx: label for label, idx in bundle.gloss_to_id.items()}
    sense_lookup = {idx: label for label, idx in bundle.sense_to_id.items()}
    result = evaluate_model(
        model,
        loader,
        device,
        loss_fn=loss_fn,
        gloss_lookup=gloss_lookup,
        sense_lookup=sense_lookup,
        bootstrap_iterations=gold_config.train.bootstrap_iterations,
        bootstrap_seed=gold_config.train.seed + 1000,
    )
    return result.to_dict()


def run_single_variant(
    base_config: ExperimentConfig,
    variant: SweepVariant,
    output_root: str | Path,
    *,
    split: str = "test",
) -> dict[str, Any]:
    output_root = ensure_dir(output_root)
    config = apply_overrides(base_config, variant.overrides)
    config = copy.deepcopy(config)
    config.data.output_dir = str((Path(output_root) / variant.name).resolve())
    artifacts = fit(config)
    predicted = artifacts.best_metrics["test"]
    gold = _run_gold_evaluation(config, artifacts.checkpoint_path, split=split)
    row = {
        "name": variant.name,
        "notes": variant.notes,
        "seed": config.train.seed,
        "output_dir": artifacts.output_dir,
        "checkpoint_path": artifacts.checkpoint_path,
        "predicted_test": {
            "sense_macro_f1": predicted["sense_macro_f1"],
            "sense_accuracy": predicted["sense_accuracy"],
            "gloss_accuracy": predicted["gloss_accuracy"],
            "sense_ece": predicted["sense_ece"],
        },
        "gold_test": {
            "sense_macro_f1": gold["sense_macro_f1"],
            "sense_accuracy": gold["sense_accuracy"],
            "gloss_accuracy": gold["gloss_accuracy"],
            "sense_ece": gold["sense_ece"],
        },
        "metrics_path": str((Path(artifacts.output_dir) / "metrics.json").resolve()),
    }
    write_json(row, Path(artifacts.output_dir) / "v4_run_summary.json")
    return row


def aggregate_run_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for prefix in ("predicted_test", "gold_test"):
        for metric in ("sense_macro_f1", "sense_accuracy", "gloss_accuracy", "sense_ece"):
            values = [float(row[prefix][metric]) for row in rows]
            aggregate[f"{prefix}.{metric}"] = {
                "mean": fmean(values),
                "stdev": stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
    return aggregate


def compare_variants_to_baseline(summary: dict[str, Any], baseline_name: str) -> dict[str, Any]:
    rows = summary["variants"]
    baseline = next((row for row in rows if row["name"] == baseline_name), None)
    if baseline is None:
        raise ValueError(f"Baseline variant '{baseline_name}' not found")
    comparisons: list[dict[str, Any]] = []
    for row in rows:
        comparison = {
            "name": row["name"],
            "notes": row.get("notes"),
            "baseline_name": baseline_name,
        }
        for prefix in ("predicted_test", "gold_test"):
            for metric in ("sense_macro_f1", "sense_accuracy", "gloss_accuracy", "sense_ece"):
                comparison[f"{prefix}.{metric}"] = row[prefix][metric]
                comparison[f"{prefix}.{metric}.delta"] = row[prefix][metric] - baseline[prefix][metric]
        comparisons.append(comparison)
    return {
        "baseline": baseline,
        "comparisons": comparisons,
    }


def write_variant_comparison_report(
    summary_path: str | Path,
    output_path: str | Path,
    *,
    baseline_name: str,
) -> dict[str, Any]:
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    report = compare_variants_to_baseline(summary, baseline_name)
    report["summary_path"] = str(summary_path)
    write_json(report, output_path)
    return report


def run_variant_sweep(
    base_config_path: str | Path,
    variants: list[SweepVariant],
    output_root: str | Path,
    *,
    split: str = "test",
) -> dict[str, Any]:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    rows: list[dict[str, Any]] = []
    for index, variant in enumerate(variants, start=1):
        print(f"[v4] running {index}/{len(variants)}: {variant.name}", flush=True)
        rows.append(run_single_variant(base_config, variant, output_root, split=split))
    summary = {
        "base_config": str(base_config_path),
        "variants": rows,
        "aggregate": aggregate_run_rows(rows),
    }
    output_root = ensure_dir(output_root)
    write_json(summary, Path(output_root) / "summary.json")
    return summary


def run_seed_sweep(
    base_config_path: str | Path,
    output_root: str | Path,
    seeds: list[int],
    *,
    overrides: dict[str, Any] | None = None,
    split: str = "test",
) -> dict[str, Any]:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    rows: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds, start=1):
        variant_overrides = dict(overrides or {})
        variant_overrides["train.seed"] = seed
        variant = SweepVariant(name=f"seed_{seed}", overrides=variant_overrides, notes="seed sweep")
        print(f"[v4] seed sweep {index}/{len(seeds)}: seed={seed}", flush=True)
        rows.append(run_single_variant(base_config, variant, output_root, split=split))
    summary = {
        "base_config": str(base_config_path),
        "seeds": seeds,
        "runs": rows,
        "aggregate": aggregate_run_rows(rows),
    }
    output_root = ensure_dir(output_root)
    write_json(summary, Path(output_root) / "summary.json")
    return summary


def compare_seed_summaries(
    contextual_summary_path: str | Path,
    local_summary_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    contextual = json.loads(Path(contextual_summary_path).read_text(encoding="utf-8"))
    local = json.loads(Path(local_summary_path).read_text(encoding="utf-8"))
    contextual_runs = {int(row["seed"]): row for row in contextual["runs"]}
    local_runs = {int(row["seed"]): row for row in local["runs"]}
    paired: list[dict[str, Any]] = []
    for seed in sorted(contextual_runs):
        row: dict[str, Any] = {"seed": seed}
        for prefix in ("predicted_test", "gold_test"):
            for metric in ("sense_macro_f1", "sense_accuracy", "gloss_accuracy", "sense_ece"):
                delta = contextual_runs[seed][prefix][metric] - local_runs[seed][prefix][metric]
                row[f"{prefix}.{metric}.delta"] = delta
        paired.append(row)

    aggregate: dict[str, Any] = {}
    for prefix in ("predicted_test", "gold_test"):
        for metric in ("sense_macro_f1", "sense_accuracy", "gloss_accuracy", "sense_ece"):
            values = [row[f"{prefix}.{metric}.delta"] for row in paired]
            contextual_wins = sum(value > 0 for value in values) if metric != "sense_ece" else sum(value < 0 for value in values)
            aggregate[f"{prefix}.{metric}.delta"] = {
                "mean": fmean(values),
                "stdev": stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
                "wins_contextual": contextual_wins,
            }

    summary = {
        "contextual_summary_path": str(contextual_summary_path),
        "local_summary_path": str(local_summary_path),
        "paired_deltas": paired,
        "aggregate_deltas": aggregate,
    }
    write_json(summary, output_path)
    return summary


def _context_curve_variants(
    base_config: ExperimentConfig,
    *,
    manifest_3s: str | None = None,
    manifest_sentence: str | None = None,
) -> list[SweepVariant]:
    fps = base_config.data.target_fps
    variants = [
        SweepVariant(
            name="target_only",
            overrides={
                "model.baseline_mode": "local_only",
                "data.context_mode": "window",
                "data.left_context": 0,
                "data.right_context": 0,
            },
            notes="target only",
        ),
        SweepVariant(
            name="context_0p5s",
            overrides={
                "model.baseline_mode": "target_context",
                "data.context_mode": "window",
                "data.left_context": seconds_to_frames(0.5, fps),
                "data.right_context": seconds_to_frames(0.5, fps),
            },
            notes="target + 0.5s each side",
        ),
        SweepVariant(
            name="context_1p0s",
            overrides={
                "model.baseline_mode": "target_context",
                "data.context_mode": "window",
                "data.left_context": seconds_to_frames(1.0, fps),
                "data.right_context": seconds_to_frames(1.0, fps),
            },
            notes="target + 1.0s each side",
        ),
        SweepVariant(
            name="context_2p0s",
            overrides={
                "model.baseline_mode": "target_context",
                "data.context_mode": "window",
                "data.left_context": seconds_to_frames(2.0, fps),
                "data.right_context": seconds_to_frames(2.0, fps),
            },
            notes="target + 2.0s each side",
        ),
    ]
    if manifest_3s:
        variants.append(
            SweepVariant(
                name="context_3p0s",
                overrides={
                    "data.manifest_path": str(manifest_3s),
                    "model.baseline_mode": "target_context",
                    "data.context_mode": "window",
                    "data.left_context": seconds_to_frames(3.0, fps),
                    "data.right_context": seconds_to_frames(3.0, fps),
                },
                notes="target + 3.0s each side",
            )
        )
    if manifest_sentence:
        variants.append(
            SweepVariant(
                name="sentence_truncated",
                overrides={
                    "data.manifest_path": str(manifest_sentence),
                    "model.baseline_mode": "target_context",
                    "data.context_mode": "sentence",
                },
                notes="full sentence truncated by max_frames",
            )
        )
    return variants


def _left_right_variants(base_config: ExperimentConfig) -> list[SweepVariant]:
    fps = base_config.data.target_fps
    return [
        SweepVariant(
            name="left_0_right_2s",
            overrides={
                "model.baseline_mode": "right_context_only",
                "data.context_mode": "window",
                "data.left_context": 0,
                "data.right_context": seconds_to_frames(2.0, fps),
            },
            notes="right-only long context",
        ),
        SweepVariant(
            name="left_2_right_0s",
            overrides={
                "model.baseline_mode": "left_context_only",
                "data.context_mode": "window",
                "data.left_context": seconds_to_frames(2.0, fps),
                "data.right_context": 0,
            },
            notes="left-only long context",
        ),
        SweepVariant(
            name="left_1_right_1s",
            overrides={
                "model.baseline_mode": "target_context",
                "data.context_mode": "window",
                "data.left_context": seconds_to_frames(1.0, fps),
                "data.right_context": seconds_to_frames(1.0, fps),
            },
            notes="balanced short context",
        ),
        SweepVariant(
            name="left_2_right_1s",
            overrides={
                "model.baseline_mode": "target_context",
                "data.context_mode": "window",
                "data.left_context": seconds_to_frames(2.0, fps),
                "data.right_context": seconds_to_frames(1.0, fps),
            },
            notes="left long, right short",
        ),
        SweepVariant(
            name="left_1_right_2s",
            overrides={
                "model.baseline_mode": "target_context",
                "data.context_mode": "window",
                "data.left_context": seconds_to_frames(1.0, fps),
                "data.right_context": seconds_to_frames(2.0, fps),
            },
            notes="left short, right long",
        ),
    ]


def _context_baseline_variants() -> list[SweepVariant]:
    return [
        SweepVariant(
            name="local_only",
            overrides={"model.baseline_mode": "local_only"},
            notes="target only",
        ),
        SweepVariant(
            name="context_only",
            overrides={"model.baseline_mode": "context_only"},
            notes="sentence context only",
        ),
        SweepVariant(
            name="target_context",
            overrides={"model.baseline_mode": "target_context"},
            notes="target plus context",
        ),
    ]


def _target_mask_variants() -> list[SweepVariant]:
    return [
        SweepVariant(name="with_target_mask", overrides={"model.use_target_mask": True}),
        SweepVariant(name="without_target_mask", overrides={"model.use_target_mask": False}),
    ]


def ensure_preprocessed_manifest(
    *,
    input_manifest: str | Path,
    output_manifest: str | Path,
    output_dir: str | Path,
    clip_mode: str,
    frame_size: int,
    fps: float,
    context_left_seconds: float,
    context_right_seconds: float,
    skip_existing: bool = True,
) -> str:
    output_manifest = Path(output_manifest)
    output_dir = Path(output_dir)
    if skip_existing and output_manifest.exists():
        return str(output_manifest)
    command = [
        sys.executable,
        "-m",
        "salembohm.cli.preprocess",
        "--manifest",
        str(input_manifest),
        "--output-manifest",
        str(output_manifest),
        "--output-dir",
        str(output_dir),
        "--fps",
        str(fps),
        "--frame-size",
        str(frame_size),
        "--clip-mode",
        clip_mode,
        "--context-left-seconds",
        str(context_left_seconds),
        "--context-right-seconds",
        str(context_right_seconds),
        "--skip-existing",
    ]
    subprocess.run(command, check=True)
    return str(output_manifest)


def build_train_fraction_manifest(
    manifest_path: str | Path,
    output_manifest: str | Path,
    *,
    fraction: float,
    seed: int,
    group_by: str = "sentence_id",
) -> str:
    records = load_manifest(manifest_path)
    train_records = [record for record in records if record.split == "train"]
    grouped: dict[str, list[Any]] = defaultdict(list)
    for record in train_records:
        grouped[str(getattr(record, group_by) or record.metadata.get(group_by, ""))].append(record)
    keys = list(grouped)
    rng = random.Random(seed)
    rng.shuffle(keys)
    target_samples = max(1, int(round(len(train_records) * fraction)))
    selected_keys: list[str] = []
    selected_count = 0
    for key in keys:
        selected_keys.append(key)
        selected_count += len(grouped[key])
        if selected_count >= target_samples:
            break
    selected = set(selected_keys)
    filtered = [record for record in records if record.split != "train" or str(getattr(record, group_by) or record.metadata.get(group_by, "")) in selected]
    save_manifest(filtered, output_manifest)
    return str(output_manifest)


def _clone_batch(batch: dict[str, Any]) -> dict[str, Any]:
    cloned: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            cloned[key] = value.clone()
        elif isinstance(value, list):
            cloned[key] = list(value)
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned


def _mask_to_span_row(mask_row: torch.Tensor, valid_row: torch.Tensor) -> torch.Tensor:
    if not mask_row.any():
        return torch.tensor([0, 0], dtype=torch.long, device=mask_row.device)
    valid_len = int(valid_row.sum().item())
    start = int(mask_row.float().argmax().item())
    end = int(mask_row.shape[0] - 1 - mask_row.flip(dims=(0,)).float().argmax().item())
    start = max(0, min(start, valid_len - 1))
    end = max(start, min(end, valid_len - 1))
    return torch.tensor([start, end], dtype=torch.long, device=mask_row.device)


def _apply_new_target_masks(batch: dict[str, Any], masks: torch.Tensor) -> dict[str, Any]:
    modified = _clone_batch(batch)
    modified["target_mask"] = masks
    spans = torch.stack(
        [
            _mask_to_span_row(modified["target_mask"][idx], modified["valid_mask"][idx])
            for idx in range(modified["target_mask"].shape[0])
        ],
        dim=0,
    )
    modified["target_span"] = spans
    return modified


def make_target_mask_transform(mode: str, *, dilation: int = 2) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def transform(batch: dict[str, Any]) -> dict[str, Any]:
        target_mask = batch["target_mask"]
        valid_mask = batch["valid_mask"]
        updated = torch.zeros_like(target_mask)
        for idx in range(target_mask.shape[0]):
            mask = target_mask[idx]
            valid = valid_mask[idx]
            if not mask.any():
                continue
            start = int(mask.float().argmax().item())
            end = int(mask.shape[0] - 1 - mask.flip(dims=(0,)).float().argmax().item())
            if mode == "zero":
                continue
            if mode == "center_only":
                center = (start + end) // 2
                updated[idx, center] = True
                continue
            if mode == "dilated":
                start = max(0, start - dilation)
                end = min(int(valid.sum().item()) - 1, end + dilation)
                updated[idx, start : end + 1] = True
                continue
            raise ValueError(f"Unknown target mask mode: {mode}")
        updated &= valid_mask
        return _apply_new_target_masks(batch, updated)

    return transform


def make_span_shift_transform(shift: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def transform(batch: dict[str, Any]) -> dict[str, Any]:
        target_mask = batch["target_mask"]
        valid_mask = batch["valid_mask"]
        shifted = torch.zeros_like(target_mask)
        for idx in range(target_mask.shape[0]):
            mask = target_mask[idx]
            valid_len = int(valid_mask[idx].sum().item())
            if not mask.any():
                continue
            start = int(mask.float().argmax().item())
            end = int(mask.shape[0] - 1 - mask.flip(dims=(0,)).float().argmax().item())
            length = max(1, end - start + 1)
            new_start = max(0, min(valid_len - length, start + shift))
            new_end = new_start + length - 1
            shifted[idx, new_start : new_end + 1] = True
        shifted &= valid_mask
        return _apply_new_target_masks(batch, shifted)

    return transform


def make_span_resize_transform(delta: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def transform(batch: dict[str, Any]) -> dict[str, Any]:
        target_mask = batch["target_mask"]
        valid_mask = batch["valid_mask"]
        resized = torch.zeros_like(target_mask)
        for idx in range(target_mask.shape[0]):
            mask = target_mask[idx]
            valid_len = int(valid_mask[idx].sum().item())
            if not mask.any():
                continue
            start = int(mask.float().argmax().item())
            end = int(mask.shape[0] - 1 - mask.flip(dims=(0,)).float().argmax().item())
            start = max(0, start - delta)
            end = min(valid_len - 1, end + delta)
            if end < start:
                center = max(0, min(valid_len - 1, (start + end) // 2))
                start = center
                end = center
            resized[idx, start : end + 1] = True
        resized &= valid_mask
        return _apply_new_target_masks(batch, resized)

    return transform


def make_spatial_occlusion_transform(region: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def transform(batch: dict[str, Any]) -> dict[str, Any]:
        modified = _clone_batch(batch)
        rgb = modified["rgb"]
        height = rgb.shape[-2]
        width = rgb.shape[-1]
        h_third = max(1, height // 3)
        w_third = max(1, width // 3)
        if region == "top":
            rgb[:, :, :, :h_third, :] = 0.0
        elif region == "bottom":
            rgb[:, :, :, height - h_third :, :] = 0.0
        elif region == "left":
            rgb[:, :, :, :, :w_third] = 0.0
        elif region == "right":
            rgb[:, :, :, :, width - w_third :] = 0.0
        elif region == "center":
            top = max(0, height // 2 - h_third // 2)
            left = max(0, width // 2 - w_third // 2)
            rgb[:, :, :, top : top + h_third, left : left + w_third] = 0.0
        else:
            raise ValueError(f"Unknown occlusion region: {region}")
        return modified

    return transform


def make_context_transform(mode: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def transform(batch: dict[str, Any]) -> dict[str, Any]:
        modified = _clone_batch(batch)
        target_mask = batch["target_mask"]
        valid_mask = batch["valid_mask"]
        context_mask = valid_mask & ~target_mask
        if mode == "zero":
            modified["rgb"][context_mask] = 0.0
            modified["pose"][context_mask] = 0.0
            modified["face"][context_mask] = 0.0
            modified["hands"][context_mask] = 0.0
            return modified
        if mode == "shuffle":
            order = torch.arange(batch["rgb"].shape[0] - 1, -1, -1, device=batch["rgb"].device)
            donor_rgb = batch["rgb"][order].clone()
            donor_pose = batch["pose"][order].clone()
            donor_face = batch["face"][order].clone()
            donor_hands = batch["hands"][order].clone()
            modified["rgb"][context_mask] = donor_rgb[context_mask]
            modified["pose"][context_mask] = donor_pose[context_mask]
            modified["face"][context_mask] = donor_face[context_mask]
            modified["hands"][context_mask] = donor_hands[context_mask]
            return modified
        raise ValueError(f"Unknown context transform mode: {mode}")

    return transform


def _swap_context_from_donor(
    batch: dict[str, Any],
    donor_indices: torch.Tensor,
) -> dict[str, Any]:
    modified = _clone_batch(batch)
    target_mask = batch["target_mask"]
    valid_mask = batch["valid_mask"]
    context_mask = valid_mask & ~target_mask
    donor_rgb = batch["rgb"][donor_indices].clone()
    donor_pose = batch["pose"][donor_indices].clone()
    donor_face = batch["face"][donor_indices].clone()
    donor_hands = batch["hands"][donor_indices].clone()
    modified["rgb"][context_mask] = donor_rgb[context_mask]
    modified["pose"][context_mask] = donor_pose[context_mask]
    modified["face"][context_mask] = donor_face[context_mask]
    modified["hands"][context_mask] = donor_hands[context_mask]
    return modified


def make_counterfactual_context_swap_transform(mode: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def transform(batch: dict[str, Any]) -> dict[str, Any]:
        glosses = batch["target_gloss"]
        senses = batch["sense_label"]
        donor_indices: list[int] = []
        for idx, gloss in enumerate(glosses):
            candidates = [
                donor_idx
                for donor_idx, donor_gloss in enumerate(glosses)
                if donor_idx != idx and donor_gloss == gloss
            ]
            if mode == "same_gloss_other_sense":
                candidates = [donor_idx for donor_idx in candidates if senses[donor_idx] != senses[idx]]
            elif mode != "same_gloss":
                raise ValueError(f"Unknown counterfactual mode: {mode}")
            donor_indices.append(candidates[0] if candidates else idx)
        donor_tensor = torch.tensor(donor_indices, dtype=torch.long, device=batch["rgb"].device)
        return _swap_context_from_donor(batch, donor_tensor)

    return transform


def evaluate_transform_suite(
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    transforms: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
    *,
    split: str = "test",
    use_gold: bool = False,
) -> dict[str, Any]:
    config = ExperimentConfig.from_yaml(config_path)
    output_dir = ensure_dir(output_dir)
    if use_gold:
        config.model.sense_eval_gloss_source = "gold"
    bundle = build_dataset_bundle(config.data)
    loader = _loader_for_split(bundle, config, split)
    model = create_model(config, bundle)
    checkpoint = torch.load(checkpoint_path, map_location=config.train.device, weights_only=False)
    _load_checkpoint_into_model(model, checkpoint)
    device = torch.device(config.train.device)
    model.to(device)
    gloss_lookup = {idx: label for label, idx in bundle.gloss_to_id.items()}
    sense_lookup = {idx: label for label, idx in bundle.sense_to_id.items()}
    loss_fn = _make_loss_fn(bundle, config, device)

    output: dict[str, Any] = {}
    for name, transform in transforms.items():
        print(f"[v4] evaluating transform: {name}", flush=True)
        result = evaluate_model(
            model,
            loader,
            device,
            loss_fn=loss_fn,
            gloss_lookup=gloss_lookup,
            sense_lookup=sense_lookup,
            bootstrap_iterations=config.train.bootstrap_iterations,
            bootstrap_seed=config.train.seed + 777,
            batch_transform=transform,
        )
        output[name] = result.to_dict()
    write_json(output, Path(output_dir) / f"{split}_{'gold_' if use_gold else ''}transform_suite.json")
    return output


def build_standard_transform_suite() -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    return {
        "target_mask_zero": make_target_mask_transform("zero"),
        "target_mask_center_only": make_target_mask_transform("center_only"),
        "target_mask_dilated": make_target_mask_transform("dilated"),
        "target_shift_minus_2": make_span_shift_transform(-2),
        "target_shift_plus_2": make_span_shift_transform(2),
        "target_shift_minus_4": make_span_shift_transform(-4),
        "target_shift_plus_4": make_span_shift_transform(4),
        "target_expand_2": make_span_resize_transform(2),
        "target_shrink_1": make_span_resize_transform(-1),
        "occlusion_top": make_spatial_occlusion_transform("top"),
        "occlusion_bottom": make_spatial_occlusion_transform("bottom"),
        "occlusion_left": make_spatial_occlusion_transform("left"),
        "occlusion_right": make_spatial_occlusion_transform("right"),
        "occlusion_center": make_spatial_occlusion_transform("center"),
        "context_zero": make_context_transform("zero"),
        "context_shuffle": make_context_transform("shuffle"),
        "context_swap_same_gloss": make_counterfactual_context_swap_transform("same_gloss"),
        "context_swap_other_sense": make_counterfactual_context_swap_transform("same_gloss_other_sense"),
    }


def _metrics_payload(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["test"] if "test" in payload else payload


def per_gloss_study(
    contextual_metrics_path: str | Path,
    local_metrics_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    contextual = _metrics_payload(contextual_metrics_path)
    local = _metrics_payload(local_metrics_path)
    contextual_labels = contextual["predictions"]["gloss_labels"]
    counts = Counter(contextual_labels)
    rows: list[dict[str, Any]] = []
    glosses = sorted(set(contextual["per_gloss_accuracy"]) | set(local["per_gloss_accuracy"]))
    for gloss in glosses:
        contextual_conf = np.asarray(contextual["per_gloss_confusion"][gloss], dtype=np.int64)
        local_conf = np.asarray(local["per_gloss_confusion"][gloss], dtype=np.int64)
        row = {
            "gloss": gloss,
            "num_examples": counts.get(gloss, 0),
            "local_f1": macro_f1_from_confusion(local_conf),
            "contextual_f1": macro_f1_from_confusion(contextual_conf),
            "delta_f1": macro_f1_from_confusion(contextual_conf) - macro_f1_from_confusion(local_conf),
            "local_accuracy": float(local["per_gloss_accuracy"].get(gloss, 0.0)),
            "contextual_accuracy": float(contextual["per_gloss_accuracy"].get(gloss, 0.0)),
            "delta_accuracy": float(contextual["per_gloss_accuracy"].get(gloss, 0.0)) - float(local["per_gloss_accuracy"].get(gloss, 0.0)),
            "local_auroc": local["per_gloss_auroc"].get(gloss),
            "contextual_auroc": contextual["per_gloss_auroc"].get(gloss),
        }
        rows.append(row)
    rows.sort(key=lambda row: (row["delta_f1"], row["delta_accuracy"], row["gloss"]), reverse=True)
    summary = {
        "contextual_metrics_path": str(contextual_metrics_path),
        "local_metrics_path": str(local_metrics_path),
        "rows": rows,
    }
    output_dir = ensure_dir(output_dir)
    write_json(summary, Path(output_dir) / "per_gloss_study.json")
    csv_path = Path(output_dir) / "per_gloss_study.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def confusion_analysis(metrics_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    payload = _metrics_payload(metrics_path)
    sense_lookup = payload["predictions"]["sense_lookup"]
    rows: list[dict[str, Any]] = []
    for gloss, confusion in payload["per_gloss_confusion"].items():
        matrix = np.asarray(confusion, dtype=np.int64)
        active_rows = np.flatnonzero(matrix.sum(axis=1) > 0)
        active_cols = np.flatnonzero(matrix.sum(axis=0) > 0)
        if len(active_rows) == 0:
            continue
        for idx in active_rows.tolist():
            tp = int(matrix[idx, idx])
            support = int(matrix[idx].sum())
            precision = tp / max(1, int(matrix[:, idx].sum()))
            recall = tp / max(1, support)
            label = sense_lookup[idx]
            rows.append(
                {
                    "gloss": gloss,
                    "sense_label": label,
                    "support": support,
                    "precision": precision,
                    "recall": recall,
                    "true_positive": tp,
                    "cross_gloss_error_rate": 1.0 - float(matrix[idx, active_cols].sum()) / max(1, support),
                }
            )
    summary = {"metrics_path": str(metrics_path), "rows": rows}
    output_dir = ensure_dir(output_dir)
    write_json(summary, Path(output_dir) / "confusion_analysis.json")
    return summary


def calibration_report(metrics_path: str | Path, output_dir: str | Path, *, bins: int = 10) -> dict[str, Any]:
    payload = _metrics_payload(metrics_path)
    sense_true = np.asarray(payload["predictions"]["sense_true"], dtype=np.int64)
    probabilities = np.asarray(payload["probabilities"]["sense"], dtype=np.float32)
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    bucket_ids = np.clip((confidences * bins).astype(int), 0, bins - 1)
    buckets: list[dict[str, Any]] = []
    for bucket in range(bins):
        mask = bucket_ids == bucket
        if not mask.any():
            buckets.append(
                {
                    "bucket": bucket,
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                }
            )
            continue
        buckets.append(
            {
                "bucket": bucket,
                "count": int(mask.sum()),
                "mean_confidence": float(confidences[mask].mean()),
                "accuracy": float((predictions[mask] == sense_true[mask]).mean()),
            }
        )
    summary = {
        "metrics_path": str(metrics_path),
        "ece": payload["sense_ece"],
        "buckets": buckets,
    }
    output_dir = ensure_dir(output_dir)
    write_json(summary, Path(output_dir) / "calibration_report.json")
    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = [bucket["mean_confidence"] or 0.0 for bucket in buckets]
        ys = [bucket["accuracy"] or 0.0 for bucket in buckets]
        weights = [bucket["count"] for bucket in buckets]
        ax.scatter(xs, ys, s=[max(20, count) for count in weights], alpha=0.7)
        ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title("Reliability Diagram")
        fig.tight_layout()
        fig.savefig(Path(output_dir) / "reliability_diagram.png", dpi=180)
        plt.close(fig)
    return summary


def gold_conditioning_gap_report(
    predicted_metrics_path: str | Path,
    gold_metrics_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    predicted = _metrics_payload(predicted_metrics_path)
    gold = _metrics_payload(gold_metrics_path)
    report = {
        "predicted_metrics_path": str(predicted_metrics_path),
        "gold_metrics_path": str(gold_metrics_path),
        "predicted": {
            "sense_macro_f1": predicted["sense_macro_f1"],
            "sense_accuracy": predicted["sense_accuracy"],
            "gloss_accuracy": predicted["gloss_accuracy"],
            "sense_ece": predicted["sense_ece"],
        },
        "gold": {
            "sense_macro_f1": gold["sense_macro_f1"],
            "sense_accuracy": gold["sense_accuracy"],
            "gloss_accuracy": gold["gloss_accuracy"],
            "sense_ece": gold["sense_ece"],
        },
        "delta_gold_minus_predicted": {
            "sense_macro_f1": gold["sense_macro_f1"] - predicted["sense_macro_f1"],
            "sense_accuracy": gold["sense_accuracy"] - predicted["sense_accuracy"],
            "gloss_accuracy": gold["gloss_accuracy"] - predicted["gloss_accuracy"],
            "sense_ece": gold["sense_ece"] - predicted["sense_ece"],
        },
    }
    write_json(report, output_path)
    return report


def collect_embeddings(
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    split: str = "test",
    use_gold: bool = False,
    projection_method: str = "auto",
) -> dict[str, Any]:
    config = ExperimentConfig.from_yaml(config_path)
    if use_gold:
        config.model.sense_eval_gloss_source = "gold"
    bundle = build_dataset_bundle(config.data)
    loader = _loader_for_split(bundle, config, split)
    model = create_model(config, bundle)
    checkpoint = torch.load(checkpoint_path, map_location=config.train.device, weights_only=False)
    _load_checkpoint_into_model(model, checkpoint)
    device = torch.device(config.train.device)
    model.to(device)
    model.eval()

    gloss_lookup = {idx: label for label, idx in bundle.gloss_to_id.items()}
    sense_lookup = {idx: label for label, idx in bundle.sense_to_id.items()}
    sample_ids: list[str] = []
    gloss_labels: list[str] = []
    sense_labels: list[str] = []
    pred_gloss_labels: list[str] = []
    pred_sense_labels: list[str] = []
    embeddings: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            prepared = move_batch_to_device(batch, device)
            outputs = model(prepared)
            gloss_pred = outputs["gloss_logits"].argmax(dim=-1).detach().cpu().tolist()
            sense_pred = outputs["sense_logits"].argmax(dim=-1).detach().cpu().tolist()
            emb = outputs["embedding"].detach().cpu().numpy()
            sample_ids.extend(batch["sample_id"])
            gloss_labels.extend(batch["target_gloss"])
            sense_labels.extend(batch["sense_label"])
            pred_gloss_labels.extend(gloss_lookup[idx] for idx in gloss_pred)
            pred_sense_labels.extend(sense_lookup[idx] for idx in sense_pred)
            embeddings.append(emb)

    embedding_matrix = np.concatenate(embeddings, axis=0)
    projection, resolved_projection_method = project_embeddings(embedding_matrix, projection_method)

    silhouette_rows: list[dict[str, Any]] = []
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, gloss in enumerate(gloss_labels):
        grouped_indices[gloss].append(idx)
    for gloss, indices in grouped_indices.items():
        local_labels = [sense_labels[idx] for idx in indices]
        if len(set(local_labels)) < 2 or len(indices) < 4:
            continue
        encoded_labels = np.asarray([sorted(set(local_labels)).index(label) for label in local_labels], dtype=np.int64)
        local_embeddings = embedding_matrix[np.asarray(indices, dtype=np.int64)]
        silhouette_rows.append(
            {
                "gloss": gloss,
                "num_examples": len(indices),
                "silhouette": float(silhouette_score(local_embeddings, encoded_labels)),
            }
        )

    output_dir = ensure_dir(output_dir)
    np.savez_compressed(
        Path(output_dir) / "embeddings.npz",
        sample_id=np.asarray(sample_ids),
        gloss_label=np.asarray(gloss_labels),
        sense_label=np.asarray(sense_labels),
        pred_gloss_label=np.asarray(pred_gloss_labels),
        pred_sense_label=np.asarray(pred_sense_labels),
        embeddings=embedding_matrix,
        projection=projection,
    )
    summary = {
        "config_path": str(config_path),
        "checkpoint_path": str(checkpoint_path),
        "split": split,
        "use_gold": use_gold,
        "projection_method": resolved_projection_method,
        "num_samples": int(embedding_matrix.shape[0]),
        "embedding_dim": int(embedding_matrix.shape[1]),
        "per_gloss_silhouette": sorted(silhouette_rows, key=lambda row: row["silhouette"], reverse=True),
    }
    write_json(summary, Path(output_dir) / "embedding_summary.json")

    if plt is not None:
        fig, ax = plt.subplots(figsize=(8, 6))
        color_ids = {label: idx for idx, label in enumerate(sorted(set(sense_labels)))}
        colors = [color_ids[label] for label in sense_labels]
        scatter = ax.scatter(projection[:, 0], projection[:, 1], c=colors, s=14, alpha=0.7, cmap="tab20")
        ax.set_title("Embedding Projection by Sense")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        fig.colorbar(scatter, ax=ax)
        fig.tight_layout()
        fig.savefig(Path(output_dir) / "embedding_projection.png", dpi=180)
        plt.close(fig)

    return summary


def project_embeddings(
    embedding_matrix: np.ndarray,
    projection_method: str = "auto",
) -> tuple[np.ndarray, str]:
    num_samples = int(embedding_matrix.shape[0])
    if num_samples <= 1:
        return np.zeros((num_samples, 2), dtype=np.float32), "pca"

    method = projection_method
    if method == "auto":
        if UMAP is not None and num_samples >= 10:
            method = "umap"
        elif num_samples >= 5:
            method = "tsne"
        else:
            method = "pca"

    if method == "umap":
        if UMAP is None:
            raise RuntimeError("projection_method='umap' requested but umap-learn is not installed")
        neighbors = max(2, min(15, num_samples // 10 if num_samples >= 20 else num_samples - 1))
        reducer = UMAP(
            n_components=2,
            n_neighbors=neighbors,
            min_dist=0.1,
            metric="euclidean",
            random_state=13,
        )
        return reducer.fit_transform(embedding_matrix), "umap"
    if method == "tsne":
        if num_samples < 5:
            return PCA(n_components=2).fit_transform(embedding_matrix), "pca"
        perplexity = max(2, min(30, num_samples // 4))
        projection = TSNE(
            n_components=2,
            random_state=13,
            init="pca",
            learning_rate="auto",
            perplexity=perplexity,
        ).fit_transform(embedding_matrix)
        return projection, "tsne"
    if method == "pca":
        return PCA(n_components=2).fit_transform(embedding_matrix), "pca"
    raise ValueError(f"Unknown projection method: {projection_method}")


def render_metric_curve(summary: dict[str, Any], output_dir: str | Path, *, title: str) -> None:
    if plt is None:
        return
    output_dir = ensure_dir(output_dir)
    names = [row["name"] for row in summary["variants"]]
    predicted_f1 = [row["predicted_test"]["sense_macro_f1"] for row in summary["variants"]]
    gold_f1 = [row["gold_test"]["sense_macro_f1"] for row in summary["variants"]]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(names, predicted_f1, marker="o", label="sense_macro_f1")
    ax.plot(names, gold_f1, marker="o", label="gold sense_macro_f1")
    ax.set_ylabel("Macro-F1")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "curve.png", dpi=180)
    plt.close(fig)


def run_context_curve(
    base_config_path: str | Path,
    output_root: str | Path,
    *,
    manifest_3s: str | None = None,
    manifest_sentence: str | None = None,
) -> dict[str, Any]:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _context_curve_variants(base_config, manifest_3s=manifest_3s, manifest_sentence=manifest_sentence)
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="Context Curve")
    return summary


def run_left_right_sweep(base_config_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    variants = _left_right_variants(base_config)
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="Left/Right Context Sweep")
    return summary


def run_context_baseline_suite(base_config_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    summary = run_variant_sweep(base_config_path, _context_baseline_variants(), output_root)
    render_metric_curve(summary, output_root, title="Context Baselines")
    return summary


def run_target_mask_suite(base_config_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    summary = run_variant_sweep(base_config_path, _target_mask_variants(), output_root)
    render_metric_curve(summary, output_root, title="Target Mask Ablation")
    return summary


def run_learning_curve(
    base_config_path: str | Path,
    output_root: str | Path,
    *,
    fractions: list[float],
    manifests_root: str | Path,
    extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_config = ExperimentConfig.from_yaml(base_config_path)
    manifests_root = ensure_dir(manifests_root)
    variants: list[SweepVariant] = []
    for fraction in fractions:
        label = f"{int(round(fraction * 100)):03d}pct"
        manifest_path = build_train_fraction_manifest(
            base_config.data.manifest_path,
            Path(manifests_root) / f"train_fraction_{label}.jsonl",
            fraction=fraction,
            seed=base_config.train.seed,
        )
        variants.append(
            SweepVariant(
                name=label,
                overrides={"data.manifest_path": str(manifest_path), **(extra_overrides or {})},
                notes=f"{fraction:.0%} of the training set",
            )
        )
    summary = run_variant_sweep(base_config_path, variants, output_root)
    render_metric_curve(summary, output_root, title="Learning Curve")
    return summary
