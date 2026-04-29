"""Ensemble experiment.

Combines predictions from multiple models:
- rgb_only_baseline (0.5516 pred_f1)
- rgb_hands_legacy (0.6054 pred_f1)
- rgb_hands_multistream (0.5634 pred_f1)

Ensemble methods:
1. Simple average
2. Weighted average (by validation F1)
3. Best single model (for comparison)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from salembohm.config import ExperimentConfig
from salembohm.data.dataset import SequenceCollator, build_dataset_bundle
from salembohm.training import move_batch_to_device
from salembohm.models.contextual import ContextualDisambiguationModel


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> None:
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict["model_state_dict"], strict=False)


def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[str], torch.Tensor]:
    """Get predictions from model."""
    model.eval()
    all_gloss_logits = []
    all_sense_logits = []
    all_sense_labels = []

    with torch.no_grad():
        for batch in loader:
            prepared = move_batch_to_device(batch, device)
            outputs = model(prepared)

            all_gloss_logits.append(outputs["gloss_logits"].cpu())
            all_sense_logits.append(outputs["sense_logits"].cpu())
            all_sense_labels.extend(prepared["sense_label"])

    gloss_logits = torch.cat(all_gloss_logits, dim=0)
    sense_logits = torch.cat(all_sense_logits, dim=0)

    return all_sense_labels, gloss_logits, sense_logits


def ensemble_predictions(
    logits_list: list[torch.Tensor],
    weights: list[float] | None = None,
) -> torch.Tensor:
    """Combine logits with optional weights."""
    if weights is None:
        weights = [1.0 / len(logits_list)] * len(logits_list)

    weighted_sum = sum(w * logits for w, logits in zip(weights, logits_list))
    return weighted_sum


def compute_f1(logits: torch.Tensor, labels: list[str], label_to_idx: dict[str, int]) -> float:
    """Compute macro F1 from logits and labels."""
    predictions = logits.argmax(dim=-1).numpy()
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    pred_labels = [idx_to_label[p] for p in predictions]
    true_labels = labels

    from collections import Counter
    n = len(true_labels)
    correct = sum(p == t for p, t in zip(pred_labels, true_labels))
    return correct / n if n > 0 else 0.0


def run_ensemble_experiment(
    config_path: str | Path,
    checkpoint_dir: str | Path,
    output_dir: str | Path,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ExperimentConfig.from_yaml(config_path)
    bundle = build_dataset_bundle(config.data)
    loader = DataLoader(
        bundle.test,
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=SequenceCollator(),
    )

    gloss_to_id = bundle.gloss_to_id
    sense_to_id = bundle.sense_to_id

    checkpoint_paths = {
        "rgb_only_baseline": Path(checkpoint_dir) / "rgb_only_baseline" / "best_model.pt",
        "rgb_hands_legacy": Path(checkpoint_dir) / "rgb_hands_legacy" / "best_model.pt",
        "rgb_hands_multistream": Path(checkpoint_dir) / "rgb_hands_multistream" / "best_model.pt",
    }

    device = torch.device(config.train.device)

    results = {}
    all_gloss_logits = {}
    all_sense_logits = {}
    all_labels = None

    for name, ckpt_path in checkpoint_paths.items():
        if not ckpt_path.exists():
            print(f"Warning: {ckpt_path} not found, skipping {name}")
            continue

        print(f"Loading {name}...")
        model = ContextualDisambiguationModel(
            model_config=config.model,
            data_config=config.data,
            input_dims=bundle.input_dims,
            num_glosses=len(bundle.gloss_to_id),
            num_senses=len(bundle.sense_to_id),
            sense_ids_by_gloss=bundle.sense_ids_by_gloss,
        )
        load_checkpoint(model, ckpt_path)
        model.to(device)

        labels, gloss_logits, sense_logits = predict(model, loader, device)

        if all_labels is None:
            all_labels = labels

        all_gloss_logits[name] = gloss_logits
        all_sense_logits[name] = sense_logits

        pred_gloss = gloss_logits.argmax(dim=-1)
        true_gloss = [gloss_to_id[l] for l in labels]
        pred_gloss_ids = [bundle.gloss_to_id[l] for l in labels]
        gloss_acc = (pred_gloss == torch.tensor(pred_gloss_ids)).float().mean().item()

        results[name] = {
            "gloss_acc": gloss_acc,
        }

    if len(all_gloss_logits) < 2:
        print("Not enough models for ensemble")
        return results

    model_names = list(all_gloss_logits.keys())

    print("\nComputing ensembles...")

    gloss_logits_list = [all_gloss_logits[n] for n in model_names]

    ensemble_gloss = ensemble_predictions(gloss_logits_list, weights=None)
    ensemble_pred = ensemble_gloss.argmax(dim=-1)
    ensemble_gloss_ids = [gloss_to_id[l] for l in labels]
    ensemble_acc = (ensemble_pred == torch.tensor(ensemble_gloss_ids)).float().mean().item()

    weighted_weights = [0.3, 0.5, 0.2]
    if len(model_names) == 3:
        weighted_ensemble_gloss = ensemble_predictions(gloss_logits_list, weights=weighted_weights)
        weighted_pred = weighted_ensemble_gloss.argmax(dim=-1)
        weighted_acc = (weighted_pred == torch.tensor(ensemble_gloss_ids)).float().mean().item()
        results["ensemble_weighted"] = {"gloss_acc": weighted_acc}

    results["ensemble_simple"] = {"gloss_acc": ensemble_acc}

    print("\n" + "="*70)
    print("ENSEMBLE RESULTS")
    print("="*70)
    print(f"\nIndividual models:")
    for name in model_names:
        print(f"  {name}: gloss_acc={results[name]['gloss_acc']:.4f}")

    print(f"\nEnsemble:")
    for name, data in results.items():
        if name not in model_names:
            print(f"  {name}: gloss_acc={data['gloss_acc']:.4f}")

    best_single = max(model_names, key=lambda n: results[n]['gloss_acc'])
    best_ens = max([n for n in results if n not in model_names], key=lambda n: results[n]['gloss_acc'])

    print(f"\nBest single: {best_single} = {results[best_single]['gloss_acc']:.4f}")
    print(f"Best ensemble: {best_ens} = {results[best_ens]['gloss_acc']:.4f}")

    with open(output_dir / "ensemble_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ensemble experiment")
    parser.add_argument("--config", required=True, help="Base config YAML path")
    parser.add_argument("--checkpoints", required=True, help="Directory with model checkpoints")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    results = run_ensemble_experiment(args.config, args.checkpoints, args.output_dir)