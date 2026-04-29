from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from salembohm.config import ExperimentConfig
from salembohm.data.dataset import SequenceCollator, build_dataset_bundle
from salembohm.explainability import evaluate_ablation_suite
from salembohm.losses import compute_class_weights, multitask_loss
from salembohm.training import create_model, evaluate_model
from salembohm.utils.io import ensure_dir, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-ablations", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    bundle = build_dataset_bundle(config.data)
    dataset = {"train": bundle.train, "val": bundle.val, "test": bundle.test}[args.split]
    loader_kwargs = {
        "batch_size": config.data.eval_batch_size,
        "shuffle": False,
        "num_workers": config.data.num_workers,
        "collate_fn": SequenceCollator(),
        "pin_memory": str(config.train.device).startswith("cuda"),
    }
    if config.data.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    dataloader = DataLoader(
        dataset,
        **loader_kwargs,
    )

    model = create_model(config, bundle)
    checkpoint = torch.load(args.checkpoint, map_location=config.train.device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(config.train.device)
    model.to(device)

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

    gloss_lookup = {idx: label for label, idx in bundle.gloss_to_id.items()}
    sense_lookup = {idx: label for label, idx in bundle.sense_to_id.items()}
    result = evaluate_model(
        model,
        dataloader,
        device,
        loss_fn=loss_fn,
        gloss_lookup=gloss_lookup,
        sense_lookup=sense_lookup,
        bootstrap_iterations=config.train.bootstrap_iterations,
        bootstrap_seed=config.train.seed,
    )
    output_dir = ensure_dir(args.output_dir)
    write_json(result.to_dict(), Path(output_dir) / f"{args.split}_metrics.json")

    if args.run_ablations:
        ablations = evaluate_ablation_suite(
            model,
            dataloader,
            device,
            loss_fn=loss_fn,
            gloss_lookup=gloss_lookup,
            sense_lookup=sense_lookup,
            bootstrap_iterations=config.train.bootstrap_iterations,
            bootstrap_seed=config.train.seed,
        )
        write_json(ablations, Path(output_dir) / f"{args.split}_ablations.json")

    print(f"{args.split} sense_macro_f1: {result.sense_macro_f1:.4f}")
    print(f"{args.split} sense_accuracy: {result.sense_accuracy:.4f}")


if __name__ == "__main__":
    main()
