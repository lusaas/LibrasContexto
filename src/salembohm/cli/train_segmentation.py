from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
torch.backends.cudnn.enabled = False

from salembohm.config import DataConfig
from salembohm.segmentation_training import fit_segmentation
from salembohm.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sign segmentation model with optimized architecture.")
    parser.add_argument("--manifest", type=str, default="data/manifests/phoenix_token_manifest.jsonl")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default="artifacts/segmentation_v2")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    data_config = DataConfig(
        manifest_path=args.manifest,
        root_landmark_index=0,
        scale_pair=(11, 12),
        use_kinematics=True,
        use_advanced_kinematics=False,
        target_fps=25.0,
        num_workers=0,
    )

    artifacts = fit_segmentation(
        data_config=data_config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=384,
        encoder_depth=4,
        num_heads=8,
        learning_rate=3e-4,
        dice_weight=1.5,
        boundary_weight=3.0,
        length_weight=0.5,
        focal_weight=3.0,
        patience=15,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
    )

    print(f"Training complete!")
    print(f"Checkpoint: {artifacts['checkpoint_path']}")
    print(f"Best metrics: {artifacts['best_metrics']}")


if __name__ == "__main__":
    main()