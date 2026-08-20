from __future__ import annotations

import argparse
from pathlib import Path

from salembohm.config import DataConfig
from salembohm.segmentation_training import fit_segmentation


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sign language segmentation model")
    parser.add_argument("--manifest", type=str, required=True, help="Path to manifest file")
    parser.add_argument("--corpus", type=str, help="Path to corpus (alternative to manifest)")
    parser.add_argument("--poses", type=str, help="Path to poses directory")
    parser.add_argument("--output-dir", type=str, default="artifacts/segmentation", help="Output directory")
    parser.add_argument("--epochs", type=int, default=500, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--num-frames", type=int, default=1024, help="Number of frames per sample")
    parser.add_argument("--hidden-dim", type=int, default=384, help="Hidden dimension")
    parser.add_argument("--encoder-depth", type=int, default=4, help="Transformer encoder depth")
    parser.add_argument("--attn-nhead", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--dice-loss-weight", type=float, default=1.5, help="Dice loss weight")
    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=13, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of data loader workers")

    args = parser.parse_args()

    data_config = DataConfig(
        manifest_path=args.manifest or "",
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        target_fps=25.0,
        max_frames=args.num_frames,
    )

    fit_segmentation(
        data_config=data_config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_frames=args.num_frames,
        hidden_dim=args.hidden_dim,
        encoder_depth=args.encoder_depth,
        num_heads=args.attn_nhead,
        learning_rate=args.learning_rate,
        dice_weight=args.dice_loss_weight,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()