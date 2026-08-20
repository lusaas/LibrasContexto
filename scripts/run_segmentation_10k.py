from __future__ import annotations

import os
from pathlib import Path

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
torch.backends.cudnn.enabled = False

from salembohm.config import DataConfig
from salembohm.segmentation_training import fit_segmentation
from salembohm.utils.seed import seed_everything
from salembohm.data.manifest import load_manifest
import json


def main() -> None:
    seed_everything(42)

    manifest_path = "data/manifests/phoenix_token_manifest.jsonl"
    records = load_manifest(manifest_path)
    all_train_records = [r for r in records if r.split == "train"]
    all_val_records = [r for r in records if r.split == "val"]

    import random
    random.seed(42)
    sampled_train_records = random.sample(all_train_records, min(10000, len(all_train_records)))

    temp_manifest = Path("/tmp/train_10k_manifest.jsonl")
    with open(temp_manifest, "w") as f:
        for r in sampled_train_records:
            f.write(json.dumps(r.to_dict()) + "\n")

    val_manifest = Path("/tmp/val_manifest.jsonl")
    with open(val_manifest, "w") as f:
        for r in all_val_records:
            f.write(json.dumps(r.to_dict()) + "\n")

    data_config = DataConfig(
        manifest_path=str(temp_manifest),
        root_landmark_index=0,
        scale_pair=(11, 12),
        use_kinematics=True,
        use_advanced_kinematics=False,
        target_fps=25.0,
        num_workers=0,
    )

    val_data_config = DataConfig(
        manifest_path=str(val_manifest),
        root_landmark_index=0,
        scale_pair=(11, 12),
        use_kinematics=True,
        use_advanced_kinematics=False,
        target_fps=25.0,
        num_workers=0,
    )

    artifacts = fit_segmentation(
        data_config=data_config,
        val_data_config=val_data_config,
        epochs=25,
        batch_size=8,
        hidden_dim=384,
        encoder_depth=4,
        num_heads=8,
        learning_rate=3e-4,
        dice_weight=1.5,
        boundary_weight=3.0,
        length_weight=0.5,
        focal_weight=3.0,
        patience=30,
        seed=42,
        device="cuda",
        output_dir="artifacts/segmentation_10k_25ep",
    )

    print("\n" + "="*80)
    print("TRAINING COMPLETE - FINAL RESULTS")
    print("="*80)
    print(f"Checkpoint: {artifacts['checkpoint_path']}")
    print(f"\nBest Metrics (sign segmentation):")
    for k, v in artifacts['best_metrics'].items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()