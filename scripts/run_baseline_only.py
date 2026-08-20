#!/usr/bin/env python3
"""Quick experiment runner - baseline only"""

import json
import random
from pathlib import Path

from salembohm.config import DataConfig
from salembohm.data.manifest import load_manifest
from salembohm.segmentation_training import fit_segmentation_benchmark
from salembohm.utils.seed import seed_everything

def main():
    seed_everything(42)

    print("Loading manifest...")
    manifest_path = "data/manifests/phoenix_token_manifest.jsonl"
    all_records = load_manifest(manifest_path)

    train_records = random.sample([r for r in all_records if r.split == "train"], 10000)
    val_records = random.sample([r for r in all_records if r.split == "val"], 1000)
    test_records = random.sample([r for r in all_records if r.split == "test"], 1000)

    print(f"Dataset: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)}")

    data_config = DataConfig(
        manifest_path=manifest_path,
        root_landmark_index=0,
        scale_pair=(11, 12),
        use_kinematics=True,
        use_advanced_kinematics=False,
        target_fps=25.0,
        num_workers=0,
    )

    print("\n" + "="*80)
    print("Running Baseline Experiment (fps_aug=False, frame_dropout=False, no_face=False, attention_mask=True)")
    print("="*80 + "\n")

    results = fit_segmentation_benchmark(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        data_config=data_config,
        epochs=25,
        batch_size=8,
        hidden_dim=384,
        encoder_depth=4,
        num_heads=8,
        patience=30,
        output_dir="artifacts/experiments/00_baseline",
        fps_aug_enabled=False,
        frame_dropout_enabled=False,
        body_part_dropout_enabled=False,
        no_face=False,
        use_attention_mask=True,
    )

    output_dir = Path("artifacts/experiments/00_baseline")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "experiment_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "experiment_name": "00_baseline",
            "config": {
                "fps_aug_enabled": False,
                "frame_dropout_enabled": False,
                "body_part_dropout_enabled": False,
                "no_face": False,
                "use_attention_mask": True,
            },
            "best_val": results["best_val"],
            "test": results["test"],
            "best_epoch": results["best_epoch"],
            "dataset_sizes": {
                "train": len(train_records),
                "val": len(val_records),
                "test": len(test_records),
            },
        }, f, indent=2)

    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE - BASELINE")
    print("="*80)
    print(f"\nBest Val Accuracy: {results['best_val']['sign_accuracy']:.4f}")
    print(f"Best Val Dice: {results['best_val']['sign_dice']:.4f}")
    print(f"Best Val IoU: {results['best_val']['sign_iou']:.4f}")
    print(f"\nTest Accuracy: {results['test']['sign_accuracy']:.4f}")
    print(f"Test Dice: {results['test']['sign_dice']:.4f}")
    print(f"Test IoU: {results['test']['sign_iou']:.4f}")
    print(f"Test F1: {results['test']['sign_f1']:.4f}")
    print(f"Test Precision: {results['test']['sign_precision']:.4f}")
    print(f"Test Recall: {results['test']['sign_recall']:.4f}")
    print(f"Test AUC-ROC: {results['test']['sign_auc_roc']:.4f}")
    print(f"\nCheckpoint: {output_dir}/best.ckpt")
    print(f"Results: {results_path}")

if __name__ == "__main__":
    main()