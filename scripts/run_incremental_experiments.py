from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch

from salembohm.config import DataConfig
from salembohm.data.manifest import load_manifest
from salembohm.data.schema import SampleRecord
from salembohm.segmentation_training import fit_segmentation_benchmark


PHOENIX_ORIGINAL_SPLITS = {
    "train": 55278,
    "val": 3734,
    "test": 3485,
}

DEFAULT_SUBSAMPLES = {
    "train": 10000,
    "val": 1000,
    "test": 1000,
}

EPOCHS = 25
BATCH_SIZE = 8
HIDDEN_DIM = 384
ENCODER_DEPTH = 4
NUM_HEADS = 8
PATIENCE = 30
SEED = 42


def create_benchmark_splits(
    all_records: list[SampleRecord],
    train_size: int | None = None,
    val_size: int | None = None,
    test_size: int | None = None,
    use_original_splits: bool = False,
    seed: int = SEED,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    train_records = [r for r in all_records if r.split == "train"]
    val_records = [r for r in all_records if r.split == "val"]
    test_records = [r for r in all_records if r.split == "test"]

    if use_original_splits:
        print(f"Using original PHOENIX-2014T splits: train={len(train_records)}, val={len(val_records)}, test={len(test_records)}")
        return train_records, val_records, test_records

    random.seed(seed)

    if train_size is not None and len(train_records) > train_size:
        train_records = random.sample(train_records, train_size)
        print(f"Sampled train: {len(train_records)} from {PHOENIX_ORIGINAL_SPLITS['train']}")

    if val_size is not None and len(val_records) > val_size:
        val_records = random.sample(val_records, val_size)
        print(f"Sampled val: {len(val_records)} from {PHOENIX_ORIGINAL_SPLITS['val']}")

    if test_size is not None and len(test_records) > test_size:
        test_records = random.sample(test_records, test_size)
        print(f"Sampled test: {len(test_records)} from {PHOENIX_ORIGINAL_SPLITS['test']}")

    return train_records, val_records, test_records


def save_benchmark_manifests(
    train_records: list[SampleRecord],
    val_records: list[SampleRecord],
    test_records: list[SampleRecord],
    output_dir: str = "/tmp/benchmark_manifests",
) -> tuple[str, str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_manifest = output_path / "train_manifest.jsonl"
    val_manifest = output_path / "val_manifest.jsonl"
    test_manifest = output_path / "test_manifest.jsonl"

    with open(train_manifest, "w") as f:
        for r in train_records:
            f.write(json.dumps(r.to_dict()) + "\n")

    with open(val_manifest, "w") as f:
        for r in val_records:
            f.write(json.dumps(r.to_dict()) + "\n")

    with open(test_manifest, "w") as f:
        for r in test_records:
            f.write(json.dumps(r.to_dict()) + "\n")

    return str(train_manifest), str(val_manifest), str(test_manifest)


def run_experiment(
    experiment_name: str,
    train_records: list[SampleRecord],
    val_records: list[SampleRecord],
    test_records: list[SampleRecord],
    data_config: DataConfig,
    output_dir: str = "artifacts/experiments",
    **kwargs,
) -> dict[str, Any]:
    output_path = Path(output_dir) / experiment_name
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"Running experiment: {experiment_name}")
    print(f"Config: {kwargs}")
    print(f"{'='*80}\n")

    results = fit_segmentation_benchmark(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        data_config=data_config,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        hidden_dim=HIDDEN_DIM,
        encoder_depth=ENCODER_DEPTH,
        num_heads=NUM_HEADS,
        patience=PATIENCE,
        output_dir=str(output_path),
        **kwargs,
    )

    results_path = output_path / "experiment_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "experiment_name": experiment_name,
            "config": kwargs,
            "best_val": results["best_val"],
            "test": results["test"],
            "best_epoch": results["best_epoch"],
            "dataset_sizes": {
                "train": len(train_records),
                "val": len(val_records),
                "test": len(test_records),
            },
        }, f, indent=2)

    return results


def run_incremental_experiments(
    train_size: int | None = DEFAULT_SUBSAMPLES["train"],
    val_size: int | None = DEFAULT_SUBSAMPLES["val"],
    test_size: int | None = DEFAULT_SUBSAMPLES["test"],
    use_original_splits: bool = False,
) -> dict[str, Any]:
    print("Loading manifest...")
    manifest_path = "data/manifests/phoenix_token_manifest.jsonl"
    all_records = load_manifest(manifest_path)

    print(f"Total records: {len(all_records)}")
    train_all = [r for r in all_records if r.split == "train"]
    val_all = [r for r in all_records if r.split == "val"]
    test_all = [r for r in all_records if r.split == "test"]

    print("\nOriginal PHOENIX-2014T splits:")
    print(f"  Train: {len(train_all)} samples")
    print(f"  Val:   {len(val_all)} samples")
    print(f"  Test:  {len(test_all)} samples")

    print("\nCreating benchmark splits...")
    train_records, val_records, test_records = create_benchmark_splits(
        all_records,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        use_original_splits=use_original_splits,
    )
    print(f"Benchmark: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)}")

    train_manifest, val_manifest, test_manifest = save_benchmark_manifests(
        train_records, val_records, test_records
    )
    print(f"Manifests saved to /tmp/benchmark_manifests/")

    data_config = DataConfig(
        manifest_path=train_manifest,
        root_landmark_index=0,
        scale_pair=(11, 12),
        use_kinematics=True,
        use_advanced_kinematics=False,
        target_fps=25.0,
        num_workers=0,
    )

    results = {}

    experiments = [
        ("00_baseline", {
            "fps_aug_enabled": False,
            "frame_dropout_enabled": False,
            "body_part_dropout_enabled": False,
            "no_face": False,
            "use_attention_mask": True,
        }),
        ("01_fps_aug", {
            "fps_aug_enabled": True,
            "fps_aug_min": 25.0,
            "fps_aug_max": 50.0,
            "frame_dropout_enabled": False,
            "body_part_dropout_enabled": False,
            "no_face": False,
            "use_attention_mask": True,
        }),
        ("02_frame_dropout", {
            "fps_aug_enabled": False,
            "frame_dropout_enabled": True,
            "frame_dropout_prob": 0.15,
            "body_part_dropout_enabled": False,
            "no_face": False,
            "use_attention_mask": True,
        }),
        ("03_body_part_dropout", {
            "fps_aug_enabled": False,
            "frame_dropout_enabled": False,
            "body_part_dropout_enabled": True,
            "body_part_dropout_prob": 0.1,
            "no_face": False,
            "use_attention_mask": True,
        }),
        ("04_no_face", {
            "fps_aug_enabled": False,
            "frame_dropout_enabled": False,
            "body_part_dropout_enabled": False,
            "no_face": True,
            "use_attention_mask": True,
        }),
        ("05_no_attention_mask", {
            "fps_aug_enabled": False,
            "frame_dropout_enabled": False,
            "body_part_dropout_enabled": False,
            "no_face": False,
            "use_attention_mask": False,
        }),
        ("06_fps_aug_frame_dropout", {
            "fps_aug_enabled": True,
            "fps_aug_min": 25.0,
            "fps_aug_max": 50.0,
            "frame_dropout_enabled": True,
            "frame_dropout_prob": 0.15,
            "body_part_dropout_enabled": False,
            "no_face": False,
            "use_attention_mask": True,
        }),
        ("07_fps_aug_frame_body_dropout", {
            "fps_aug_enabled": True,
            "fps_aug_min": 25.0,
            "fps_aug_max": 50.0,
            "frame_dropout_enabled": True,
            "frame_dropout_prob": 0.15,
            "body_part_dropout_enabled": True,
            "body_part_dropout_prob": 0.1,
            "no_face": False,
            "use_attention_mask": True,
        }),
        ("08_all_combined", {
            "fps_aug_enabled": True,
            "fps_aug_min": 25.0,
            "fps_aug_max": 50.0,
            "frame_dropout_enabled": True,
            "frame_dropout_prob": 0.15,
            "body_part_dropout_enabled": True,
            "body_part_dropout_prob": 0.1,
            "no_face": True,
            "use_attention_mask": False,
        }),
    ]

    for exp_name, exp_config in experiments:
        print(f"\n{'='*80}")
        print(f"EXPERIMENT: {exp_name}")
        print(f"Config: {exp_config}")
        print(f"{'='*80}")
        results[exp_name] = run_experiment(
            experiment_name=exp_name,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            data_config=data_config,
            **exp_config,
        )

    summary_path = Path("artifacts/experiments") / "experiment_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment_config": {
            "train_size": len(train_records),
            "val_size": len(val_records),
            "test_size": len(test_records),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "hidden_dim": HIDDEN_DIM,
            "encoder_depth": ENCODER_DEPTH,
            "num_heads": NUM_HEADS,
            "patience": PATIENCE,
            "use_original_splits": use_original_splits,
        },
        "experiments": {},
    }

    for exp_name, exp_results in results.items():
        val_metrics = exp_results.get("best_val", {})
        test_metrics = exp_results.get("test", {})
        summary["experiments"][exp_name] = {
            "config": results[exp_name].get("config", {}),
            "best_val_sign_accuracy": val_metrics.get("sign_accuracy", 0),
            "best_val_sign_dice": val_metrics.get("sign_dice", 0),
            "best_val_sign_iou": val_metrics.get("sign_iou", 0),
            "best_val_sign_f1": val_metrics.get("sign_f1", 0),
            "best_val_sign_precision": val_metrics.get("sign_precision", 0),
            "best_val_sign_recall": val_metrics.get("sign_recall", 0),
            "best_val_sign_auc_roc": val_metrics.get("sign_auc_roc", 0),
            "test_sign_accuracy": test_metrics.get("sign_accuracy", 0),
            "test_sign_dice": test_metrics.get("sign_dice", 0),
            "test_sign_iou": test_metrics.get("sign_iou", 0),
            "test_sign_f1": test_metrics.get("sign_f1", 0),
            "test_sign_precision": test_metrics.get("sign_precision", 0),
            "test_sign_recall": test_metrics.get("sign_recall", 0),
            "test_sign_auc_roc": test_metrics.get("sign_auc_roc", 0),
            "best_epoch": exp_results.get("best_epoch", 0),
        }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    print(f"\nDataset sizes: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)}")
    print(f"\n{'Experiment':<30} {'Val Acc':<10} {'Val Dice':<10} {'Val IoU':<10} {'Test Acc':<10} {'Test Dice':<10} {'Test IoU':<10}")
    print("-" * 90)
    for exp_name in sorted(summary["experiments"].keys()):
        m = summary["experiments"][exp_name]
        print(f"{exp_name:<30} {m['best_val_sign_accuracy']:<10.4f} {m['best_val_sign_dice']:<10.4f} {m['best_val_sign_iou']:<10.4f} {m['test_sign_accuracy']:<10.4f} {m['test_sign_dice']:<10.4f} {m['test_sign_iou']:<10.4f}")

    print(f"\nSummary saved to: {summary_path}")

    baseline = summary["experiments"].get("00_baseline", {})
    if baseline:
        print("\n" + "="*80)
        print("IMPROVEMENT vs BASELINE (Test IoU)")
        print("="*80)
        baseline_iou = baseline.get("test_sign_iou", 0)
        for exp_name in sorted(summary["experiments"].keys()):
            if exp_name == "00_baseline":
                continue
            m = summary["experiments"][exp_name]
            improvement = m["test_sign_iou"] - baseline_iou
            sign = "+" if improvement > 0 else ""
            print(f"{exp_name:<30}: {sign}{improvement:.4f} (baseline={baseline_iou:.4f}, final={m['test_sign_iou']:.4f})")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run incremental segmentation experiments")
    parser.add_argument("--train_size", type=int, default=DEFAULT_SUBSAMPLES["train"], help="Number of training samples")
    parser.add_argument("--val_size", type=int, default=DEFAULT_SUBSAMPLES["val"], help="Number of validation samples")
    parser.add_argument("--test_size", type=int, default=DEFAULT_SUBSAMPLES["test"], help="Number of test samples")
    parser.add_argument("--original_splits", action="store_true", help="Use original PHOENIX-2014T splits (no subsampling)")
    args = parser.parse_args()

    run_incremental_experiments(
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        use_original_splits=args.original_splits,
    )