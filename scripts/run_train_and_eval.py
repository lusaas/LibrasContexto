#!/usr/bin/env python3
"""Train sign segmentation model on PHOENIX2014T (10k train, 1k val) and evaluate on videos_libras."""

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
torch.backends.cudnn.enabled = False

import json
import hashlib
import numpy as np
from pathlib import Path
from tqdm import tqdm

from salembohm.config import DataConfig
from salembohm.data.manifest import load_manifest
from salembohm.data.segmentation_dataset import SignSegmentationDataset, SegmentationCollator
from salembohm.sign_segmentation_model import SignSegmentationModel
from salembohm.segmentation_training import (
    train_segmentation_epoch,
    evaluate_segmentation,
    find_sign_boundaries,
)
from torch.utils.data import DataLoader
from torch.optim import AdamW


def create_videos_libras_test_records():
    """Create test records from videos_libras for evaluation."""
    with open('artifacts/videos_libras_evaluation_with_boundaries.json') as f:
        eval_data = json.load(f)

    videos_dir = Path("data/downloads/alignments/videos_libras")
    test_records = []

    for sample in eval_data['per_sample_results']:
        video_name = sample['video']
        video_hash = hashlib.md5(video_name.encode()).hexdigest()[:12]
        video_stem = Path(video_name).stem
        landmark_path = f"artifacts/videos_libras_landmarks/{video_hash}_{video_stem}.npz"

        gt_segments = sample['gt_segments']
        glosses = [seg.get('gloss', 'UNKNOWN') for seg in gt_segments]

        record = {
            "sample_id": f"videos_libras::{video_name}",
            "sentence_id": video_name,
            "signer_id": None,
            "split": "test",
            "landmarks_path": landmark_path,
            "num_frames": sample['num_frames'],
            "fps": 25.0,
            "start_frame": 0,
            "end_frame": sample['num_frames'],
            "sign_starts": [seg['start'] for seg in gt_segments],
            "sign_ends": [seg['end'] for seg in gt_segments],
            "target_gloss": "|".join(glosses),
            "sense_label": "0",
            "gt_segments": gt_segments,  # Store for later metric computation
        }
        test_records.append(record)

    return test_records


def compute_boundary_metrics(pred_bounds, gt_bounds, num_frames, tolerance=10):
    """Compute boundary detection metrics."""
    if not gt_bounds or not pred_bounds:
        return {"boundary_precision": 0.0, "boundary_recall": 0.0, "boundary_f1": 0.0}

    gt_starts = np.array([b["start"] for b in gt_bounds])
    pred_starts = np.array([b["start"] for b in pred_bounds])
    gt_ends = np.array([b["end"] for b in gt_bounds])
    pred_ends = np.array([b["end"] for b in pred_bounds])

    matched_gt = set()
    matched_pred = set()

    for i, (ps, pe) in enumerate(zip(pred_starts, pred_ends)):
        for j, (gs, ge) in enumerate(zip(gt_starts, gt_ends)):
            if j in matched_gt:
                continue
            if abs(ps - gs) <= tolerance and abs(pe - ge) <= tolerance:
                matched_gt.add(j)
                matched_pred.add(i)
                break

    tp = len(matched_gt)
    fp = len(pred_bounds) - tp
    fn = len(gt_bounds) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
    }


def evaluate_on_videos_libras(model, device, test_records):
    """Evaluate model on videos_libras test set."""
    from salembohm.data.landmarks import load_landmarks

    model.eval()
    results = []

    for record in tqdm(test_records, desc="Evaluating on videos_libras"):
        try:
            pose_data = load_landmarks(
                record['landmarks_path'],
                root_index=0,
                scale_pair=(11, 12),
                add_kinematics=True,
                use_advanced_kinematics=False,
            )

            pose_tensor = torch.tensor(pose_data["pose"], dtype=torch.float32).unsqueeze(0).to(device)
            if pose_data.get("face", np.array([])).size > 0:
                face_tensor = torch.tensor(pose_data["face"], dtype=torch.float32).unsqueeze(0).to(device)
                pose_tensor = torch.cat([pose_tensor, face_tensor], dim=-1)
            if pose_data.get("hands", np.array([])).size > 0:
                hands_tensor = torch.tensor(pose_data["hands"], dtype=torch.float32).unsqueeze(0).to(device)
                pose_tensor = torch.cat([pose_tensor, hands_tensor], dim=-1)

            padding_mask = torch.zeros(1, pose_tensor.shape[1], dtype=torch.bool, device=device)

            with torch.no_grad():
                outputs = model(pose_tensor, padding_mask)

            probs = torch.softmax(outputs["sign_logits"], dim=-1)[0]
            valid_mask = torch.ones_like(probs[:, 0], dtype=torch.bool)
            pred_bounds = find_sign_boundaries(outputs["sign_logits"][0], valid_mask, 0.5)

            output_frames = outputs["sign_logits"].shape[1]
            input_frames = pose_tensor.shape[1]
            downsample_factor = input_frames / output_frames

            upscaled_bounds = []
            for bound in pred_bounds:
                upscaled_bounds.append({
                    "start": int(bound["start"] * downsample_factor),
                    "end": int(bound["end"] * downsample_factor)
                })

            gt_segments = record['gt_segments']
            num_frames = record['num_frames']

            boundary_metrics = compute_boundary_metrics(upscaled_bounds, gt_segments, num_frames)

            result = {
                "video": record['sentence_id'],
                "num_frames": num_frames,
                "num_gt_signs": len(gt_segments),
                "num_pred_signs": len(upscaled_bounds),
                "gt_segments": gt_segments,
                "pred_segments": upscaled_bounds,
                **boundary_metrics,
            }
            results.append(result)

        except Exception as e:
            print(f"Error processing {record['sample_id']}: {e}")
            continue

    return results


def main():
    torch.cuda.empty_cache()

    # Create test records for videos_libras
    print("Creating videos_libras test records...")
    test_records = create_videos_libras_test_records()
    print(f"Test samples: {len(test_records)}")

    # Create manifests
    print("Loading PHOENIX2014T data...")
    train_records = load_manifest('/tmp/train_phoenix_10k.jsonl')
    val_records = load_manifest('/tmp/val_phoenix_1k.jsonl')

    train_config = DataConfig(
        manifest_path='/tmp/train_phoenix_10k.jsonl',
        root_landmark_index=0, scale_pair=(11, 12),
        use_kinematics=True, use_advanced_kinematics=False,
        target_fps=25.0, num_workers=0,
    )
    val_config = DataConfig(
        manifest_path='/tmp/val_phoenix_1k.jsonl',
        root_landmark_index=0, scale_pair=(11, 12),
        use_kinematics=True, use_advanced_kinematics=False,
        target_fps=25.0, num_workers=0,
    )

    train_dataset = SignSegmentationDataset(train_records, train_config, "train")
    val_dataset = SignSegmentationDataset(val_records, val_config, "val")
    collator = SegmentationCollator()
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collator)

    sample = train_dataset[0]
    input_dim = sample["pose"].shape[-1] + sample["face"].shape[-1] + sample["hands"].shape[-1]
    print(f"Input dim: {input_dim}")

    device = torch.device("cuda")
    model = SignSegmentationModel(
        input_dim=input_dim, cnn_hidden_dim=128, d_model=384,
        encoder_depth=4, num_heads=8, num_classes=3,
    )
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=3e-4)

    output_dir = Path("artifacts/segmentation_10k_1k_vl_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.ckpt"

    history = []
    best_score = 0.0
    best_metrics = {}

    print(f"\nTraining: {len(train_dataset)}, Validation: {len(val_dataset)}")

    for epoch in range(1, 26):
        print(f"\n=== Epoch {epoch}/25 ===")
        train_metrics = train_segmentation_epoch(model, train_loader, optimizer, device)
        print(f"Train loss: {train_metrics['loss']:.4f}")

        val_metrics = evaluate_segmentation(model, val_loader, device)
        print(f"Val: acc={val_metrics['sign_accuracy']:.4f}, dice={val_metrics['sign_dice']:.4f}")

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        if val_metrics['sign_accuracy'] > best_score:
            best_score = val_metrics['sign_accuracy']
            best_metrics = val_metrics
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": {"input_dim": input_dim, "hidden_dim": 384, "d_model": 384, "encoder_depth": 4, "num_heads": 8},
            }, best_path)
            print(f"  -> Best model saved (acc={best_score:.4f})")

    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best val accuracy: {best_score:.4f}")
    print("="*60)

    # Save training metrics
    with open(output_dir / "metrics.json", "w") as f:
        json.dump({"history": history, "best_val": best_metrics}, f, indent=2)

    # Evaluate on videos_libras
    print("\n=== Evaluating on videos_libras ===")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    vl_results = evaluate_on_videos_libras(model, device, test_records)

    # Aggregate videos_libras results
    vl_avg = {
        "boundary_precision": np.mean([r["boundary_precision"] for r in vl_results]),
        "boundary_recall": np.mean([r["boundary_recall"] for r in vl_results]),
        "boundary_f1": np.mean([r["boundary_f1"] for r in vl_results]),
        "num_signs_mean": np.mean([r["num_gt_signs"] for r in vl_results]),
        "num_pred_mean": np.mean([r["num_pred_signs"] for r in vl_results]),
    }

    vl_output = {
        "dataset": "videos_libras",
        "total_samples": len(vl_results),
        "average_metrics": vl_avg,
        "per_sample_results": vl_results,
    }

    with open(output_dir / "videos_libras_results.json", "w") as f:
        json.dump(vl_output, f, indent=2)

    print("\n=== videos_libras Results ===")
    print(f"Boundary Precision: {vl_avg['boundary_precision']:.4f}")
    print(f"Boundary Recall: {vl_avg['boundary_recall']:.4f}")
    print(f"Boundary F1: {vl_avg['boundary_f1']:.4f}")
    print(f"Mean GT signs: {vl_avg['num_signs_mean']:.2f}")
    print(f"Mean Pred signs: {vl_avg['num_pred_mean']:.2f}")

    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    main()