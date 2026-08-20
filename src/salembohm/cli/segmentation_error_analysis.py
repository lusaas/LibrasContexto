from __future__ import annotations

import torch
import numpy as np
from pathlib import Path
from typing import Any
from collections import defaultdict

from salembohm.config import DataConfig
from salembohm.data.manifest import load_manifest
from salembohm.data.segmentation_dataset import SignSegmentationDataset, SegmentationCollator
from salembohm.sign_segmentation_model import SignSegmentationModel
from salembohm.segmentation_training import find_sign_boundaries
from torch.utils.data import DataLoader


class SegmentationErrorAnalyzer:
    def __init__(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        max_samples: int = 500,
    ) -> None:
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.max_samples = max_samples
        self.errors: list[dict[str, Any]] = []
        self.predictions: list[dict[str, Any]] = []

    def run_analysis(self) -> dict[str, Any]:
        self.model.eval()
        sample_idx = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.dataloader):
                if sample_idx >= self.max_samples:
                    break

                pose = batch["pose"].to(self.device)
                padding_mask = ~batch["valid_mask"].to(self.device)

                if "face" in batch and batch["face"].shape[-1] > 0:
                    face = batch["face"].to(self.device)
                    pose = torch.cat([pose, face], dim=-1)
                if "hands" in batch and batch["hands"].shape[-1] > 0:
                    hands = batch["hands"].to(self.device)
                    pose = torch.cat([pose, hands], dim=-1)

                outputs = self.model(pose, padding_mask)
                sign_preds = outputs["sign_logits"].argmax(dim=-1)

                for i in range(sign_preds.shape[0]):
                    if sample_idx >= self.max_samples:
                        break

                    pred_seq = sign_preds[i].cpu().numpy()
                    mask = batch["valid_mask"][i].numpy()
                    gt_bounds = batch["ground_truth_bounds"][i]

                    pred_bounds = self._extract_pred_bounds(pred_seq, mask)

                    if gt_bounds:
                        analysis = self._analyze_sample(
                            sample_idx,
                            pred_bounds,
                            gt_bounds,
                            pred_seq,
                            mask,
                        )
                        self.errors.append(analysis)
                        self.predictions.append({
                            "sample_idx": sample_idx,
                            "gt_bounds": gt_bounds,
                            "pred_bounds": pred_bounds,
                            "pred_seq": pred_seq,
                            "mask": mask,
                        })

                    sample_idx += 1

        return self._compute_statistics()

    def _extract_pred_bounds(
        self,
        pred_seq: np.ndarray,
        mask: np.ndarray,
    ) -> list[dict[str, int]]:
        bounds = []
        in_sign = False
        current_start = None

        for i in range(len(pred_seq)):
            if not mask[i]:
                continue

            if pred_seq[i] == 1:
                if not in_sign:
                    current_start = i
                    in_sign = True
            elif pred_seq[i] == 2:
                if not in_sign and i > 0 and mask[i-1]:
                    current_start = i
                    in_sign = True
            elif pred_seq[i] == 0:
                if in_sign and current_start is not None:
                    bounds.append({"start": current_start, "end": i - 1})
                    in_sign = False
                    current_start = None

        if in_sign and current_start is not None:
            bounds.append({"start": current_start, "end": len(pred_seq) - 1})

        return bounds

    def _analyze_sample(
        self,
        sample_idx: int,
        pred_bounds: list[dict[str, int]],
        gt_bounds: list[dict[str, int]],
        pred_seq: np.ndarray,
        mask: np.ndarray,
    ) -> dict[str, Any]:
        analysis = {
            "sample_idx": sample_idx,
            "num_gt_signs": len(gt_bounds),
            "num_pred_signs": len(pred_bounds),
            "onset_errors": [],
            "offset_errors": [],
            "sign_length_errors": [],
            "error_type": "none",
        }

        gt_onsets = [b["start"] for b in gt_bounds]
        pred_onsets = [b["start"] for b in pred_bounds]

        if len(gt_onsets) > 0 and len(pred_onsets) > 0:
            min_len = min(len(gt_onsets), len(pred_onsets))
            for i in range(min_len):
                onset_err = abs(pred_onsets[i] - gt_onsets[i])
                analysis["onset_errors"].append(onset_err)
                offset_err = abs(pred_bounds[i]["end"] - gt_bounds[i]["end"])
                analysis["offset_errors"].append(offset_err)
                length_err = (pred_bounds[i]["end"] - pred_bounds[i]["start"]) - (gt_bounds[i]["end"] - gt_bounds[i]["start"])
                analysis["sign_length_errors"].append(length_err)

        if len(pred_bounds) < len(gt_bounds):
            analysis["error_type"] = "missing_signs"
            analysis["missing_count"] = len(gt_bounds) - len(pred_bounds)
        elif len(pred_bounds) > len(gt_bounds):
            analysis["error_type"] = "extra_signs"
            analysis["extra_count"] = len(pred_bounds) - len(gt_bounds)
        elif abs(len(pred_bounds) - len(gt_bounds)) > 2:
            analysis["error_type"] = "count_mismatch"
        else:
            mean_onset_err = np.mean(analysis["onset_errors"]) if analysis["onset_errors"] else 0
            if mean_onset_err > 5:
                analysis["error_type"] = "boundary_drift"
            else:
                analysis["error_type"] = "ok"

        return analysis

    def _compute_statistics(self) -> dict[str, Any]:
        if not self.errors:
            return {}

        total_samples = len(self.errors)
        error_types = defaultdict(int)
        all_onset_errors = []
        all_offset_errors = []
        all_length_errors = []

        for err in self.errors:
            error_types[err["error_type"]] += 1
            all_onset_errors.extend(err["onset_errors"])
            all_offset_errors.extend(err["offset_errors"])
            all_length_errors.extend(err["sign_length_errors"])

        onset_errors = np.array(all_onset_errors) if all_onset_errors else np.array([0])
        offset_errors = np.array(all_offset_errors) if all_offset_errors else np.array([0])
        length_errors = np.array(all_length_errors) if all_length_errors else np.array([0])

        stats = {
            "total_samples": total_samples,
            "error_types": dict(error_types),
            "onset_error": {
                "mean": float(np.mean(onset_errors)),
                "std": float(np.std(onset_errors)),
                "median": float(np.median(onset_errors)),
                "p90": float(np.percentile(onset_errors, 90)),
                "p95": float(np.percentile(onset_errors, 95)),
                "max": float(np.max(onset_errors)) if len(onset_errors) > 0 else 0,
            },
            "offset_error": {
                "mean": float(np.mean(offset_errors)),
                "std": float(np.std(offset_errors)),
                "median": float(np.median(offset_errors)),
            },
            "sign_length_error": {
                "mean": float(np.mean(length_errors)),
                "positive_ratio": float(np.sum(length_errors > 0) / max(len(length_errors), 1)),
                "negative_ratio": float(np.sum(length_errors < 0) / max(len(length_errors), 1)),
            },
        }

        return stats


def run_error_analysis(
    manifest_path: str = "data/manifests/phoenix_token_manifest.jsonl",
    checkpoint_path: str = "artifacts/segmentation/best.ckpt",
    max_samples: int = 500,
    device: str = "cpu",
) -> dict[str, Any]:
    device_obj = torch.device(device)
    torch.backends.cudnn.enabled = False

    print("Loading manifest...")
    records = load_manifest(manifest_path)
    val_records = [r for r in records if r.split == "val"][:max_samples]
    print(f"Loaded {len(val_records)} validation records")

    config = DataConfig(
        manifest_path=manifest_path,
        output_dir="artifacts/segmentation",
        num_workers=0,
        target_fps=25.0,
        max_frames=512,
    )

    print("Creating dataset...")
    val_dataset = SignSegmentationDataset(val_records, config, "val", max_len=512)
    collator = SegmentationCollator()
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=collator)

    sample = val_dataset[0]
    input_dim = sample["pose"].shape[-1]
    if sample["face"].shape[-1] > 0:
        input_dim += sample["face"].shape[-1]
    if sample["hands"].shape[-1] > 0:
        input_dim += sample["hands"].shape[-1]

    print("Creating model...")
    model = SignSegmentationModel(
        input_dim=input_dim,
        cnn_hidden_dim=128,
        d_model=256,
        encoder_depth=3,
        num_heads=8,
        num_classes=3,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from {checkpoint_path}")

    model.to(device_obj)

    print("Running error analysis...")
    analyzer = SegmentationErrorAnalyzer(model, val_loader, device_obj, max_samples=max_samples)
    stats = analyzer.run_analysis()

    return stats


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Segmentation Error Analysis")
    parser.add_argument("--manifest", default="data/manifests/phoenix_token_manifest.jsonl")
    parser.add_argument("--checkpoint", default="artifacts/segmentation/best.ckpt")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print("=" * 60)
    print("SEGMENTATION ERROR ANALYSIS")
    print("=" * 60)

    stats = run_error_analysis(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        max_samples=args.max_samples,
        device=args.device,
    )

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS RESULTS")
    print("=" * 60)

    print(f"\nTotal samples analyzed: {stats.get('total_samples', 0)}")

    print("\n--- Error Type Distribution ---")
    error_types = stats.get('error_types', {})
    for error_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
        pct = count / stats["total_samples"] * 100
        print(f"  {error_type}: {count} ({pct:.1f}%)")

    print("\n--- Onset Error Statistics (frames) ---")
    onset = stats.get("onset_error", {})
    print(f"  Mean: {onset.get('mean', 0):.2f} frames")
    print(f"  Std: {onset.get('std', 0):.2f}")
    print(f"  Median: {onset.get('median', 0):.2f}")
    print(f"  90th percentile: {onset.get('p90', 0):.2f}")
    print(f"  95th percentile: {onset.get('p95', 0):.2f}")
    print(f"  Max: {onset.get('max', 0):.2f}")

    print("\n--- Offset Error Statistics (frames) ---")
    offset = stats.get("offset_error", {})
    print(f"  Mean: {offset.get('mean', 0):.2f} frames")
    print(f"  Std: {offset.get('std', 0):.2f}")
    print(f"  Median: {offset.get('median', 0):.2f}")

    print("\n--- Sign Length Error Analysis ---")
    length = stats.get("sign_length_error", {})
    print(f"  Mean error: {length.get('mean', 0):.2f} frames")
    print(f"  Predictions too long: {length.get('positive_ratio', 0)*100:.1f}%")
    print(f"  Predictions too short: {length.get('negative_ratio', 0)*100:.1f}%")

    output_path = Path("artifacts/segmentation/error_analysis.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nDetailed results saved to {output_path}")