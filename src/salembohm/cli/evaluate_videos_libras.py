from __future__ import annotations

import hashlib
import json
import multiprocessing
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm


def parse_eaf(eaf_path: str) -> dict[str, Any]:
    """Parse ELAN EAF file to extract sign annotations."""
    tree = ET.parse(eaf_path)
    root = tree.getroot()

    time_slots = {}
    for ts in root.findall(".//TIME_SLOT"):
        ts_id = ts.get("TIME_SLOT_ID")
        time_value = ts.get("TIME_VALUE")
        if ts_id and time_value:
            time_slots[ts_id] = int(time_value)

    sign_segments = []
    for tier in root.findall('.//TIER[@TIER_ID="GLOSA"]'):
        for annotation in tier.findall(".//ANNOTATION"):
            alignable = annotation.find("ALIGNABLE_ANNOTATION")
            if alignable is not None:
                annot_id = alignable.get("ANNOTATION_ID")
                ts1_ref = alignable.get("TIME_SLOT_REF1")
                ts2_ref = alignable.get("TIME_SLOT_REF2")
                value_elem = alignable.find("ANNOTATION_VALUE")
                gloss = value_elem.text if value_elem is not None else ""

                if ts1_ref in time_slots and ts2_ref in time_slots:
                    start_ms = time_slots[ts1_ref]
                    end_ms = time_slots[ts2_ref]
                    sign_segments.append({
                        "id": annot_id,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "gloss": gloss
                    })

    sign_segments.sort(key=lambda x: x["start_ms"])
    return {"segments": sign_segments, "time_slots": time_slots}


def ms_to_frames(ms: int, fps: float = 25.0) -> int:
    """Convert milliseconds to frame number."""
    return int(round(ms * fps / 1000))


def extract_boundaries_from_eaf(eaf_data: dict[str, Any], fps: float = 25.0) -> dict[str, Any]:
    """Extract sign boundaries from parsed EAF data."""
    segments = eaf_data["segments"]
    if not segments:
        return {"starts": [], "ends": [], "segments": []}

    starts = [ms_to_frames(seg["start_ms"], fps) for seg in segments]
    ends = [ms_to_frames(seg["end_ms"], fps) for seg in segments]

    return {
        "starts": starts,
        "ends": ends,
        "segments": [{"start": s, "end": e, "gloss": seg["gloss"]}
                     for s, e, seg in zip(starts, ends, segments)]
    }


def create_frame_labels_from_bounds(
    bounds: list[dict[str, int]],
    num_frames: int,
    num_classes: int = 3
) -> np.ndarray:
    """Convert boundaries to frame-level labels using BIO tagging."""
    labels = np.zeros(num_frames, dtype=np.int64)

    for bound in bounds:
        start = max(0, bound["start"])
        end = min(num_frames - 1, bound["end"])

        if start < len(labels) and end < len(labels) and start <= end:
            if start == end:
                labels[start] = 1
            else:
                labels[start] = 1
                labels[start + 1:end + 1] = 2

    return labels


def find_sign_boundaries(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    threshold: float = 0.5,
) -> list[dict[str, int]]:
    """Extract sign boundaries from model logits."""
    probs = torch.softmax(logits, dim=-1)
    starts = []
    ends = []
    current_start = None

    for i in range(probs.shape[0]):
        if not valid_mask[i]:
            continue
        if probs[i, 1] > threshold:
            if current_start is None:
                current_start = i
        elif current_start is not None:
            ends.append(i - 1)
            starts.append(current_start)
            current_start = None

    if current_start is not None:
        ends.append(probs.shape[0] - 1)
        starts.append(current_start)

    return [{"start": s, "end": e} for s, e in zip(starts, ends)]


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load the sign segmentation model from checkpoint."""
    from salembohm.sign_segmentation_model import SignSegmentationModel

    device_obj = torch.device(device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    config = checkpoint.get("config", {
        "input_dim": 6768,
        "d_model": 384,
        "encoder_depth": 4,
        "num_heads": 8,
    })

    model = SignSegmentationModel(
        input_dim=config.get("input_dim", 6768),
        cnn_hidden_dim=128,
        d_model=config.get("d_model", 384),
        encoder_depth=config.get("encoder_depth", 4),
        num_heads=config.get("num_heads", 8),
        num_classes=3,
    )

    model.load_state_dict(state_dict)
    model.to(device_obj)
    model.eval()

    return model, device_obj


def extract_landmarks_from_video(
    video_path: str,
    output_path: str,
    model_path: str | None = None,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> dict[str, Any]:
    """Extract landmarks from a video using MediaPipe Holistic."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if model_path is None:
        model_path = ".cache/salembohm/models/holistic_landmarker.task"
        if not Path(model_path).exists():
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
                model_path
            )

    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=min_detection_confidence,
        min_face_landmarks_confidence=min_tracking_confidence,
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_landmarks_confidence=min_tracking_confidence,
        min_hand_landmarks_confidence=min_tracking_confidence,
    )

    from salembohm.data.video import decode_video_to_numpy

    frames = decode_video_to_numpy(video_path)
    num_frames = frames.shape[0]

    fps = 25.0
    timestamp_step_ms = max(1, int(round(1000.0 / fps)))

    pose = np.full((num_frames, 33, 4), np.nan, dtype=np.float32)
    face = np.full((num_frames, 478, 3), np.nan, dtype=np.float32)
    hands = np.full((num_frames, 42, 3), np.nan, dtype=np.float32)

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        for frame_idx in range(num_frames):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames[frame_idx])
            result = landmarker.detect_for_video(mp_image, frame_idx * timestamp_step_ms)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks
                for i, lm in enumerate(landmarks[:33]):
                    pose[frame_idx, i, 0] = lm.x
                    pose[frame_idx, i, 1] = lm.y
                    pose[frame_idx, i, 2] = lm.z
                    pose[frame_idx, i, 3] = getattr(lm, "visibility", 1.0)

            if result.face_landmarks:
                landmarks = result.face_landmarks
                for i, lm in enumerate(landmarks[:478]):
                    face[frame_idx, i, 0] = lm.x
                    face[frame_idx, i, 1] = lm.y
                    face[frame_idx, i, 2] = lm.z

            if result.left_hand_landmarks:
                landmarks = result.left_hand_landmarks
                for i, lm in enumerate(landmarks[:21]):
                    hands[frame_idx, i, 0] = lm.x
                    hands[frame_idx, i, 1] = lm.y
                    hands[frame_idx, i, 2] = lm.z

            if result.right_hand_landmarks:
                landmarks = result.right_hand_landmarks
                for i, lm in enumerate(landmarks[:21]):
                    hands[frame_idx, 21 + i, 0] = lm.x
                    hands[frame_idx, 21 + i, 1] = lm.y
                    hands[frame_idx, 21 + i, 2] = lm.z

    np.savez_compressed(output_path, pose=pose, face=face, hands=hands)

    def count_valid(arr):
        return int(np.any(~np.isnan(arr[..., 0]), axis=1).sum())

    return {
        "num_frames": num_frames,
        "pose_coverage": count_valid(pose) / max(num_frames, 1),
        "face_coverage": count_valid(face) / max(num_frames, 1),
        "lh_coverage": count_valid(hands[:, :21]) / max(num_frames, 1),
        "rh_coverage": count_valid(hands[:, 21:]) / max(num_frames, 1),
    }


def run_inference_on_landmarks(
    landmark_path: str,
    model,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[list[dict[str, int]], int]:
    """Run inference on extracted landmarks.

    Returns:
        Tuple of (sign boundaries in original frame coordinates, downsampling factor)
    """
    from salembohm.data.landmarks import load_landmarks

    pose_data = load_landmarks(
        landmark_path,
        root_index=0,
        scale_pair=(11, 12),
        add_kinematics=True,
        use_advanced_kinematics=False,
    )

    pose_tensor = torch.tensor(pose_data["pose"], dtype=torch.float32).unsqueeze(0).to(device)
    original_frames = pose_tensor.shape[1]

    if "face" in pose_data:
        face_tensor = torch.tensor(pose_data["face"], dtype=torch.float32).unsqueeze(0).to(device)
        pose_tensor = torch.cat([pose_tensor, face_tensor], dim=-1)

    if "hands" in pose_data:
        hands_tensor = torch.tensor(pose_data["hands"], dtype=torch.float32).unsqueeze(0).to(device)
        pose_tensor = torch.cat([pose_tensor, hands_tensor], dim=-1)

    padding_mask = torch.zeros(1, pose_tensor.shape[1], dtype=torch.bool, device=device)

    with torch.no_grad():
        outputs = model(pose_tensor, padding_mask)

    valid_mask = torch.ones_like(outputs["sign_logits"][0, :, 0], dtype=torch.bool)
    sign_bounds = find_sign_boundaries(outputs["sign_logits"][0], valid_mask, threshold)

    output_frames = outputs["sign_logits"].shape[1]
    downsample_factor = original_frames / output_frames

    upscaled_bounds = []
    for bound in sign_bounds:
        upscaled_bounds.append({
            "start": int(bound["start"] * downsample_factor),
            "end": int(bound["end"] * downsample_factor)
        })

    return upscaled_bounds, int(downsample_factor)


def compute_metrics(
    pred_bounds: list[dict[str, int]],
    gt_bounds: list[dict[str, int]],
    num_frames: int,
) -> dict[str, float]:
    """Compute all requested metrics."""
    pred_labels = create_frame_labels_from_bounds(pred_bounds, num_frames)
    gt_labels = create_frame_labels_from_bounds(gt_bounds, num_frames)

    num_classes = 3
    metrics = {}

    for c in range(num_classes):
        pred_c = (pred_labels == c)
        gt_c = (gt_labels == c)
        intersection = (pred_c & gt_c).sum()
        union = (pred_c | gt_c).sum()

        dice = (2 * intersection + 1e-7) / (pred_c.sum() + gt_c.sum() + 1e-7)
        iou = (intersection + 1e-7) / (union + 1e-7) if union > 0 else 0.0

        tp = intersection
        fp = pred_c.sum() - intersection
        fn = gt_c.sum() - intersection

        precision_c = (tp + 1e-7) / (tp + fp + 1e-7) if (tp + fp) > 0 else 0.0
        recall_c = (tp + 1e-7) / (tp + fn + 1e-7) if (tp + fn) > 0 else 0.0
        f1_c = 2 * precision_c * recall_c / (precision_c + recall_c + 1e-7)

        metrics[f"dice_class_{c}"] = float(dice)
        metrics[f"iou_class_{c}"] = float(iou)
        metrics[f"precision_class_{c}"] = float(precision_c)
        metrics[f"recall_class_{c}"] = float(recall_c)
        metrics[f"f1_class_{c}"] = float(f1_c)

    mask = np.ones_like(pred_labels, dtype=bool)
    pred_flat = pred_labels[mask]
    gt_flat = gt_labels[mask]

    metrics["accuracy"] = float((pred_flat == gt_flat).mean())
    metrics["dice_macro"] = float(np.mean([metrics[f"dice_class_{c}"] for c in range(num_classes)]))
    metrics["iou_macro"] = float(np.mean([metrics[f"iou_class_{c}"] for c in range(num_classes)]))
    metrics["precision_macro"] = float(np.mean([metrics[f"precision_class_{c}"] for c in range(num_classes)]))
    metrics["recall_macro"] = float(np.mean([metrics[f"recall_class_{c}"] for c in range(num_classes)]))
    metrics["f1_macro"] = float(np.mean([metrics[f"f1_class_{c}"] for c in range(num_classes)]))
    metrics["frame_iou"] = metrics["iou_macro"]

    gt_starts = np.array([b["start"] for b in gt_bounds]) if gt_bounds else np.array([])
    pred_starts = np.array([b["start"] for b in pred_bounds]) if pred_bounds else np.array([])
    gt_ends = np.array([b["end"] for b in gt_bounds]) if gt_bounds else np.array([])
    pred_ends = np.array([b["end"] for b in pred_bounds]) if pred_bounds else np.array([])

    if len(gt_bounds) > 0 and len(pred_bounds) > 0:
        onset_errors = []
        for i in range(min(len(gt_starts), len(pred_starts))):
            onset_errors.append(abs(pred_starts[i] - gt_starts[i]))
        metrics["onset_mae"] = float(np.mean(onset_errors)) if onset_errors else 0.0
    else:
        metrics["onset_mae"] = 0.0

    matched_gt = set()
    matched_pred = set()
    tolerance = 10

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

    boundary_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    boundary_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    boundary_f1 = 2 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall) if (boundary_precision + boundary_recall) > 0 else 0.0

    metrics["boundary_precision"] = float(boundary_precision)
    metrics["boundary_recall"] = float(boundary_recall)
    metrics["boundary_f1"] = float(boundary_f1)

    ious = []
    for i, (ps, pe) in enumerate(zip(pred_starts, pred_ends)):
        if i in matched_pred:
            for j, (gs, ge) in enumerate(zip(gt_starts, gt_ends)):
                if j in matched_gt:
                    overlap = min(pe, ge) - max(ps, gs) + 1
                    if overlap > 0:
                        union = max(pe, ge) - min(ps, gs) + 1
                        ious.append(overlap / union)
                    break

    metrics["boundary_iou"] = float(np.mean(ious)) if ious else 0.0

    segment_ious = []
    if len(gt_bounds) > 0:
        for ps, pe in zip(pred_starts, pred_ends):
            max_iou = 0.0
            for gs, ge in zip(gt_starts, gt_ends):
                overlap = min(pe, ge) - max(ps, gs) + 1
                if overlap <= 0:
                    continue
                union = max(pe, ge) - min(ps, gs) + 1
                iou = overlap / union if union > 0 else 0.0
                max_iou = max(max_iou, iou)
            segment_ious.append(max_iou)

    metrics["segment_iou"] = float(np.mean(segment_ious)) if segment_ious else 0.0

    return metrics


def process_video(
    video_path: str,
    eaf_path: str,
    landmark_path: str | None,
    model,
    device: torch.device,
    fps: float = 25.0,
    threshold: float = 0.5,
    extract_landmarks: bool = False,
    landmark_model_path: str | None = None,
) -> dict[str, Any]:
    """Process a single video: extract landmarks, run inference, compute metrics."""

    if extract_landmarks and landmark_path:
        try:
            landmark_result = extract_landmarks_from_video(
                video_path, landmark_path, landmark_model_path
            )
        except Exception as e:
            print(f"Error extracting landmarks from {video_path}: {e}")
            landmark_result = {"num_frames": 0, "pose_coverage": 0, "face_coverage": 0, "lh_coverage": 0, "rh_coverage": 0}
    else:
        landmark_result = {"num_frames": 0, "pose_coverage": 0, "face_coverage": 0, "lh_coverage": 0, "rh_coverage": 0}

    if landmark_path and Path(landmark_path).exists():
        try:
            pred_bounds, downsample_factor = run_inference_on_landmarks(landmark_path, model, device, threshold)
        except Exception as e:
            print(f"Error running inference on {landmark_path}: {e}")
            pred_bounds = []
            downsample_factor = 8
    else:
        pred_bounds = []
        downsample_factor = 8

    eaf_data = parse_eaf(eaf_path)
    gt_data = extract_boundaries_from_eaf(eaf_data, fps)

    if landmark_result.get("num_frames", 0) > 0:
        num_frames = landmark_result["num_frames"]
    elif eaf_data["time_slots"]:
        last_ts = max(int(ts) for ts in eaf_data["time_slots"].values())
        num_frames = ms_to_frames(last_ts, fps)
    else:
        num_frames = 0

    metrics = compute_metrics(pred_bounds, gt_data["segments"], num_frames)

    result = {
        "video": Path(video_path).name,
        "eaf": Path(eaf_path).name,
        "num_frames": num_frames,
        "num_gt_signs": len(gt_data["segments"]),
        "num_pred_signs": len(pred_bounds),
        "gt_segments": gt_data["segments"],
        "pred_segments": pred_bounds,
        **metrics,
        "landmark_coverage": {
            "pose": landmark_result.get("pose_coverage", 0),
            "face": landmark_result.get("face_coverage", 0),
            "lh": landmark_result.get("lh_coverage", 0),
            "rh": landmark_result.get("rh_coverage", 0),
        }
    }

    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate sign segmentation on videos_libras dataset")
    parser.add_argument("--videos-dir", type=str,
                        default="data/downloads/alignments/videos_libras",
                        help="Directory containing videos and EAF files")
    parser.add_argument("--landmark-dir", type=str,
                        default="artifacts/videos_libras_landmarks",
                        help="Directory to store extracted landmarks")
    parser.add_argument("--checkpoint", type=str,
                        default="artifacts/experiments/00_baseline/best.ckpt",
                        help="Path to model checkpoint")
    parser.add_argument("--output", type=str,
                        default="artifacts/videos_libras_evaluation_baseline.json",
                        help="Output JSON file for results")
    parser.add_argument("--fps", type=float, default=25.0,
                        help="Video FPS (default: 25)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Detection threshold (default: 0.5)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda or cpu)")
    parser.add_argument("--skip-landmark-extraction", action="store_true",
                        help="Skip landmark extraction if already done")
    args = parser.parse_args()

    videos_dir = Path(args.videos_dir)
    landmark_dir = Path(args.landmark_dir)
    landmark_dir.mkdir(parents=True, exist_ok=True)

    eaf_files = sorted(videos_dir.glob("*.eaf"))
    print(f"Found {len(eaf_files)} EAF files")

    print("Loading model...")
    model, device = load_model(args.checkpoint, args.device)

    all_results = []
    video_count = 0
    error_count = 0

    for eaf_path in tqdm(eaf_files, desc="Processing videos"):
        video_extensions = [".mp4", ".MP4", ".Exemplo.mp4", ".exemplo.mp4", ".exemplo_.mp4"]
        video_path = None

        for ext in video_extensions:
            potential_path = eaf_path.with_suffix(ext)
            if potential_path.exists():
                video_path = potential_path
                break

        if video_path is None:
            print(f"Warning: No video found for {eaf_path.name}")
            error_count += 1
            continue

        video_hash = hashlib.md5(video_path.name.encode()).hexdigest()[:12]
        landmark_path = landmark_dir / f"{video_hash}_{video_path.stem}.npz"

        should_extract = not args.skip_landmark_extraction and not landmark_path.exists()

        try:
            result = process_video(
                str(video_path),
                str(eaf_path),
                str(landmark_path),
                model,
                device,
                fps=args.fps,
                threshold=args.threshold,
                extract_landmarks=should_extract,
            )
            all_results.append(result)
            video_count += 1
        except Exception as e:
            print(f"Error processing {video_path.name}: {e}")
            import traceback
            traceback.print_exc()
            error_count += 1
            continue

    print(f"\nProcessed {video_count} videos with {error_count} errors")

    keys_to_aggregate = [
        "accuracy", "dice_macro", "iou_macro", "precision_macro", "recall_macro", "f1_macro",
        "frame_iou", "boundary_precision", "boundary_recall", "boundary_f1", "boundary_iou",
        "onset_mae", "segment_iou"
    ]

    aggregated = {}
    for key in keys_to_aggregate:
        values = [r[key] for r in all_results if key in r and not np.isnan(r[key])]
        if values:
            aggregated[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }

    output_data = {
        "total_samples": len(all_results),
        "errors": error_count,
        "average_metrics": aggregated,
        "per_sample_results": all_results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"Results saved to {output_path}")
    print("\n" + "="*60)
    print("EVALUATION RESULTS - BASELINE00")
    print("="*60)
    print(f"\nTotal samples: {len(all_results)}")
    print("\n--- Frame-Level Metrics ---")
    print(f"Accuracy:      {aggregated.get('accuracy', {}).get('mean', 0):.4f} (+/- {aggregated.get('accuracy', {}).get('std', 0):.4f})")
    print(f"Precision:     {aggregated.get('precision_macro', {}).get('mean', 0):.4f} (+/- {aggregated.get('precision_macro', {}).get('std', 0):.4f})")
    print(f"Recall:       {aggregated.get('recall_macro', {}).get('mean', 0):.4f} (+/- {aggregated.get('recall_macro', {}).get('std', 0):.4f})")
    print(f"Dice:         {aggregated.get('dice_macro', {}).get('mean', 0):.4f} (+/- {aggregated.get('dice_macro', {}).get('std', 0):.4f})")
    print(f"F1 (macro):   {aggregated.get('f1_macro', {}).get('mean', 0):.4f} (+/- {aggregated.get('f1_macro', {}).get('std', 0):.4f})")
    print(f"IoU:          {aggregated.get('iou_macro', {}).get('mean', 0):.4f} (+/- {aggregated.get('iou_macro', {}).get('std', 0):.4f})")
    print(f"Frame-IoU:    {aggregated.get('frame_iou', {}).get('mean', 0):.4f} (+/- {aggregated.get('frame_iou', {}).get('std', 0):.4f})")
    print("\n--- Boundary Metrics (tolerance=10 frames) ---")
    print(f"Boundary-Precision: {aggregated.get('boundary_precision', {}).get('mean', 0):.4f} (+/- {aggregated.get('boundary_precision', {}).get('std', 0):.4f})")
    print(f"Boundary-Recall:    {aggregated.get('boundary_recall', {}).get('mean', 0):.4f} (+/- {aggregated.get('boundary_recall', {}).get('std', 0):.4f})")
    print(f"Boundary-F1:       {aggregated.get('boundary_f1', {}).get('mean', 0):.4f} (+/- {aggregated.get('boundary_f1', {}).get('std', 0):.4f})")
    print(f"Boundary-IoU:      {aggregated.get('boundary_iou', {}).get('mean', 0):.4f} (+/- {aggregated.get('boundary_iou', {}).get('std', 0):.4f})")
    print(f"Onset MAE:         {aggregated.get('onset_mae', {}).get('mean', 0):.4f} (+/- {aggregated.get('onset_mae', {}).get('std', 0):.4f})")
    print(f"Segment-IoU:       {aggregated.get('segment_iou', {}).get('mean', 0):.4f} (+/- {aggregated.get('segment_iou', {}).get('std', 0):.4f})")

    return output_data


if __name__ == "__main__":
    main()