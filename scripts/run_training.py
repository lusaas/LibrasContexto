from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
torch.backends.cudnn.enabled = False

from salembohm.config import DataConfig
from salembohm.data.manifest import load_manifest
from salembohm.data.segmentation_dataset import SignSegmentationDataset, SegmentationCollator
from salembohm.sign_segmentation_model import SignSegmentationModel
from salembohm.segmentation_training import train_segmentation_epoch, evaluate_segmentation
from torch.utils.data import DataLoader
from salembohm.utils.seed import seed_everything

def main():
    seed_everything(42)
    output_dir = "artifacts/segmentation_v2"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Loading manifest...", flush=True)
    data_config = DataConfig(
        manifest_path="data/manifests/phoenix_token_manifest.jsonl",
        root_landmark_index=0,
        scale_pair=(11, 12),
        use_kinematics=True,
        use_advanced_kinematics=False,
        target_fps=25.0,
        num_workers=0,
    )

    records = load_manifest(data_config.manifest_path)
    train_records = [r for r in records if r.split == "train"][:5000]
    val_records = [r for r in records if r.split == "val"]
    print(f"Train: {len(train_records)}, Val: {len(val_records)}", flush=True)

    train_dataset = SignSegmentationDataset(train_records, data_config, "train")
    val_dataset = SignSegmentationDataset(val_records, data_config, "val")

    collator = SegmentationCollator()
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collator)
    print(f"Batches per epoch: {len(train_loader)}", flush=True)

    sample = train_dataset[0]
    input_dim = sample["pose"].shape[-1] + sample["face"].shape[-1] + sample["hands"].shape[-1]
    print(f"Input dim: {input_dim}", flush=True)

    model = SignSegmentationModel(input_dim=input_dim, cnn_hidden_dim=128, d_model=384, encoder_depth=4, num_heads=8)
    model = model.cuda()
    print("Model created", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    history = []
    best_score = float("-inf")
    best_metrics = {}
    best_path = Path(output_dir) / "best.ckpt"

    print(f"Starting 25 epochs...", flush=True)
    for epoch in range(1, 26):
        print(f"Epoch {epoch}/25...", flush=True)
        train_metrics = train_segmentation_epoch(model, train_loader, optimizer, torch.device("cuda"), dice_weight=1.5, boundary_weight=3.0, length_weight=0.5)
        val_metrics = evaluate_segmentation(model, val_loader, torch.device("cuda"))

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, val_loss={val_metrics['loss']:.4f}, sign_acc={val_metrics['sign_accuracy']:.4f}", flush=True)

        if val_metrics["sign_accuracy"] > best_score:
            best_score = val_metrics["sign_accuracy"]
            best_metrics = val_metrics
            torch.save({"model_state_dict": model.state_dict()}, best_path)
            print(f"  -> New best!", flush=True)

    print(f"Training complete!", flush=True)
    json.dump({"history": history, "best_val": best_metrics}, open(Path(output_dir) / "metrics.json", "w"), indent=2)

if __name__ == "__main__":
    main()