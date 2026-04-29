from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from salembohm.config import ExperimentConfig
from salembohm.data.dataset import SequenceCollator, build_dataset_bundle
from salembohm.explainability import rgb_saliency, stream_attention_summary, temporal_attention_summary
from salembohm.training import create_model, move_batch_to_device
from salembohm.utils.io import ensure_dir, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate attention and saliency artifacts for a sample.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    bundle = build_dataset_bundle(config.data)
    dataset = {"train": bundle.train, "val": bundle.val, "test": bundle.test}[args.split]
    index = next(idx for idx, record in enumerate(dataset.records) if record.sample_id == args.sample_id)
    batch = SequenceCollator()([dataset[index]])
    record = dataset.records[index]

    model = create_model(config, bundle)
    checkpoint = torch.load(args.checkpoint, map_location=config.train.device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(config.train.device)
    model.to(device)
    model.eval()

    prepared = move_batch_to_device(batch, device)
    with torch.no_grad():
        outputs = model(prepared)
    gloss_prob = F.softmax(outputs["gloss_logits"], dim=-1)[0]
    sense_prob = F.softmax(outputs["sense_logits"], dim=-1)[0]
    gloss_lookup = {idx: label for label, idx in bundle.gloss_to_id.items()}
    sense_lookup = {idx: label for label, idx in bundle.sense_to_id.items()}
    predicted_gloss_id = int(outputs["gloss_logits"].argmax(dim=-1).item())
    predicted_sense_id = int(outputs["sense_logits"].argmax(dim=-1).item())
    true_gloss_id = int(prepared["gloss_id"].item())
    true_sense_id = int(prepared["sense_id"].item())
    attention = temporal_attention_summary(outputs, prepared["valid_mask"])
    stream_attention = stream_attention_summary(outputs, prepared["valid_mask"])
    saliency = rgb_saliency(model, batch, device).numpy()

    output_dir = ensure_dir(args.output_dir)
    np.savez(Path(output_dir) / f"{args.sample_id}_saliency.npz", saliency=saliency)
    write_json(
        {
            "sample_id": args.sample_id,
            "sentence_id": record.sentence_id,
            "translation": record.metadata.get("translation", ""),
            "orth": record.metadata.get("orth", ""),
            "attention": attention,
            "stream_attention": stream_attention,
            "predicted_gloss_id": predicted_gloss_id,
            "predicted_gloss_label": gloss_lookup[predicted_gloss_id],
            "predicted_gloss_confidence": float(gloss_prob[predicted_gloss_id]),
            "predicted_sense_id": predicted_sense_id,
            "predicted_sense_label": sense_lookup[predicted_sense_id],
            "predicted_sense_confidence": float(sense_prob[predicted_sense_id]),
            "true_gloss_id": true_gloss_id,
            "true_gloss_label": gloss_lookup[true_gloss_id],
            "true_sense_id": true_sense_id,
            "true_sense_label": sense_lookup[true_sense_id],
            "target_span": prepared["target_span"].detach().cpu().tolist(),
        },
        Path(output_dir) / f"{args.sample_id}_report.json",
    )
    print(f"Artifacts written to {output_dir}")


if __name__ == "__main__":
    main()
