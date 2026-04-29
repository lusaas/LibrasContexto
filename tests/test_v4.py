from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from salembohm.data.manifest import load_manifest
from salembohm.v4 import (
    apply_overrides,
    build_train_fraction_manifest,
    compare_variants_to_baseline,
    gold_conditioning_gap_report,
    make_context_transform,
    make_target_mask_transform,
)


def test_apply_overrides_updates_nested_config(synthetic_experiment) -> None:
    updated = apply_overrides(
        synthetic_experiment,
        {
            "data.frame_size": 24,
            "model.baseline_mode": "local_only",
            "train.seed": 31,
        },
    )
    assert updated.data.frame_size == 24
    assert updated.model.baseline_mode == "local_only"
    assert updated.train.seed == 31
    assert synthetic_experiment.data.frame_size == 16


def test_build_train_fraction_manifest_keeps_eval_splits(synthetic_experiment, tmp_path: Path) -> None:
    source = synthetic_experiment.data.manifest_path
    output = tmp_path / "train_fraction_50.jsonl"
    build_train_fraction_manifest(source, output, fraction=0.5, seed=13)
    records = load_manifest(output)
    train = [record for record in records if record.split == "train"]
    val = [record for record in records if record.split == "val"]
    test = [record for record in records if record.split == "test"]
    assert 8 <= len(train) <= 16
    assert len(val) == 8
    assert len(test) == 8


def test_target_mask_and_context_transforms() -> None:
    rgb = torch.ones(2, 6, 3, 4, 4)
    pose = torch.ones(2, 6, 2)
    face = torch.ones(2, 6, 2)
    hands = torch.ones(2, 6, 2)
    target_mask = torch.tensor(
        [
            [False, False, True, True, False, False],
            [False, True, True, False, False, False],
        ]
    )
    valid_mask = torch.ones_like(target_mask)
    batch = {
        "rgb": rgb,
        "pose": pose,
        "face": face,
        "hands": hands,
        "target_mask": target_mask,
        "valid_mask": valid_mask,
        "target_span": torch.tensor([[2, 3], [1, 2]], dtype=torch.long),
        "target_gloss": ["G1", "G1"],
        "sense_label": ["G1_a", "G1_b"],
    }

    zero_mask_batch = make_target_mask_transform("zero")(batch)
    assert not zero_mask_batch["target_mask"].any()
    assert torch.equal(zero_mask_batch["target_span"], torch.zeros(2, 2, dtype=torch.long))

    center_mask_batch = make_target_mask_transform("center_only")(batch)
    assert center_mask_batch["target_mask"][0].sum().item() == 1
    assert center_mask_batch["target_span"][0].tolist() == [2, 2]

    zero_context_batch = make_context_transform("zero")(batch)
    assert zero_context_batch["rgb"][0, 0].sum().item() == 0.0
    assert zero_context_batch["rgb"][0, 2].sum().item() > 0.0


def test_compare_variants_and_gold_gap(tmp_path: Path) -> None:
    summary = {
        "variants": [
            {
                "name": "baseline",
                "notes": None,
                "predicted_test": {"sense_macro_f1": 0.3, "sense_accuracy": 0.4, "gloss_accuracy": 0.5, "sense_ece": 0.2},
                "gold_test": {"sense_macro_f1": 0.7, "sense_accuracy": 0.8, "gloss_accuracy": 0.5, "sense_ece": 0.1},
            },
            {
                "name": "improved",
                "notes": None,
                "predicted_test": {"sense_macro_f1": 0.45, "sense_accuracy": 0.55, "gloss_accuracy": 0.6, "sense_ece": 0.15},
                "gold_test": {"sense_macro_f1": 0.75, "sense_accuracy": 0.85, "gloss_accuracy": 0.6, "sense_ece": 0.08},
            },
        ]
    }
    report = compare_variants_to_baseline(summary, "baseline")
    improved = next(row for row in report["comparisons"] if row["name"] == "improved")
    assert improved["predicted_test.sense_macro_f1.delta"] == pytest.approx(0.15)

    predicted_path = tmp_path / "predicted.json"
    gold_path = tmp_path / "gold.json"
    output_path = tmp_path / "gap.json"
    predicted_path.write_text(json.dumps({"test": summary["variants"][0]["predicted_test"]}), encoding="utf-8")
    gold_path.write_text(json.dumps({"test": summary["variants"][0]["gold_test"]}), encoding="utf-8")
    gap = gold_conditioning_gap_report(predicted_path, gold_path, output_path)
    assert gap["delta_gold_minus_predicted"]["sense_macro_f1"] == pytest.approx(0.4)
