from __future__ import annotations

from torch.utils.data import DataLoader

from salembohm.data.dataset import SequenceCollator, build_dataset_bundle


def test_dataset_bundle_and_collate(synthetic_experiment) -> None:
    bundle = build_dataset_bundle(synthetic_experiment.data)
    assert len(bundle.train) == 24
    assert len(bundle.val) == 8
    assert len(bundle.test) == 8
    assert bundle.input_dims["pose"] > 0
    assert bundle.input_dims["face"] > 0
    assert bundle.input_dims["hands"] > 0

    loader = DataLoader(bundle.train, batch_size=4, shuffle=False, collate_fn=SequenceCollator())
    batch = next(iter(loader))
    assert batch["rgb"].shape == (4, 12, 3, 16, 16)
    assert batch["pose"].shape[0] == 4
    assert batch["target_mask"].shape == (4, 12)
    assert batch["valid_mask"].all()
