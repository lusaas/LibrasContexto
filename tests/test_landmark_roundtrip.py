from __future__ import annotations

import numpy as np

from salembohm.data.landmarks import load_landmarks, load_raw_landmark_arrays


def test_raw_landmark_roundtrip(tmp_path) -> None:
    pose = np.random.rand(8, 33, 4).astype(np.float32)
    face = np.random.rand(8, 478, 3).astype(np.float32)
    hands = np.random.rand(8, 42, 3).astype(np.float32)
    path = tmp_path / "sample.npz"
    np.savez(path, pose=pose, face=face, hands=hands)

    raw = load_raw_landmark_arrays(path)
    assert raw["pose"].shape == (8, 33, 4)
    assert raw["face"].shape == (8, 478, 3)
    assert raw["hands"].shape == (8, 42, 3)

    processed = load_landmarks(path, add_kinematics=False)
    assert processed["pose"].shape == (8, 33 * 4)
    assert processed["face"].shape == (8, 478 * 3)
    assert processed["hands"].shape == (8, 42 * 3)
