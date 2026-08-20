from __future__ import annotations

from pathlib import Path

import numpy as np


def interpolate_missing(array: np.ndarray) -> np.ndarray:
    data = np.array(array, dtype=np.float32, copy=True)
    if data.ndim < 2:
        return data
    for feature in np.ndindex(data.shape[1:]):
        series = data[(slice(None),) + feature]
        if not np.isnan(series).any():
            continue
        valid = np.flatnonzero(~np.isnan(series))
        if len(valid) == 0:
            data[(slice(None),) + feature] = 0.0
            continue
        missing = np.flatnonzero(np.isnan(series))
        series[missing] = np.interp(missing, valid, series[valid])
        data[(slice(None),) + feature] = series
    return data


def normalize_landmarks(
    array: np.ndarray,
    *,
    root_index: int = 0,
    scale_pair: tuple[int, int] | None = None,
) -> np.ndarray:
    data = np.array(array, dtype=np.float32, copy=True)
    if data.ndim != 3:
        raise ValueError("Landmark tensor must have shape [T, J, D]")
    root_index = min(root_index, data.shape[1] - 1)
    centered = data - data[:, root_index : root_index + 1, :]
    if scale_pair is None or max(scale_pair) >= data.shape[1]:
        scale = np.linalg.norm(centered.reshape(centered.shape[0], -1), axis=1, keepdims=True)
    else:
        left, right = scale_pair
        diff = centered[:, left, :] - centered[:, right, :]
        scale = np.linalg.norm(diff, axis=1, keepdims=True)
    scale = np.clip(scale, 1e-6, None)
    return centered / scale[:, None, :]


def append_kinematics(array: np.ndarray) -> np.ndarray:
    velocity = np.diff(array, axis=0, prepend=array[:1])
    acceleration = np.diff(velocity, axis=0, prepend=velocity[:1])
    jerk = np.diff(acceleration, axis=0, prepend=acceleration[:1])
    return np.concatenate([array, velocity, acceleration, jerk], axis=-1)


def compute_advanced_kinematics(
    pose: np.ndarray | None,
    face: np.ndarray | None,
    hands: np.ndarray | None,
    num_pose_joints: int = 13,
    num_hand_joints: int = 21,
) -> dict[str, np.ndarray]:
    """Compute advanced kinematics features including jerk, distances, and angles.

    Args:
        pose: Pose landmarks [T, J, 3] with J=13 typical joints
        face: Face landmarks [T, 478, 3]
        hands: Hands landmarks [T, 42, 3] (21 joints x 2 hands)

    Returns:
        Dictionary of feature arrays with keys like pose_pos, pose_vel, etc.
    """
    features = {}

    for name, data in [("pose", pose), ("face", face), ("hands", hands)]:
        if data is None:
            continue

        pos = data
        vel = np.diff(data, axis=0, prepend=data[:1])
        acc = np.diff(vel, axis=0, prepend=vel[:1])
        jerk = np.diff(acc, axis=0, prepend=acc[:1])

        features[f"{name}_pos"] = pos
        features[f"{name}_vel"] = vel
        features[f"{name}_acc"] = acc
        features[f"{name}_jerk"] = jerk

    if hands is not None and face is not None:
        lh_center = hands[:, :21, :].mean(axis=1, keepdims=True)
        rh_center = hands[:, 21:, :].mean(axis=1, keepdims=True)
        face_center = face[:, :468, :].mean(axis=1, keepdims=True)

        left_hand_to_face = np.linalg.norm(lh_center - face_center, axis=-1)
        right_hand_to_face = np.linalg.norm(rh_center - face_center, axis=-1)

        features["lh_face_dist"] = left_hand_to_face
        features["rh_face_dist"] = right_hand_to_face

    if pose is not None and hands is not None:
        left_wrist = pose[:, 7:8, :3]
        right_wrist = pose[:, 8:9, :3]
        lh_center = hands[:, :21, :].mean(axis=1, keepdims=True)
        rh_center = hands[:, 21:, :].mean(axis=1, keepdims=True)

        features["lw_lh_dist"] = np.linalg.norm(left_wrist - lh_center, axis=-1)
        features["rw_rh_dist"] = np.linalg.norm(right_wrist - rh_center, axis=-1)

    return features


def flatten_advanced_kinematics(features: dict[str, np.ndarray]) -> np.ndarray:
    """Flatten advanced kinematics features into a single array."""
    return np.concatenate(list(features.values()), axis=-1)


def load_raw_landmark_arrays(path: str | Path) -> dict[str, np.ndarray]:
    source = Path(path)
    if source.suffix == ".npz":
        with np.load(source) as payload:
            return {name: np.asarray(payload[name], dtype=np.float32) for name in payload.files}
    return {"pose": np.asarray(np.load(source), dtype=np.float32)}


def load_landmarks(
    path: str | Path,
    *,
    root_index: int = 0,
    scale_pair: tuple[int, int] | None = None,
    add_kinematics: bool = True,
    use_advanced_kinematics: bool = False,
) -> dict[str, np.ndarray]:
    arrays = load_raw_landmark_arrays(path)

    if use_advanced_kinematics:
        pose_data = arrays.get("pose")
        face_data = arrays.get("face")
        hands_data = arrays.get("hands")

        for name, data in [("pose", pose_data), ("face", face_data), ("hands", hands_data)]:
            if data is None:
                continue
            data = interpolate_missing(np.asarray(data, dtype=np.float32))
            data = normalize_landmarks(data, root_index=root_index, scale_pair=scale_pair)

        features = compute_advanced_kinematics(pose_data, face_data, hands_data)

        for key in list(features.keys()):
            features[key] = features[key].reshape(features[key].shape[0], -1)

        return features

    prepared: dict[str, np.ndarray] = {}
    for key in ("pose", "face", "hands"):
        if key not in arrays:
            continue
        data = interpolate_missing(np.asarray(arrays[key], dtype=np.float32))
        data = normalize_landmarks(data, root_index=root_index, scale_pair=scale_pair)
        if add_kinematics:
            data = append_kinematics(data)
        prepared[key] = data.reshape(data.shape[0], -1)
    return prepared
