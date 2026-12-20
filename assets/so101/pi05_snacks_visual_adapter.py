"""Fit small joint-target corrections to the fruit pose in the overhead RGB image."""

from dataclasses import dataclass
from hashlib import file_digest

import numpy as np

from pi05_snacks_data import SNACK_OBJECTS, SNACK_STAGES
from pi05_snacks_vision import fruit_image_pose
from smolvla_data import IMAGE_KEY, JOINTS, STATE_KEY


N_JOINTS = len(JOINTS)
PLACEMENT_START = SNACK_STAGES.index("carry")
FEATURE_FLOOR = np.r_[[1.0, 1.0, 0.05, 0.05], np.full(2 * N_JOINTS, 0.02)]
GROUPS = (len(SNACK_OBJECTS), len(SNACK_STAGES))


def weight_digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def features_for_stage(pose, predicted, state, stage):
    # During placement the measured arm state also describes how the fruit was carried.
    joints = state if stage >= PLACEMENT_START else np.zeros(N_JOINTS)
    return np.r_[pose, predicted, joints]


@dataclass
class VisualActionAdapter:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    limit: np.ndarray

    @classmethod
    def fit(cls, features, raw, teacher, objects, stages, regularization):
        n_features = len(FEATURE_FLOOR)
        center = np.empty((*GROUPS, n_features))
        scale = np.empty_like(center)
        weights = np.empty((*GROUPS, n_features, N_JOINTS))
        bias = np.empty((*GROUPS, N_JOINTS))
        limit = np.empty_like(bias)
        for group in np.ndindex(GROUPS):
            indices = (objects == group[0]) & (stages == group[1])
            if np.count_nonzero(indices) < 3:
                raise ValueError(f"Need at least three observations for {SNACK_OBJECTS[group[0]]}/{SNACK_STAGES[group[1]]}")
            x = features[indices]
            residual = teacher[indices] - raw[indices]
            center[group] = x.mean(axis=0)
            scale[group] = np.maximum(x.std(axis=0), FEATURE_FLOOR)
            x = (x - center[group]) / scale[group]
            bias[group] = residual.mean(axis=0)
            weights[group] = np.linalg.solve(
                x.T @ x + regularization * np.eye(n_features), x.T @ (residual - bias[group]),
            )
            limit[group] = 1.5 * np.max(np.abs(residual), axis=0) + 0.001
        return cls(center, scale, weights, bias, limit)

    def correct(self, features, raw, object_index, stage):
        group = (object_index, stage)
        normalized = (features - self.center[group]) / self.scale[group]
        correction = normalized @ self.weights[group] + self.bias[group]
        return (raw + np.clip(correction, -self.limit[group], self.limit[group])).astype(np.float32)

    def wrap(self, predict):
        pose = None

        def predict_with_visual_correction(observation, object_name, stage):
            nonlocal pose
            raw = predict(observation, object_name, stage)
            if stage == 0:
                # The open parked arm leaves an unobstructed view. Reacquire on every retry.
                pose = fruit_image_pose(observation[IMAGE_KEY], object_name)
            predict_with_visual_correction.last_visual_correction = {
                "raw_pi05_target_rad": raw.tolist(),
                "source_center_row_col_224": None if pose is None else pose[:2].tolist(),
            }
            if pose is None:
                return raw
            features = features_for_stage(pose, raw, observation[STATE_KEY], stage)
            return self.correct(features, raw, SNACK_OBJECTS.index(object_name), stage)

        return predict_with_visual_correction

    def save(self, path, base_adapter):
        np.savez_compressed(path, format_version=1, base_sha256=weight_digest(base_adapter), joints=JOINTS,
                            objects=SNACK_OBJECTS, stages=SNACK_STAGES, **vars(self))

    @classmethod
    def load(cls, path, base_adapter):
        with np.load(path, allow_pickle=False) as data:
            if (int(data["format_version"]) != 1 or str(data["base_sha256"]) != weight_digest(base_adapter)
                    or tuple(data["objects"]) != SNACK_OBJECTS or tuple(data["stages"]) != SNACK_STAGES
                    or tuple(data["joints"]) != tuple(JOINTS)):
                raise ValueError(f"Visual adapter does not match the base weights or action schema: {path}")
            arrays = {key: data[key] for key in ("center", "scale", "weights", "bias", "limit")}
        shapes = {"center": (*GROUPS, len(FEATURE_FLOOR)), "scale": (*GROUPS, len(FEATURE_FLOOR)),
                  "weights": (*GROUPS, len(FEATURE_FLOOR), N_JOINTS),
                  "bias": (*GROUPS, N_JOINTS), "limit": (*GROUPS, N_JOINTS)}
        if any(value.shape != shapes[key] or not np.isfinite(value).all() for key, value in arrays.items()):
            raise ValueError(f"Invalid visual adapter weights in {path}")
        if np.any(arrays["scale"] <= 0) or np.any(arrays["limit"] <= 0):
            raise ValueError(f"Invalid visual adapter scales in {path}")
        return cls(**arrays)

