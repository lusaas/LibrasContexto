from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def macro_f1_from_confusion(matrix: np.ndarray) -> float:
    present = matrix.sum(axis=1) > 0
    if not present.any():
        return 0.0
    tp = np.diag(matrix).astype(np.float64)
    precision = tp / np.clip(matrix.sum(axis=0), 1, None)
    recall = tp / np.clip(matrix.sum(axis=1), 1, None)
    numerator = 2 * precision * recall
    denominator = precision + recall
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(f1[present].mean())


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def expected_calibration_error(probabilities: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    bucket_ids = np.clip((confidences * bins).astype(int), 0, bins - 1)
    total = len(y_true)
    error = 0.0
    for bucket in range(bins):
        mask = bucket_ids == bucket
        if not mask.any():
            continue
        bucket_confidence = confidences[mask].mean()
        bucket_accuracy = (predictions[mask] == y_true[mask]).mean()
        error += abs(bucket_accuracy - bucket_confidence) * mask.mean()
    return float(error) if total else 0.0


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[y_true == 1]
    negatives = scores[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return math.nan
    comparisons = (positives[:, None] > negatives[None, :]).mean()
    ties = (positives[:, None] == negatives[None, :]).mean()
    return float(comparisons + 0.5 * ties)


def bootstrap_interval(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    iterations: int = 200,
    seed: int = 13,
) -> tuple[float, float]:
    if len(y_true) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), len(y_true))
        values.append(metric_fn(y_true[indices], y_pred[indices]))
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


@dataclass(slots=True)
class EvaluationResult:
    loss: float
    gloss_accuracy: float
    gloss_macro_f1: float
    sense_accuracy: float
    sense_macro_f1: float
    sense_ece: float
    per_gloss_accuracy: dict[str, float]
    per_gloss_auroc: dict[str, float]
    sense_confusion: list[list[int]]
    per_gloss_confusion: dict[str, list[list[int]]]
    bootstrap_ci: dict[str, tuple[float, float]]
    predictions: dict[str, list[int]]
    probabilities: dict[str, list[list[float]]]

    def to_dict(self) -> dict[str, object]:
        return {
            "loss": self.loss,
            "gloss_accuracy": self.gloss_accuracy,
            "gloss_macro_f1": self.gloss_macro_f1,
            "sense_accuracy": self.sense_accuracy,
            "sense_macro_f1": self.sense_macro_f1,
            "sense_ece": self.sense_ece,
            "per_gloss_accuracy": self.per_gloss_accuracy,
            "per_gloss_auroc": self.per_gloss_auroc,
            "sense_confusion": self.sense_confusion,
            "per_gloss_confusion": self.per_gloss_confusion,
            "bootstrap_ci": {key: list(value) for key, value in self.bootstrap_ci.items()},
            "predictions": self.predictions,
            "probabilities": self.probabilities,
        }


def build_evaluation_result(
    *,
    loss: float,
    gloss_true: np.ndarray,
    gloss_pred: np.ndarray,
    sense_true: np.ndarray,
    sense_pred: np.ndarray,
    sense_prob: np.ndarray,
    gloss_labels: list[str],
    sense_labels: list[str],
    gloss_lookup: dict[int, str],
    sense_lookup: dict[int, str],
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> EvaluationResult:
    gloss_conf = confusion_matrix(gloss_true, gloss_pred, len(gloss_lookup))
    sense_conf = confusion_matrix(sense_true, sense_pred, len(sense_lookup))

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, gloss_name in enumerate(gloss_labels):
        grouped_indices[gloss_name].append(idx)

    per_gloss_accuracy: dict[str, float] = {}
    per_gloss_auroc: dict[str, float] = {}
    per_gloss_confusion: dict[str, list[list[int]]] = {}
    for gloss_name, indices in grouped_indices.items():
        idxs = np.asarray(indices, dtype=np.int64)
        per_gloss_accuracy[gloss_name] = accuracy(sense_true[idxs], sense_pred[idxs])
        gloss_matrix = confusion_matrix(sense_true[idxs], sense_pred[idxs], len(sense_lookup))
        per_gloss_confusion[gloss_name] = gloss_matrix.tolist()
        unique_senses = np.unique(sense_true[idxs])
        if len(unique_senses) == 2:
            positive = unique_senses[1]
            binary_true = (sense_true[idxs] == positive).astype(np.int64)
            per_gloss_auroc[gloss_name] = binary_auroc(binary_true, sense_prob[idxs, positive])

    bootstrap_ci = {
        "sense_macro_f1": bootstrap_interval(
            lambda truth, pred: macro_f1_from_confusion(confusion_matrix(truth, pred, len(sense_lookup))),
            sense_true,
            sense_pred,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        ),
        "sense_accuracy": bootstrap_interval(
            accuracy,
            sense_true,
            sense_pred,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        ),
    }

    return EvaluationResult(
        loss=loss,
        gloss_accuracy=accuracy(gloss_true, gloss_pred),
        gloss_macro_f1=macro_f1_from_confusion(gloss_conf),
        sense_accuracy=accuracy(sense_true, sense_pred),
        sense_macro_f1=macro_f1_from_confusion(sense_conf),
        sense_ece=expected_calibration_error(sense_prob, sense_true),
        per_gloss_accuracy=per_gloss_accuracy,
        per_gloss_auroc=per_gloss_auroc,
        sense_confusion=sense_conf.tolist(),
        per_gloss_confusion=per_gloss_confusion,
        bootstrap_ci=bootstrap_ci,
        predictions={
            "gloss_true": gloss_true.tolist(),
            "gloss_pred": gloss_pred.tolist(),
            "sense_true": sense_true.tolist(),
            "sense_pred": sense_pred.tolist(),
            "gloss_labels": gloss_labels,
            "sense_labels": sense_labels,
            "gloss_lookup": [gloss_lookup[idx] for idx in range(len(gloss_lookup))],
            "sense_lookup": [sense_lookup[idx] for idx in range(len(sense_lookup))],
        },
        probabilities={"sense": sense_prob.tolist()},
    )
