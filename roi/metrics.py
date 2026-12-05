"""Scoring of predicted change masks against ground truth (our guess at the jury metric)."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PixelCounts:
    tp: int
    fp: int
    fn: int
    evaluated: int

    def __add__(self, other: "PixelCounts") -> "PixelCounts":
        return PixelCounts(self.tp + other.tp, self.fp + other.fp,
                           self.fn + other.fn, self.evaluated + other.evaluated)

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 1.0 if denom == 0 else 2 * self.tp / denom

    @property
    def iou(self) -> float:
        denom = self.tp + self.fp + self.fn
        return 1.0 if denom == 0 else self.tp / denom

    @property
    def fp_rate(self) -> float:
        return 0.0 if self.evaluated == 0 else self.fp / self.evaluated


def pixel_counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> PixelCounts:
    """Count TP/FP/FN over pixels where `valid` is true. All inputs are boolean arrays."""
    if not (pred.shape == gt.shape == valid.shape):
        raise ValueError(f"shape mismatch: pred {pred.shape}, gt {gt.shape}, valid {valid.shape}")
    p, g = pred & valid, gt & valid
    return PixelCounts(
        tp=int(np.count_nonzero(p & g)),
        fp=int(np.count_nonzero(p & ~g)),
        fn=int(np.count_nonzero(~p & g)),
        evaluated=int(np.count_nonzero(valid)),
    )


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


@dataclass(frozen=True)
class ImageLevel:
    accuracy: float
    precision: float
    recall: float


def image_level(preds: list[bool], gts: list[bool]) -> ImageLevel:
    if len(preds) != len(gts) or not preds:
        raise ValueError("preds and gts must be non-empty and of equal length")
    tp = sum(p and g for p, g in zip(preds, gts))
    fp = sum(p and not g for p, g in zip(preds, gts))
    fn = sum(g and not p for p, g in zip(preds, gts))
    correct = sum(p == g for p, g in zip(preds, gts))
    return ImageLevel(
        accuracy=correct / len(preds),
        precision=1.0 if tp + fp == 0 else tp / (tp + fp),
        recall=1.0 if tp + fn == 0 else tp / (tp + fn),
    )
