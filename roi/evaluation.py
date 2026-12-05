"""Scoring predictions against ground truth, per pair and in aggregate."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roi.io import read_mask
from roi.metrics import ImageLevel, PixelCounts, image_level, mask_iou, pixel_counts


@dataclass(frozen=True)
class PairResult:
    id: str
    category: str
    gt_has_change: bool
    pred_has_change: bool
    counts: PixelCounts
    valid_iou: float


@dataclass(frozen=True)
class Report:
    pairs: list[PairResult]
    micro: PixelCounts
    macro_f1: float
    macro_iou: float
    image: ImageLevel
    mean_valid_iou: float


def load_gt(gt_entry: dict, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(change mask, valid mask) for one ground-truth entry."""
    return read_mask(data_dir / gt_entry["change_mask"]), read_mask(data_dir / gt_entry["valid_mask"])


def score_pair(gt_entry: dict, gt_masks: tuple[np.ndarray, np.ndarray], pred_change: np.ndarray,
               pred_valid: np.ndarray, pred_has_change: bool) -> PairResult:
    gt, valid = gt_masks
    return PairResult(
        id=gt_entry["id"],
        category=gt_entry.get("category", "?"),
        gt_has_change=bool(gt_entry["has_change"]),
        pred_has_change=pred_has_change,
        counts=pixel_counts(pred_change, gt, valid),
        valid_iou=mask_iou(pred_valid, valid),
    )


def summarize(results: list[PairResult]) -> Report:
    micro = sum((r.counts for r in results), PixelCounts(0, 0, 0, 0))
    changed = [r for r in results if r.gt_has_change]
    return Report(
        pairs=results,
        micro=micro,
        macro_f1=float(np.mean([r.counts.f1 for r in changed])) if changed else 1.0,
        macro_iou=float(np.mean([r.counts.iou for r in changed])) if changed else 1.0,
        image=image_level([r.pred_has_change for r in results], [r.gt_has_change for r in results]),
        mean_valid_iou=float(np.mean([r.valid_iou for r in results])),
    )


def format_report(report: Report) -> str:
    lines = [f"{'id':<11}{'category':<23}{'gt':>4}{'pred':>6}{'F1':>7}{'IoU':>7}{'FP%':>8}{'validIoU':>10}"]
    for r in report.pairs:
        lines.append(
            f"{r.id:<11}{r.category:<23}{int(r.gt_has_change):>4}{int(r.pred_has_change):>6}"
            f"{r.counts.f1:>7.3f}{r.counts.iou:>7.3f}{100 * r.counts.fp_rate:>8.3f}{r.valid_iou:>10.3f}"
        )
    by_cat: dict[str, list[PairResult]] = defaultdict(list)
    for r in report.pairs:
        by_cat[r.category].append(r)
    lines.append("")
    lines.append(f"{'category':<23}{'n':>3}{'img acc':>9}{'micro F1':>10}")
    for cat, rs in sorted(by_cat.items()):
        acc = np.mean([r.pred_has_change == r.gt_has_change for r in rs])
        micro = sum((r.counts for r in rs), PixelCounts(0, 0, 0, 0))
        lines.append(f"{cat:<23}{len(rs):>3}{acc:>9.2f}{micro.f1:>10.3f}")
    img = report.image
    lines += [
        "",
        (f"pixel  micro F1 {report.micro.f1:.3f}  micro IoU {report.micro.iou:.3f}  "
         f"macro F1 (changed pairs) {report.macro_f1:.3f}  macro IoU {report.macro_iou:.3f}"),
        f"image  has_change acc {img.accuracy:.3f}  precision {img.precision:.3f}  recall {img.recall:.3f}",
        f"valid  mean IoU vs GT valid_mask {report.mean_valid_iou:.3f}",
    ]
    return "\n".join(lines)
