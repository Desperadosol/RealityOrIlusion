"""Turning a score map into a clean binary change mask and an image-level decision.

Apparent changes from parallax (side faces of tall ICs, connectors, heatsinks) show up as thin,
elongated strips along component edges; real changes are whole components appearing or
disappearing, i.e. compact blobs. A large opening plus a shape filter separates the two.
Finally, a real change shows bare board in one image and a (non-board) component in the other,
while parallax mixes the same component and board in both.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from roi.config import Config
from roi.validity import dilate, erode


@dataclass(frozen=True)
class Candidate:
    """One blob after thresholding and morphology, with the result of every check."""
    label: int
    bbox: tuple[int, int, int, int]     # x, y, w, h
    area: int
    compact: bool
    board_diff: float
    ring_contrast: float
    kept: bool
    reason: str                         # "kept" or the first check that failed

    @property
    def weight(self) -> float:
        """Contribution to the image score: area x ring contrast (0 if not kept)."""
        return self.area * self.ring_contrast if self.kept else 0.0


@dataclass(frozen=True)
class BlobAnalysis:
    raw: np.ndarray                     # score >= threshold, inside the valid area
    cleaned: np.ndarray                 # after closing and opening
    labels: np.ndarray                  # connected components of `cleaned`
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class Decision:
    mask: np.ndarray
    has_change: bool
    score: float            # image score: max or sum of kept blobs' area x ring contrast
    components: int
    analysis: BlobAnalysis | None = None


def _morph(mask: np.ndarray, op: int, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(mask.astype(np.uint8), op, kernel) > 0


def _is_compact(component: np.ndarray, area: int, cfg: Config) -> bool:
    """Blob-like: not too elongated and filling most of its rotated bounding box."""
    if not cfg.min_component_area <= area <= cfg.max_component_area:
        return False
    points = cv2.findNonZero(component.astype(np.uint8))
    (_, _), (w, h), _ = cv2.minAreaRect(points)
    short, long_ = sorted((max(w, 1.0), max(h, 1.0)))
    return long_ / short <= cfg.max_aspect and area / (w * h + 1e-6) >= cfg.min_fill


def _ring_contrast(score: np.ndarray, valid: np.ndarray, labels: np.ndarray, label: int,
                   bbox: tuple[int, int, int, int], cfg: Config) -> float:
    """Mean score inside the blob minus mean score in a surrounding ring.

    A real change is an isolated anomaly: the board around a missing chip still matches.
    Viewpoint artefacts are high everywhere, so their ring is high too.
    Computed on a crop around the blob for speed.
    """
    x, y, w, h = bbox
    pad = cfg.ring_px + 1
    y0, y1 = max(y - pad, 0), min(y + h + pad, score.shape[0])
    x0, x1 = max(x - pad, 0), min(x + w + pad, score.shape[1])
    comp = labels[y0:y1, x0:x1] == label
    ring = dilate(comp, cfg.ring_px) & ~dilate(comp, cfg.ring_gap_px) & valid[y0:y1, x0:x1]
    if not ring.any():
        return 0.0
    crop = score[y0:y1, x0:x1]
    return float(crop[comp].mean() - crop[ring].mean())


def _board_diff(board_q: np.ndarray, board_r: np.ndarray, comp: np.ndarray,
                bbox: tuple[int, int, int, int], erode_px: int = 0) -> float:
    """|board fraction in query - in reference| over the blob, optionally over its eroded core only
    (the blob spills past a chip onto board present in both images, which dilutes the difference)."""
    x, y, w, h = bbox
    core = comp
    if erode_px > 0:
        # pad with background first: the blob fills its bounding box, and OpenCV erosion treats the
        # area outside the array as foreground, so it would never erode from the outer edges
        padded = np.pad(comp, erode_px)
        core = erode(padded, erode_px)[erode_px:-erode_px, erode_px:-erode_px]
    if not core.any():
        core = comp
    return abs(float(board_q[y:y + h, x:x + w][core].mean()) - float(board_r[y:y + h, x:x + w][core].mean()))


def analyse_blobs(score: np.ndarray, valid: np.ndarray, board_q: np.ndarray, board_r: np.ndarray,
                  cfg: Config) -> BlobAnalysis:
    """Threshold, clean up and test every candidate blob (all checks are evaluated for every blob)."""
    raw = (score >= cfg.score_thresh) & valid
    cleaned = _morph(_morph(raw, cv2.MORPH_CLOSE, cfg.close_px), cv2.MORPH_OPEN, cfg.open_px)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), connectivity=8)
    candidates = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(v) for v in stats[i, :4])
        comp = labels[y:y + h, x:x + w] == i
        compact = _is_compact(comp, area, cfg)
        board = _board_diff(board_q, board_r, comp, (x, y, w, h), cfg.board_core_erode_px)
        contrast = _ring_contrast(score, valid, labels, i, (x, y, w, h), cfg)
        if not compact:
            reason = "not compact"
        elif board < cfg.min_board_diff:
            reason = "same material in both images"
        elif contrast < cfg.min_ring_contrast:
            reason = "does not stand out"
        else:
            reason = "kept"
        candidates.append(Candidate(i, (x, y, w, h), area, compact, board, contrast, reason == "kept", reason))
    return BlobAnalysis(raw, cleaned, labels, tuple(candidates))


def binarize(score: np.ndarray, valid: np.ndarray, board_q: np.ndarray, board_r: np.ndarray,
             cfg: Config) -> Decision:
    analysis = analyse_blobs(score, valid, board_q, board_r, cfg)
    kept = [cand for cand in analysis.candidates if cand.kept]
    weights = [cand.weight for cand in kept]
    final = dilate(np.isin(analysis.labels, [cand.label for cand in kept]), cfg.final_dilate_px) & valid
    image_score = sum(weights) if cfg.has_change_rule == "sum" else max(weights, default=0.0)
    return Decision(mask=final, has_change=image_score >= cfg.has_change_min_score,
                    score=image_score, components=len(kept), analysis=analysis)
