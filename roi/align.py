"""Geometric registration of the reference image onto the query image."""
import logging
import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from roi.config import Config

log = logging.getLogger(__name__)


class AlignmentError(RuntimeError):
    """Raised when no plausible homography can be estimated."""


@dataclass(frozen=True)
class Alignment:
    homography: np.ndarray      # 3x3, maps reference pixel coords -> query pixel coords
    inliers: int
    refined: bool


def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _downscale(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    scale = min(1.0, max_side / max(gray.shape[:2]))
    if scale == 1.0:
        return gray, 1.0
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def _scale_matrix(s: float) -> np.ndarray:
    return np.diag([s, s, 1.0])


def _rescale_homography(h_small: np.ndarray, s_ref: float, s_query: float) -> np.ndarray:
    """Convert a homography estimated on downscaled images back to full resolution."""
    return np.linalg.inv(_scale_matrix(s_query)) @ h_small @ _scale_matrix(s_ref)


def detect_features(gray: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray | None, float]:
    """SIFT on a CLAHE-equalised, downscaled image.

    Returns (keypoint coords at the downscaled resolution, descriptors, scale factor).
    CLAHE makes keypoint detection consistent across the lighting perturbations.
    """
    small, scale = _downscale(gray, cfg.match_max_side)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    keypoints, descriptors = cv2.SIFT_create(nfeatures=cfg.sift_features, contrastThreshold=cfg.sift_contrast).detectAndCompute(clahe.apply(small), None)
    points = np.float32([k.pt for k in keypoints]).reshape(-1, 2)
    return points, descriptors, scale


def ratio_matches(des_a: np.ndarray, des_b: np.ndarray, ratio: float) -> list:
    """Nearest-neighbour matches from a to b that pass Lowe's ratio test."""
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_a, des_b, k=2)
    return [m for m, n in (p for p in matches if len(p) == 2) if m.distance < ratio * n.distance]


def estimate_homography(ref_gray: np.ndarray, query_gray: np.ndarray, cfg: Config) -> tuple[np.ndarray, int]:
    """SIFT + ratio test + RANSAC. Returns (H ref->query at full resolution, inlier count)."""
    pts_r, des_r, s_ref = detect_features(ref_gray, cfg)
    pts_q, des_q, s_qry = detect_features(query_gray, cfg)
    if des_r is None or des_q is None or len(pts_r) < cfg.min_inliers or len(pts_q) < cfg.min_inliers:
        raise AlignmentError("not enough keypoints")

    good = ratio_matches(des_r, des_q, cfg.lowe_ratio)
    if len(good) < cfg.min_inliers:
        raise AlignmentError(f"only {len(good)} good matches")

    src = np.float32([pts_r[m.queryIdx] for m in good])
    dst = np.float32([pts_q[m.trainIdx] for m in good])
    h_small, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_reproj_px)
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if h_small is None or inliers < cfg.min_inliers:
        raise AlignmentError(f"RANSAC found only {inliers} inliers")
    return _rescale_homography(h_small, s_ref, s_qry), inliers


def refine_ecc(ref_gray: np.ndarray, query_gray: np.ndarray, h_full: np.ndarray,
               query_mask: np.ndarray, cfg: Config) -> np.ndarray | None:
    """Sub-pixel refinement with ECC on downscaled images. Returns None if ECC fails."""
    ref_s, s = _downscale(ref_gray, cfg.ecc_max_side)
    qry_s, _ = _downscale(query_gray, cfg.ecc_max_side)
    mask_s = cv2.resize(query_mask.astype(np.uint8), (qry_s.shape[1], qry_s.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    h_small = _scale_matrix(s) @ h_full @ np.linalg.inv(_scale_matrix(s))
    # ECC finds W with input(W(x)) ~ template(x), i.e. W maps query -> reference
    warp = np.linalg.inv(h_small).astype(np.float32)
    warp /= warp[2, 2]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_iterations, cfg.ecc_eps)
    try:
        _, warp = cv2.findTransformECC(qry_s.astype(np.float32), ref_s.astype(np.float32), warp,
                                       cv2.MOTION_HOMOGRAPHY, criteria, mask_s, 5)
    except cv2.error as exc:
        log.warning("ECC refinement failed: %s", exc)
        return None
    h_ref_small = np.linalg.inv(warp.astype(np.float64))
    return np.linalg.inv(_scale_matrix(s)) @ h_ref_small @ _scale_matrix(s)


def is_plausible(h: np.ndarray, shape: tuple, cfg: Config) -> bool:
    """Reject degenerate fits: corners moved by more than a fraction of the diagonal, or extreme scale."""
    hgt, wid = shape[:2]
    corners = np.float32([[0, 0], [wid, 0], [wid, hgt], [0, hgt]]).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, h)
    shift = float(np.linalg.norm(moved - corners, axis=2).max())
    area = abs(cv2.contourArea(moved.reshape(-1, 2))) / (wid * hgt)
    return shift <= cfg.max_corner_shift_frac * math.hypot(wid, hgt) and 0.2 <= area <= 5.0


def _try_estimate(ref_gray: np.ndarray, query_gray: np.ndarray, cfg: Config) -> tuple[np.ndarray | None, int, str]:
    try:
        h, inliers = estimate_homography(ref_gray, query_gray, cfg)
    except AlignmentError as exc:
        return None, 0, str(exc)
    if not is_plausible(h, query_gray.shape, cfg):
        return None, 0, f"implausible homography from {inliers} inliers"
    return h, inliers, ""


def robust_homography(ref_gray: np.ndarray, query_gray: np.ndarray, cfg: Config) -> tuple[np.ndarray | None, int]:
    """Default SIFT fit; if it is weak, retry with more, lower-contrast features and keep the better one.

    Heavily over-exposed or blurred queries leave too few default features for a reliable fit.
    """
    h, inliers, why = _try_estimate(ref_gray, query_gray, cfg)
    if inliers >= cfg.align_retry_below:
        return h, inliers
    retry_cfg = replace(cfg, sift_features=cfg.retry_sift_features, sift_contrast=cfg.retry_sift_contrast)
    h2, inliers2, why2 = _try_estimate(ref_gray, query_gray, retry_cfg)
    if inliers2 > inliers:
        log.info("alignment retry with more features: %d -> %d inliers", inliers, inliers2)
        return h2, inliers2
    if h is None:
        log.warning("feature alignment failed (%s; retry: %s)", why, why2)
    return h, inliers


def align(ref: np.ndarray, query: np.ndarray, query_mask: np.ndarray, cfg: Config) -> Alignment:
    ref_gray, query_gray = _to_gray(ref), _to_gray(query)
    h, inliers = robust_homography(ref_gray, query_gray, cfg)
    if h is None:
        log.warning("falling back to identity alignment")
        return Alignment(np.eye(3), 0, False)
    if not cfg.ecc_refine:
        return Alignment(h, inliers, False)
    h_refined = refine_ecc(ref_gray, query_gray, h, query_mask, cfg)
    if h_refined is None or not _is_close(h, h_refined, query.shape):
        return Alignment(h, inliers, False)
    return Alignment(h_refined, inliers, True)


def _is_close(h_a: np.ndarray, h_b: np.ndarray, shape: tuple, max_px: float = 8.0) -> bool:
    """Guard against ECC diverging: the corners must move by less than max_px."""
    hgt, wid = shape[:2]
    corners = np.float32([[0, 0], [wid, 0], [wid, hgt], [0, hgt]]).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(corners, h_a)
    b = cv2.perspectiveTransform(corners, h_b)
    return float(np.abs(a - b).max()) < max_px


def warp_to_query(img: np.ndarray, h: np.ndarray, query_shape: tuple,
                  interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    hgt, wid = query_shape[:2]
    return cv2.warpPerspective(img, h, (wid, hgt), flags=interpolation, borderValue=0)


def view_scale(h: np.ndarray, query_point: tuple[float, float]) -> float:
    """Linear scale of the query relative to the reference around `query_point`.

    For a homography the local area ratio is det(H) / w^3; we take the inverse (query -> reference)
    at the query point and return 1 / sqrt of its area ratio.
    """
    h_inv = np.linalg.inv(h)
    h_inv = h_inv / h_inv[2, 2]
    x, y = query_point
    w = h_inv[2, 0] * x + h_inv[2, 1] * y + h_inv[2, 2]
    area_ratio = abs(np.linalg.det(h_inv) / w ** 3)
    return float(1.0 / math.sqrt(max(area_ratio, 1e-12)))


def support_mask(ref_shape: tuple, h: np.ndarray, query_shape: tuple) -> np.ndarray:
    """Boolean mask of query pixels that the warped reference covers."""
    ones = np.full(ref_shape[:2], 255, np.uint8)
    return warp_to_query(ones, h, query_shape, cv2.INTER_NEAREST) > 0
