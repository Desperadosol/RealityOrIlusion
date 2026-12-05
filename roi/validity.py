"""Regions of the query that can't be compared: black fill, synthetic occlusions, glare."""
import cv2
import numpy as np

from roi.config import Config


def _disk(radius: int) -> np.ndarray:
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return cv2.dilate(mask.astype(np.uint8), _disk(radius)) > 0


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return cv2.erode(mask.astype(np.uint8), _disk(radius)) > 0


def _components_touching_border(mask: np.ndarray) -> np.ndarray:
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    border_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border_labels = border_labels[border_labels != 0]
    return np.isin(labels, border_labels)


def black_fill_mask(query: np.ndarray, cfg: Config) -> np.ndarray:
    """Near-black pixels connected to the image border (homography fill), not dark ICs."""
    dark = query.max(axis=2) <= cfg.black_level
    return _components_touching_border(dark)


def local_std(gray: np.ndarray, window: int) -> np.ndarray:
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window))
    mean_sq = cv2.boxFilter(g * g, -1, (window, window))
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


def flat_occlusion_mask(query: np.ndarray, cfg: Config) -> np.ndarray:
    """Large textureless, low-saturation regions: the synthetic grey occluders."""
    gray = cv2.cvtColor(query, cv2.COLOR_BGR2GRAY)
    flat = local_std(gray, cfg.flat_std_window) < cfg.flat_std_thresh
    sat = cv2.cvtColor(query, cv2.COLOR_BGR2HSV)[..., 1]
    candidates = flat & (sat < 40) & (gray > cfg.black_level)
    min_area = cfg.flat_min_area_frac * gray.size
    occl = _keep_rectangles(_keep_large(candidates, min_area), cfg.flat_min_rectangularity)
    # the box filter shrinks the flat region by half a window; grow it back
    return dilate(occl, cfg.flat_std_window)


def _keep_large(mask: np.ndarray, min_area: float) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.isin(labels, keep)


def _keep_rectangles(mask: np.ndarray, min_fill: float) -> np.ndarray:
    """Keep components that fill most of their axis-aligned bounding box."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= min_fill * stats[i, cv2.CC_STAT_WIDTH] * stats[i, cv2.CC_STAT_HEIGHT]]
    return np.isin(labels, keep)


def glare_mask(query: np.ndarray, cfg: Config) -> np.ndarray:
    """Large saturated blobs (specular glare), ignoring small bright pads and labels."""
    gray = cv2.cvtColor(query, cv2.COLOR_BGR2GRAY)
    return dilate(_keep_large(gray >= cfg.glare_level, cfg.glare_min_area), cfg.glare_dilate_px)


def board_mask(bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """Pixels of bare PCB substrate: green/teal hue with some saturation.

    A per-image adaptive colour model was tried and dropped: it absorbs desaturated chip tops into the
    board and halved pixel F1 end to end (see README).
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (hue >= cfg.board_hue_min) & (hue <= cfg.board_hue_max) & (sat >= cfg.board_sat_min) & (val >= cfg.black_level)


def valid_mask(query: np.ndarray, support: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Return (valid comparable region, occlusion mask)."""
    occlusion = flat_occlusion_mask(query, cfg)
    valid = support & ~black_fill_mask(query, cfg) & ~occlusion
    return erode(valid, cfg.border_erode_px), occlusion
