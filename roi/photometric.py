"""Bring the query's colours to the reference's, so colour-based checks see both under the same lighting.

The query carries the photometric perturbations (colour cast, contrast, brightness, gamma, gradients);
the reference is a natural photo of the same board. Per-channel histogram matching inside the
comparable region undoes any monotonic per-channel transform; an optional low-frequency gain map
undoes smooth brightness gradients across the board.
"""
import cv2
import numpy as np

EPS = 1e-3


def match_histograms(src: np.ndarray, ref: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Per-channel CDF matching of `src` to `ref`, both uint8 BGR, statistics taken inside `region`."""
    if not region.any():
        return src.copy()
    out = np.empty_like(src)
    levels = np.arange(256)
    for c in range(src.shape[2]):
        src_cdf = np.cumsum(np.bincount(src[..., c][region], minlength=256)).astype(np.float64)
        ref_cdf = np.cumsum(np.bincount(ref[..., c][region], minlength=256)).astype(np.float64)
        src_cdf /= src_cdf[-1]
        ref_cdf /= ref_cdf[-1]
        lut = np.clip(np.round(np.interp(src_cdf, ref_cdf, levels)), 0, 255).astype(np.uint8)
        out[..., c] = lut[src[..., c]]
    return out


def _masked_blur(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    m = mask.astype(np.float32)
    return cv2.GaussianBlur(img * m, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), EPS)


def correct_gradient(src: np.ndarray, ref: np.ndarray, region: np.ndarray, sigma: float) -> np.ndarray:
    """Multiply each channel of `src` by blur(ref) / blur(src): removes smooth gain differences.

    sigma (px) must be much larger than a component, so real changes barely affect the gain map.
    """
    s, r = src.astype(np.float32), ref.astype(np.float32)
    out = np.empty_like(s)
    for c in range(s.shape[2]):
        gain = (_masked_blur(r[..., c], region, sigma) + 1.0) / (_masked_blur(s[..., c], region, sigma) + 1.0)
        out[..., c] = s[..., c] * gain
    return np.clip(out, 0, 255).astype(np.uint8)


WHITE_PATCH_FRACTION = 0.02   # brightest unsaturated pixels assumed neutral (labels, solder, pads)
SATURATED_LEVEL = 250
MIN_WHITE_PATCH_PIXELS = 200


def white_balance(img: np.ndarray, region: np.ndarray) -> np.ndarray:
    """White-patch balance: scale channels so the brightest unsaturated pixels in `region` become grey.

    Some reference photos themselves have a strong (e.g. warm) colour cast; matching the query to such
    a reference would copy the cast into both images and defeat colour-based checks.
    """
    candidates = img[region & (img.max(axis=2) < SATURATED_LEVEL)].astype(np.float32)
    if len(candidates) < MIN_WHITE_PATCH_PIXELS:
        return img
    # bright coloured parts (yellow resistors, orange capacitors) are not neutral: under a cast, neutral
    # objects become tinted but stay much less saturated, so only the less-saturated half competes
    sat = (candidates.max(axis=1) - candidates.min(axis=1)) / np.maximum(candidates.max(axis=1), 1.0)
    candidates = candidates[sat <= np.median(sat)]
    brightness = candidates.sum(axis=1)
    patch = candidates[brightness >= np.quantile(brightness, 1 - WHITE_PATCH_FRACTION)]
    illuminant = np.maximum(patch.mean(axis=0), 1.0)
    return np.clip(img.astype(np.float32) * (illuminant.mean() / illuminant), 0, 255).astype(np.uint8)


def colour_match(query: np.ndarray, ref: np.ndarray, region: np.ndarray, mode: str, sigma: float) -> np.ndarray:
    """mode: "none", "histogram" or "histogram+gradient"."""
    if mode == "none":
        return query
    if mode not in ("histogram", "histogram+gradient"):
        raise ValueError(f"unknown colour_match mode {mode!r}")
    matched = match_histograms(query, ref, region)
    if mode == "histogram+gradient":
        matched = correct_gradient(matched, ref, region, sigma)
    return matched
