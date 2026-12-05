"""Change score from shift-searched patch matching on texture *and* appearance.

Reference and query are different photographs of the board, so tall components show parallax
and shadows differ. For every candidate shift we measure a joint patch dissimilarity:

    d_s(x) = (1 - ZNCC_s(x)) / 2  +  w_l * |dL_s(x)|  +  w_c * |d(a,b)_s(x)|

where ZNCC compares texture (invariant to local brightness/contrast) and the mean terms compare
patch appearance on illumination-normalised Lab channels (a missing black chip on green board
is flat in both images, so only the appearance term sees it). A patch is changed only if *no*
shift explains it, in both directions.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from roi.config import Config
from roi.parallax import BandField, ParallaxModel, band_field

EPS = 1e-3


def _box(img: np.ndarray, window: int) -> np.ndarray:
    return cv2.boxFilter(img, -1, (window, window), borderType=cv2.BORDER_REFLECT)


def _shift(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """out(x, y) = img(x + dx, y + dy), edge-replicated."""
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)


def masked_blur(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that ignores pixels outside `mask` (no bleeding from borders/occluders)."""
    m = mask.astype(np.float32)
    return cv2.GaussianBlur(img * m, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), EPS)


def _standardize(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = x[mask]
    if vals.size == 0:
        return np.zeros_like(x)
    return (x - vals.mean()) / max(float(vals.std()), EPS)


def normalized_channels(bgr: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Illumination-normalised (L, ab) at the given resolution.

    L is divided by its smooth local mean (removes brightness gradients) and standardised;
    a/b have their smooth local mean removed (removes colour casts) and share one scale.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum = lab[..., 0] + 1.0
    lum = _standardize(lum / np.maximum(masked_blur(lum, mask, sigma), EPS), mask)
    ab = np.stack([lab[..., c] - masked_blur(lab[..., c], mask, sigma) for c in (1, 2)], axis=-1)
    ab_scale = max(float(np.sqrt((ab[mask] ** 2).sum(axis=-1).mean())), EPS)
    return lum, ab / ab_scale


SHARPNESS_SIGMAS = (0.0, 0.5, 0.8, 1.2, 1.6, 2.2, 3.0)


def _sharpness(gray: np.ndarray, mask: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F)[mask].var())


def match_sharpness(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blur the sharper of two BGR images so both have similar high-frequency energy.

    Reference and query can differ in focus/zoom; without this, texture never matches.
    """
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    sharp_a, sharp_b = _sharpness(gray_a, mask), _sharpness(gray_b, mask)
    swap = sharp_a < sharp_b
    sharper, gray_sharper, target = (b, gray_b, sharp_a) if swap else (a, gray_a, sharp_b)

    def blurred(img: np.ndarray, sigma: float) -> np.ndarray:
        return img if sigma == 0 else cv2.GaussianBlur(img, (0, 0), sigma)

    best_sigma = min(SHARPNESS_SIGMAS,
                     key=lambda sg: abs(np.log((_sharpness(blurred(gray_sharper, sg), mask) + EPS) / (target + EPS))))
    softened = blurred(sharper, best_sigma)
    return (a, softened) if swap else (softened, b)


@dataclass(frozen=True)
class PatchStats:
    """Box-filtered patch statistics shared by every candidate shift."""
    q_lum: np.ndarray
    r_lum: np.ndarray
    mu_q: np.ndarray
    var_q: np.ndarray
    mu_r: np.ndarray
    var_r: np.ndarray
    ab_q: np.ndarray        # (H, W, 2) patch-mean chroma
    ab_r: np.ndarray


def patch_stats(q_lum: np.ndarray, r_lum: np.ndarray, q_ab: np.ndarray, r_ab: np.ndarray, win: int) -> PatchStats:
    mu_q, mu_r = _box(q_lum, win), _box(r_lum, win)
    return PatchStats(
        q_lum=q_lum, r_lum=r_lum, mu_q=mu_q, mu_r=mu_r,
        var_q=np.maximum(_box(q_lum * q_lum, win) - mu_q ** 2, 0),
        var_r=np.maximum(_box(r_lum * r_lum, win) - mu_r ** 2, 0),
        ab_q=_box(q_ab, win), ab_r=_box(r_ab, win),
    )


def _joint_dissimilarity(cov: np.ndarray, var_q: np.ndarray, var_rs: np.ndarray, mu_q: np.ndarray,
                         mu_rs: np.ndarray, ab_q: np.ndarray, ab_rs: np.ndarray, cfg: Config) -> np.ndarray:
    ncc = (cov + cfg.ncc_reg) / np.sqrt((var_q + cfg.ncc_reg) * (var_rs + cfg.ncc_reg))
    ab_diff = np.linalg.norm(ab_q - ab_rs, axis=-1)
    return (1.0 - ncc) / 2 + cfg.weight_lum * np.abs(mu_q - mu_rs) + cfg.weight_chroma * ab_diff


def best_match_dissimilarity(stats: PatchStats, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Min joint dissimilarity over a square of shifts, in both directions (no parallax model).

    Returns (fwd, rev): fwd(x) = how badly the best nearby reference patch explains the query
    patch at x; rev(x) = the same for the reference patch at x among nearby query patches.
    """
    win = cfg.ncc_window
    fwd = np.full(stats.q_lum.shape, np.inf, np.float32)
    rev = np.full(stats.q_lum.shape, np.inf, np.float32)
    radius = cfg.search_radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            r_s, mu_rs, var_rs = (_shift(a, dx, dy) for a in (stats.r_lum, stats.mu_r, stats.var_r))
            cov = _box(stats.q_lum * r_s, win) - stats.mu_q * mu_rs
            d = _joint_dissimilarity(cov, stats.var_q, var_rs, stats.mu_q, mu_rs,
                                     stats.ab_q, _shift(stats.ab_r, dx, dy), cfg)
            np.minimum(fwd, d, out=fwd)
            # d(x) compares ref patch at x+s with query patch at x: the reverse score of ref
            # location x+s under shift -s
            np.minimum(rev, _shift(d, -dx, -dy), out=rev)
    return fwd, rev


def _pad(img: np.ndarray, r: int) -> np.ndarray:
    return cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REPLICATE)


def constrained_dissimilarity(stats: PatchStats, field: BandField, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Like best_match_dissimilarity, but each pixel only searches the shifts its parallax band allows.

    Works tile by tile: each tile evaluates only the shifts its band can reach, then masks them per
    pixel. Shifts use edge-replicated padding, identical to the square search's _shift.
    """
    win, half = cfg.ncc_window, cfg.ncc_window // 2
    hgt, wid = stats.q_lum.shape
    r = field.radius
    r_lum_p, mu_r_p, var_r_p, ab_r_p = (_pad(a, r) for a in (stats.r_lum, stats.mu_r, stats.var_r, stats.ab_r))
    fwd = np.full((hgt, wid), np.inf, np.float32)
    rev_p = np.full((hgt + 2 * r, wid + 2 * r), np.inf, np.float32)
    tile = cfg.parallax_tile

    for y0 in range(0, hgt, tile):
        for x0 in range(0, wid, tile):
            y1, x1 = min(y0 + tile, hgt), min(x0 + tile, wid)
            ey0, ey1, ex0, ex1 = max(y0 - half, 0), min(y1 + half, hgt), max(x0 - half, 0), min(x1 + half, wid)
            inner = (slice(y0 - ey0, y1 - ey0), slice(x0 - ex0, x1 - ex0))
            q_e = stats.q_lum[ey0:ey1, ex0:ex1]
            tile_field = field.crop(slice(y0, y1), slice(x0, x1))
            mu_q, var_q, ab_q = stats.mu_q[y0:y1, x0:x1], stats.var_q[y0:y1, x0:x1], stats.ab_q[y0:y1, x0:x1]
            for dx, dy in tile_field.candidate_shifts():
                allowed = tile_field.allowed(dx, dy)
                if not allowed.any():
                    continue
                r_e = r_lum_p[ey0 + r + dy:ey1 + r + dy, ex0 + r + dx:ex1 + r + dx]
                tgt = (slice(y0 + r + dy, y1 + r + dy), slice(x0 + r + dx, x1 + r + dx))
                mu_rs = mu_r_p[tgt]
                cov = _box(q_e * r_e, win)[inner] - mu_q * mu_rs
                d = _joint_dissimilarity(cov, var_q, var_r_p[tgt], mu_q, mu_rs, ab_q, ab_r_p[tgt], cfg)
                d = np.where(allowed, d, np.inf).astype(np.float32)
                np.minimum(fwd[y0:y1, x0:x1], d, out=fwd[y0:y1, x0:x1])
                np.minimum(rev_p[tgt], d, out=rev_p[tgt])
    return fwd, rev_p[r:r + hgt, r:r + wid]


def combine_directions(fwd: np.ndarray, rev: np.ndarray, cfg: Config) -> np.ndarray:
    """'min': changed only if neither image's patch is explained (tolerant, but over long search ranges
    the bare board around an added/removed part explains it away). 'max': changed if either image has
    content the other can't explain within its search range."""
    return np.maximum(fwd, rev) if cfg.direction_combine == "max" else np.minimum(fwd, rev)


def _resize(img: np.ndarray, scale: float, interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interpolation)


def change_score(query: np.ndarray, warped_ref: np.ndarray, valid: np.ndarray, cfg: Config,
                 parallax: ParallaxModel | None = None) -> np.ndarray:
    """Non-negative change score map at full query resolution (roughly 0 = same, >1 = changed).

    With a parallax model, each pixel searches only along its parallax direction; without one, a
    square of +/- cfg.search_radius.
    """
    scale = cfg.diff_scale
    v = _resize(valid.astype(np.uint8), scale, cv2.INTER_NEAREST) > 0
    sigma = cfg.illum_sigma * scale
    q_small, r_small = match_sharpness(_resize(query, scale), _resize(warped_ref, scale), v)
    q_lum, q_ab = normalized_channels(q_small, v, sigma)
    r_lum, r_ab = normalized_channels(r_small, v, sigma)
    stats = patch_stats(q_lum, r_lum, q_ab, r_ab, cfg.ncc_window)
    if parallax is None:
        fwd, rev = best_match_dissimilarity(stats, cfg)
    else:
        fwd, rev = constrained_dissimilarity(stats, band_field(parallax, q_lum.shape, scale, cfg), cfg)
    dissim = cv2.GaussianBlur(combine_directions(fwd, rev, cfg), (0, 0), cfg.score_blur_sigma)
    full = cv2.resize(dissim, (query.shape[1], query.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.where(valid, full, 0.0).astype(np.float32)
