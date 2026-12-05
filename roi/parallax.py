"""Plane + parallax model: constrain the patch search to how tall parts actually move.

After the board-plane homography, a point off that plane appears displaced in the warped reference
along the line joining it to the epipole e (homogeneous, unit norm), by an amount proportional to
its distance from the epipole and to a per-point factor gamma that depends only on its height:

    x_ref_warped - x_query  ~=  gamma * v(x),   v(x) = x * e_w - e_xy

(For an epipole at infinity, e_w = 0 and v is a constant direction; for a camera moving towards the
board the epipole lies inside the image and displacements grow radially away from it.)

So instead of searching a square of shifts (which also lets real changes find spurious matches),
each pixel searches only a thin wedge along v(x), over [gamma_min, gamma_max] * |v(x)| as observed
on off-plane feature matches, plus a small disc for residual alignment error.

When the matches cluster on a few parts, the epipole's direction is well determined but its distance
is not, and gamma * |v| can extrapolate to absurd shifts far from the matches. So each pixel's range
is also bounded by the shifts actually observed (times parallax_extrapolation).
"""
import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

from roi.align import detect_features, ratio_matches
from roi.config import Config

log = logging.getLogger(__name__)

EPS = 1e-9


@dataclass(frozen=True)
class ParallaxModel:
    epipole: np.ndarray     # homogeneous unit 3-vector, full-resolution query pixel coordinates
    gamma_min: float        # signed displacement per unit |v(x)| (<= 0)
    gamma_max: float        # (>= 0)
    t_obs_min: float        # observed signed shifts along u(x) on the matches, full-res px (<= 0)
    t_obs_max: float        # (>= 0); bounds extrapolation of the gamma model away from the matches
    inliers: int
    candidates: int


@dataclass(frozen=True)
class BandField:
    """Per-pixel allowed shifts at the matching resolution.

    A shift s is allowed at pixel x if |s| <= iso_radius, or if it lies along the unit parallax
    direction u(x) within [t_lo(x), t_hi(x)] and within a perpendicular tolerance that widens
    with distance along the band (absorbs epipole error).
    """
    ux: np.ndarray
    uy: np.ndarray
    t_lo: np.ndarray        # <= 0
    t_hi: np.ndarray        # >= 0
    perp_tol: float
    angle_slack: float
    iso_radius: float

    def crop(self, rows: slice, cols: slice) -> "BandField":
        return BandField(self.ux[rows, cols], self.uy[rows, cols], self.t_lo[rows, cols], self.t_hi[rows, cols],
                         self.perp_tol, self.angle_slack, self.iso_radius)

    @property
    def radius(self) -> int:
        reach = float(max(-self.t_lo.min(initial=0.0), self.t_hi.max(initial=0.0)))
        return math.ceil(max(reach + self.perp_tol + self.angle_slack * reach, self.iso_radius))

    def allowed(self, dx: int, dy: int) -> np.ndarray:
        """Per-pixel mask: is shift (dx, dy) allowed?"""
        if dx * dx + dy * dy <= self.iso_radius ** 2:
            return np.ones(self.ux.shape, bool)
        proj = dx * self.ux + dy * self.uy
        perp = np.abs(dy * self.ux - dx * self.uy)
        has_direction = self.ux * self.ux + self.uy * self.uy > 0.5
        return (has_direction & (proj >= self.t_lo) & (proj <= self.t_hi)
                & (perp <= self.perp_tol + self.angle_slack * np.abs(proj)))

    def candidate_shifts(self, samples: int = 5, slack_px: float = 1.5) -> list[tuple[int, int]]:
        """Shifts that may be allowed somewhere in this field (a superset; refined per pixel later).

        The field is sampled on a grid; tolerances are inflated to cover what changes between samples.
        """
        rows = np.linspace(0, self.ux.shape[0] - 1, samples).round().astype(int)
        cols = np.linspace(0, self.ux.shape[1] - 1, samples).round().astype(int)
        grid = np.ix_(rows, cols)
        sux, suy = self.ux[grid].ravel(), self.uy[grid].ravel()
        lo = self.t_lo.min() - slack_px          # range varies smoothly; use the field's extremes
        hi = self.t_hi.max() + slack_px
        spread = _max_angle_gap(sux, suy)
        r = self.radius
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        dx, dy = dx.ravel()[:, None], dy.ravel()[:, None]
        proj = dx * sux + dy * suy
        perp = np.abs(dy * sux - dx * suy)
        tol = self.perp_tol + slack_px + (self.angle_slack + spread) * np.abs(proj)
        has_direction = sux * sux + suy * suy > 0.5
        in_band = (has_direction & (proj >= lo) & (proj <= hi) & (perp <= tol)).any(axis=1)
        in_disc = (dx * dx + dy * dy <= self.iso_radius ** 2).ravel()
        keep = in_band | in_disc
        return list(zip(dx.ravel()[keep].tolist(), dy.ravel()[keep].tolist()))


def _max_angle_gap(ux: np.ndarray, uy: np.ndarray) -> float:
    """tan of the largest angle between sampled directions and their mean (0 if uniform)."""
    valid = ux * ux + uy * uy > 0.5
    if not valid.any():
        return 0.0
    mean = np.array([ux[valid].mean(), uy[valid].mean()])
    norm = np.linalg.norm(mean)
    if norm < 0.5:   # directions spread over > 120 degrees: the epipole is inside the tile
        return 10.0
    cos = np.clip((ux[valid] * mean[0] + uy[valid] * mean[1]) / norm, -1, 1)
    return float(np.tan(np.arccos(cos.min())))


def parallax_vectors(epipole: np.ndarray, points: np.ndarray) -> np.ndarray:
    """v(x) = x * e_w - e_xy at full-res points (N, 2); displacement ~= gamma * v(x)."""
    return points * epipole[2] - epipole[:2]


def directions_at(epipole: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Unit parallax directions at full-res points (N, 2)."""
    v = parallax_vectors(epipole, points)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(norm > EPS, v / np.maximum(norm, EPS), 0.0)


def band_field(model: ParallaxModel, shape: tuple[int, int], scale: float, cfg: Config) -> BandField:
    """The model's allowed shifts for every pixel of an image of `shape` at `scale`."""
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    e = model.epipole
    vx, vy = cols / scale * e[2] - e[0], rows / scale * e[2] - e[1]
    mag = np.hypot(vx, vy)
    ok = mag > EPS
    safe = np.where(ok, mag, 1.0)
    margin, cap, k = cfg.parallax_margin_px * scale, cfg.parallax_max_px * scale, cfg.parallax_extrapolation
    # displacement in full-res px is gamma * |v|, bounded by the observed range; at matching resolution
    t_lo = np.maximum(model.gamma_min * mag, k * model.t_obs_min) * scale
    t_hi = np.minimum(model.gamma_max * mag, k * model.t_obs_max) * scale
    t_lo = np.clip(t_lo - margin, -cap, 0.0)
    t_hi = np.clip(t_hi + margin, 0.0, cap)
    return BandField(
        ux=np.where(ok, vx / safe, 0.0).astype(np.float32),
        uy=np.where(ok, vy / safe, 0.0).astype(np.float32),
        t_lo=t_lo.astype(np.float32), t_hi=t_hi.astype(np.float32),
        perp_tol=cfg.parallax_perp_tol, angle_slack=cfg.parallax_angle_slack, iso_radius=cfg.parallax_iso_radius,
    )


def _normalization(points: np.ndarray) -> np.ndarray:
    """Similarity transform centring points and scaling them to unit spread (Hartley)."""
    centre = points.mean(axis=0)
    spread = max(float(np.sqrt(((points - centre) ** 2).sum(axis=1).mean())), EPS)
    s = math.sqrt(2) / spread
    return np.array([[s, 0, -s * centre[0]], [0, s, -s * centre[1]], [0, 0, 1]])


def _sin_error(epipole_n: np.ndarray, pts_n: np.ndarray, res_dir: np.ndarray) -> np.ndarray:
    """|sin| of the angle between each residual and the line from the epipole (normalised coords)."""
    d = pts_n * epipole_n[2] - epipole_n[:2]
    d /= np.linalg.norm(d, axis=1, keepdims=True) + EPS
    return np.abs(d[:, 0] * res_dir[:, 1] - d[:, 1] * res_dir[:, 0])


def fit_epipole(points: np.ndarray, residuals: np.ndarray, cfg: Config,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
    """RANSAC + least squares fit of the point all residual lines pass through.

    points: (N, 2) query coords; residuals: (N, 2) warped-ref minus query displacement.
    Returns (homogeneous unit epipole in full-res coords, inlier mask), or None.
    """
    n = len(points)
    if n < cfg.parallax_min_inliers:
        return None
    t_norm = _normalization(points)
    pts_n = (np.c_[points, np.ones(n)] @ t_norm.T)[:, :2]
    tips_n = (np.c_[points + residuals, np.ones(n)] @ t_norm.T)[:, :2]
    lines = np.cross(np.c_[pts_n, np.ones(n)], np.c_[tips_n, np.ones(n)])
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True) + EPS
    res_dir = residuals / (np.linalg.norm(residuals, axis=1, keepdims=True) + EPS)
    max_sin = math.sin(math.radians(cfg.parallax_angle_tol_deg))

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, bool)
    for _ in range(cfg.parallax_ransac_iters):
        i, j = rng.choice(n, 2, replace=False)
        candidate = np.cross(lines[i], lines[j])
        norm = np.linalg.norm(candidate)
        if norm < EPS:
            continue
        inliers = _sin_error(candidate / norm, pts_n, res_dir) < max_sin
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers.sum() < 2:
        return None

    # least-squares refinement on the inliers, then one re-selection
    for _ in range(2):
        _, _, vt = np.linalg.svd(lines[best_inliers])
        epipole_n = vt[-1]
        best_inliers = _sin_error(epipole_n, pts_n, res_dir) < max_sin
        if best_inliers.sum() < 2:
            return None
    epipole = np.linalg.inv(t_norm) @ epipole_n
    return epipole / np.linalg.norm(epipole), best_inliers


def model_from_matches(points: np.ndarray, residuals: np.ndarray, cfg: Config) -> ParallaxModel | None:
    """Fit the parallax model from off-plane matches; None if the evidence is weak or inconsistent."""
    fit = fit_epipole(points, residuals, cfg)
    if fit is None:
        return None
    epipole, inliers = fit
    n_in, n = int(inliers.sum()), len(points)
    if n_in < cfg.parallax_min_inliers or n_in < cfg.parallax_min_inlier_ratio * n:
        log.info("parallax model rejected: %d/%d consistent matches", n_in, n)
        return None
    v = parallax_vectors(epipole, points[inliers])
    norm_sq = np.maximum((v * v).sum(axis=1), EPS)
    projected = (residuals[inliers] * v).sum(axis=1)
    gamma, shift = projected / norm_sq, projected / np.sqrt(norm_sq)
    p = cfg.parallax_range_percentile
    return ParallaxModel(epipole=epipole,
                         gamma_min=min(float(np.percentile(gamma, p)), 0.0),
                         gamma_max=max(float(np.percentile(gamma, 100 - p)), 0.0),
                         t_obs_min=min(float(np.percentile(shift, p)), 0.0),
                         t_obs_max=max(float(np.percentile(shift, 100 - p)), 0.0),
                         inliers=n_in, candidates=n)


def off_plane_matches(query: np.ndarray, warped_ref: np.ndarray, compare: np.ndarray,
                      cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Mutual ratio-test SIFT matches between query and warped reference that the plane doesn't explain.

    Returns (query points, residuals = warped-ref point - query point), full-resolution coords.
    """
    gray_q = cv2.cvtColor(query, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(warped_ref, cv2.COLOR_BGR2GRAY)
    pts_q, des_q, s_q = detect_features(gray_q, cfg)
    pts_r, des_r, s_r = detect_features(gray_r, cfg)
    empty = np.zeros((0, 2), np.float32)
    if des_q is None or des_r is None or len(pts_q) < 2 or len(pts_r) < 2:
        return empty, empty

    forward = {m.queryIdx: m.trainIdx for m in ratio_matches(des_q, des_r, cfg.parallax_ratio)}
    backward = {m.queryIdx: m.trainIdx for m in ratio_matches(des_r, des_q, cfg.parallax_ratio)}
    mutual = [(qi, ri) for qi, ri in forward.items() if backward.get(ri) == qi]
    if not mutual:
        return empty, empty
    q_idx, r_idx = np.array(mutual).T
    xq = pts_q[q_idx] / s_q
    xr = pts_r[r_idx] / s_r
    res = xr - xq
    mag = np.linalg.norm(res, axis=1)
    rows = np.clip(xq[:, 1].astype(int), 0, compare.shape[0] - 1)
    cols = np.clip(xq[:, 0].astype(int), 0, compare.shape[1] - 1)
    keep = (mag >= cfg.parallax_min_residual_px) & (mag <= cfg.parallax_max_residual_px) & compare[rows, cols]
    return xq[keep], res[keep]


def estimate_parallax(query: np.ndarray, warped_ref: np.ndarray, compare: np.ndarray,
                      cfg: Config) -> ParallaxModel | None:
    points, residuals = off_plane_matches(query, warped_ref, compare, cfg)
    return model_from_matches(points, residuals, cfg)


def describe_parallax(model: ParallaxModel | None, shape: tuple[int, int]) -> str:
    """One-line summary: epipole and the displacement range at the image centre and corners."""
    if model is None:
        return "none (square search)"
    e = model.epipole
    where = "at infinity" if abs(e[2]) < 1e-6 * np.linalg.norm(e[:2]) else f"({e[0] / e[2]:.0f},{e[1] / e[2]:.0f})"
    h, w = shape[:2]
    probes = np.array([[w / 2, h / 2], [0, 0], [w, 0], [0, h], [w, h]], float)
    mags = np.linalg.norm(parallax_vectors(e, probes), axis=1)
    lo = max(model.gamma_min * mags[0], model.t_obs_min)
    hi = min(model.gamma_max * mags[0], model.t_obs_max)
    return (f"epipole {where}, shift [{lo:.0f},{hi:.0f}] px at centre "
            f"(observed [{model.t_obs_min:.0f},{model.t_obs_max:.0f}]), {model.inliers}/{model.candidates} matches")
