"""Plane + parallax geometry: epipole fitting and the direction-constrained search band."""
import numpy as np
import pytest

from roi.config import Config
from roi.parallax import (
    BandField,
    ParallaxModel,
    band_field,
    directions_at,
    fit_epipole,
    model_from_matches,
    parallax_vectors,
)

W, H = 2048, 1408


def _synthetic_matches(epipole_xy: np.ndarray | None, direction: np.ndarray | None, n: int = 300,
                       outlier_frac: float = 0.3, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points with residuals along lines through an epipole (or a fixed direction), plus outliers."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform([0, 0], [W, H], (n, 2))
    if epipole_xy is not None:
        u = pts - epipole_xy
    else:
        u = np.tile(direction, (n, 1))
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    # like off_plane_matches: residuals under a few px are treated as on-plane and never fitted
    t = rng.uniform(5, 50, n) * rng.choice([-1, 1], n, p=[0.35, 0.65])
    res = u * t[:, None] + rng.normal(0, 0.5, (n, 2))
    n_out = int(outlier_frac * n)
    angles = rng.uniform(0, 2 * np.pi, n_out)
    res[:n_out] = np.c_[np.cos(angles), np.sin(angles)] * rng.uniform(5, 60, n_out)[:, None]
    return pts, res, t


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between lines (sign-insensitive), degrees."""
    cos = np.abs((a * b).sum(axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, 0, 1)))


@pytest.mark.parametrize("epipole_xy, direction", [
    (np.array([300.0, 2600.0]), None),          # finite epipole below the image
    (np.array([1100.0, 700.0]), None),          # epipole inside the image
    (None, np.array([0.95, 0.31])),             # camera translation parallel to the image plane
])
def test_fit_epipole_recovers_parallax_directions(epipole_xy, direction):
    # Arrange
    pts, res, _ = _synthetic_matches(epipole_xy, direction)
    probe = np.random.default_rng(1).uniform([0, 0], [W, H], (200, 2))
    true_dirs = probe - epipole_xy if epipole_xy is not None else np.tile(direction, (200, 1))

    # Act
    fit = fit_epipole(pts, res, Config())

    # Assert
    assert fit is not None
    epipole, inliers = fit
    assert inliers[90:].mean() > 0.95            # clean matches kept
    assert inliers[:90].mean() < 0.3             # most random outliers rejected
    # direction is ill-defined right at a finite epipole
    far = np.linalg.norm(true_dirs, axis=1) > 150 if epipole_xy is not None else np.ones(200, bool)
    assert np.percentile(_angle_deg(directions_at(epipole, probe)[far], true_dirs[far]), 95) < 3.0


def test_model_gamma_range_covers_displacements():
    # Arrange: true plane + parallax displacements gamma * v(x) for a finite epipole
    rng = np.random.default_rng(2)
    epipole = np.array([300.0, 2600.0, 1.0]) / np.linalg.norm([300.0, 2600.0, 1.0])
    pts = rng.uniform([0, 0], [W, H], (300, 2))
    gamma = rng.uniform(-0.004, 0.01, 300) / epipole[2]
    gamma = np.where(np.abs(gamma) * np.linalg.norm(parallax_vectors(epipole, pts), axis=1) < 5, 0.01 / epipole[2], gamma)
    res = gamma[:, None] * parallax_vectors(epipole, pts)

    # Act
    model = model_from_matches(pts, res, Config())

    # Assert: predicted per-point range covers 90%+ of the true displacements
    assert model is not None
    v = parallax_vectors(model.epipole, pts)
    t = (res * v).sum(axis=1) / np.linalg.norm(v, axis=1)
    lo = model.gamma_min * np.linalg.norm(v, axis=1)
    hi = model.gamma_max * np.linalg.norm(v, axis=1)
    assert np.mean((t >= lo - 1) & (t <= hi + 1)) > 0.9


def test_band_range_grows_with_distance_from_finite_epipole():
    # epipole inside the image (camera moved towards the board): shifts grow radially
    e = np.array([1000.0, 700.0, 1.0])
    model = ParallaxModel(epipole=e / np.linalg.norm(e), gamma_min=0.0, gamma_max=0.05 * np.linalg.norm(e),
                          t_obs_min=0.0, t_obs_max=1000.0, inliers=50, candidates=60)
    cfg = Config(parallax_margin_px=0.0, parallax_max_px=500.0)

    field = band_field(model, (H, W), scale=1.0, cfg=cfg)

    near, far = field.t_hi[700, 1100], field.t_hi[700, 1900]     # 100 px vs 900 px from the epipole
    assert near == pytest.approx(5.0, rel=0.02) and far == pytest.approx(45.0, rel=0.02)
    assert abs(field.ux[700, 1900] - 1.0) < 1e-5                  # pointing away from the epipole


def test_model_rejects_inconsistent_residuals():
    rng = np.random.default_rng(3)
    pts = rng.uniform([0, 0], [W, H], (200, 2))
    angles = rng.uniform(0, 2 * np.pi, 200)
    res = np.c_[np.cos(angles), np.sin(angles)] * rng.uniform(5, 60, 200)[:, None]

    assert model_from_matches(pts, res, Config()) is None


def test_model_rejects_too_few_off_plane_matches():
    pts, res, _ = _synthetic_matches(np.array([300.0, 2600.0]), None, n=12, outlier_frac=0.0)

    assert model_from_matches(pts, res, Config()) is None


def test_band_range_never_exceeds_observed_shifts_times_extrapolation():
    # an ill-conditioned (too close) epipole would extrapolate to huge shifts far from the matches
    e = np.array([300.0, 600.0, 1.0])
    model = ParallaxModel(epipole=e / np.linalg.norm(e), gamma_min=-0.2 * np.linalg.norm(e), gamma_max=0.0,
                          t_obs_min=-55.0, t_obs_max=0.0, inliers=21, candidates=34)
    cfg = Config(parallax_margin_px=0.0, parallax_extrapolation=1.25, parallax_max_px=500.0)

    field = band_field(model, (H, W), scale=1.0, cfg=cfg)

    assert field.t_lo.min() == pytest.approx(-55.0 * 1.25)
    assert field.t_hi.max() == 0.0
    assert field.t_lo[600, 320] > -10.0       # still small right next to the epipole


def _constant_field(shape: tuple[int, int], u: tuple[float, float], t_lo: float, t_hi: float,
                    perp_tol: float = 1.5, angle_slack: float = 0.05, iso: float = 2.0) -> BandField:
    return BandField(np.full(shape, u[0], np.float32), np.full(shape, u[1], np.float32),
                     np.full(shape, t_lo, np.float32), np.full(shape, t_hi, np.float32), perp_tol, angle_slack, iso)


def test_band_allows_shifts_along_direction_only():
    field = _constant_field((1, 1), (1.0, 0.0), t_lo=-5.0, t_hi=20.0)   # parallax along +x

    def ok(dx: int, dy: int) -> bool:
        return bool(field.allowed(dx, dy)[0, 0])

    assert ok(18, 0) and ok(18, 1)          # along the band
    assert ok(-4, 0)                        # small negative side
    assert not ok(-12, 0)                   # beyond t_lo
    assert not ok(25, 0)                    # beyond t_hi
    assert not ok(10, 6)                    # off the line
    assert ok(1, 1) and ok(0, -2)           # isotropic tolerance for alignment error
    assert not ok(0, 5)                     # perpendicular shifts are not parallax


def test_candidate_shifts_are_superset_of_allowed_pixels():
    e = np.array([300.0, 2600.0, 1.0])
    model = ParallaxModel(epipole=e / np.linalg.norm(e), gamma_min=-0.004 * np.linalg.norm(e),
                          gamma_max=0.01 * np.linalg.norm(e), t_obs_min=-30.0, t_obs_max=60.0,
                          inliers=50, candidates=60)
    tile = band_field(model, (H // 2, W // 2), scale=0.5, cfg=Config()).crop(slice(200, 264), slice(250, 314))

    candidates = set(tile.candidate_shifts())

    r = tile.radius
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if tile.allowed(dx, dy).any():
                assert (dx, dy) in candidates
    assert len(candidates) < (2 * r + 1) ** 2 / 4   # far smaller than the square search


def test_band_field_directions_are_unit_and_radial():
    e = np.array([1000.0, 2000.0, 1.0])
    model = ParallaxModel(epipole=e / np.linalg.norm(e), gamma_min=0.0, gamma_max=0.01, t_obs_min=0.0, t_obs_max=50.0,
                          inliers=50, candidates=60)

    field = band_field(model, (100, 200), scale=0.5, cfg=Config())

    assert np.allclose(np.hypot(field.ux, field.uy), 1.0, atol=1e-5)
    # pixel (row 50, col 100) at scale 0.5 is full-res (200, 100): direction away from (1000, 2000)
    d = np.array([200.0 - 1000.0, 100.0 - 2000.0])
    d /= np.linalg.norm(d)
    assert abs(field.ux[50, 100] * d[0] + field.uy[50, 100] * d[1] - 1.0) < 1e-3
