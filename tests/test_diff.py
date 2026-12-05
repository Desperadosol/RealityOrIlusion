"""The parallax-constrained search must agree with the square search and do what it is for."""
import math
from dataclasses import replace

import numpy as np

from roi.config import Config
from roi.diff import best_match_dissimilarity, combine_directions, constrained_dissimilarity, patch_stats
from roi.parallax import BandField


def _field(shape: tuple[int, int], u: tuple[float, float], t_lo: float, t_hi: float, perp_tol: float,
           angle_slack: float, iso: float) -> BandField:
    return BandField(np.full(shape, u[0], np.float32), np.full(shape, u[1], np.float32),
                     np.full(shape, t_lo, np.float32), np.full(shape, t_hi, np.float32), perp_tol, angle_slack, iso)


def _textured(shape: tuple[int, int], seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lum = rng.normal(0, 1, shape).astype(np.float32)
    ab = rng.normal(0, 0.3, shape + (2,)).astype(np.float32)
    return lum, ab


def test_constrained_search_with_square_band_equals_square_search():
    # Arrange: a disc of radius 2*sqrt(2) contains exactly the +/-2 square of integer shifts;
    # tiles smaller than the image exercise tile borders
    cfg = Config(search_radius=2, ncc_window=7, parallax_tile=16)
    q_lum, q_ab = _textured((50, 70), 0)
    r_lum, r_ab = _textured((50, 70), 1)
    stats = patch_stats(q_lum, r_lum, q_ab, r_ab, cfg.ncc_window)
    field = _field(q_lum.shape, (1.0, 0.0), 0.0, 0.0, 0.0, 0.0, 2 * math.sqrt(2) + 1e-6)

    # Act
    fwd_sq, rev_sq = best_match_dissimilarity(stats, cfg)
    fwd_c, rev_c = constrained_dissimilarity(stats, field, cfg)

    # Assert: identical, except that the square search's reverse pass replicates scores across the
    # image border (fabricating comparisons there); the tiled search never does, so it may only be
    # higher within `radius` px of the border
    np.testing.assert_allclose(fwd_c, fwd_sq, rtol=1e-5, atol=1e-5)
    inner = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(rev_c[inner], rev_sq[inner], rtol=1e-5, atol=1e-5)
    assert np.all(rev_c >= rev_sq - 1e-5)


def _scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference/query luminance: a 'tall part' shifted by 12 px along +x, and a removed 'chip'."""
    rng = np.random.default_rng(5)
    base = rng.normal(0, 0.2, (120, 200)).astype(np.float32)
    part = rng.normal(0, 1, (24, 24)).astype(np.float32) + 2.0
    chip = rng.normal(0, 1, (20, 20)).astype(np.float32) - 2.0
    ref, query = base.copy(), base.copy()
    ref[40:64, 52:76] = part            # parallax: same part, 12 px further along +x in the reference
    query[40:64, 40:64] = part
    query[40:60, 140:160] = chip        # physical change: chip only in the query
    ab = np.zeros(base.shape + (2,), np.float32)
    return query, ref, ab, ab.copy()


def test_band_along_parallax_explains_tall_part_but_not_added_chip():
    # Arrange
    cfg = replace(Config(), ncc_window=9, search_radius=3, parallax_tile=64, direction_combine="max")
    q, r, q_ab, r_ab = _scene()
    stats = patch_stats(q, r, q_ab, r_ab, cfg.ncc_window)
    field = _field(q.shape, (1.0, 0.0), -2.0, 14.0, 1.0, 0.05, 3.0)

    # Act
    square = combine_directions(*best_match_dissimilarity(stats, cfg), cfg)
    constrained = combine_directions(*constrained_dissimilarity(stats, field, cfg), cfg)

    # Assert
    part, chip = (slice(44, 60), slice(44, 60)), (slice(44, 56), slice(144, 156))
    assert square[part].mean() > 0.3                    # a small square search can't reach 12 px
    assert constrained[part].mean() < 0.1               # the band along the motion explains it
    assert constrained[chip].mean() > 0.5               # the added chip stays a change
    assert constrained[chip].mean() > 0.9 * square[chip].mean()


def test_min_combination_lets_long_search_explain_away_added_chip():
    """Why the default is 'max': with 'min', bare board around an added part matches the reference's bare
    board at long range, so the change disappears."""
    cfg = replace(Config(), ncc_window=9, parallax_tile=64)
    q, r, q_ab, r_ab = _scene()
    stats = patch_stats(q, r, q_ab, r_ab, cfg.ncc_window)
    field = _field(q.shape, (1.0, 0.0), -2.0, 14.0, 1.0, 0.05, 3.0)
    fwd, rev = constrained_dissimilarity(stats, field, cfg)

    chip = (slice(44, 56), slice(144, 156))
    as_min = combine_directions(fwd, rev, replace(cfg, direction_combine="min"))
    as_max = combine_directions(fwd, rev, replace(cfg, direction_combine="max"))
    assert as_min[chip].mean() < 0.5 * as_max[chip].mean()


def test_band_perpendicular_to_motion_does_not_explain_tall_part():
    cfg = replace(Config(), ncc_window=9, parallax_tile=64, direction_combine="max")
    q, r, q_ab, r_ab = _scene()
    stats = patch_stats(q, r, q_ab, r_ab, cfg.ncc_window)
    field = _field(q.shape, (0.0, 1.0), -2.0, 14.0, 1.0, 0.05, 3.0)   # wrong direction: +y

    score = combine_directions(*constrained_dissimilarity(stats, field, cfg), cfg)

    assert score[44:60, 44:60].mean() > 0.3
