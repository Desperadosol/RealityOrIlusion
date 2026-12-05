"""Synthetic tests for the parts that can silently break scoring."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from roi.align import align, support_mask, warp_to_query
from roi.config import Config
from roi.pipeline import process_pair
from roi.postprocess import _board_diff, binarize
from roi.validity import black_fill_mask, flat_occlusion_mask

H, W = 480, 640


@pytest.fixture(scope="module")
def board() -> np.ndarray:
    """Textured green 'PCB' with dark 'chips' so that features and colour cues exist."""
    rng = np.random.default_rng(0)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (60, 130, 40)  # BGR green substrate
    noise = rng.integers(0, 40, (H, W), dtype=np.uint8)
    img = cv2.add(img, cv2.merge([noise, noise, noise]))
    for _ in range(60):
        x, y = int(rng.integers(10, W - 60)), int(rng.integers(10, H - 40))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 50)), y + int(rng.integers(12, 30))),
                      tuple(int(v) for v in rng.integers(0, 60, 3)), -1)
        cv2.circle(img, (int(rng.integers(0, W)), int(rng.integers(0, H))), 3, (200, 200, 200), -1)
    return img


def _homography() -> np.ndarray:
    return np.array([[0.98, 0.04, 12.0], [-0.03, 0.99, -8.0], [1e-5, -2e-5, 1.0]])


def test_align_recovers_synthetic_homography(board):
    # Arrange
    h_true = _homography()
    query = cv2.warpPerspective(board, h_true, (W, H))
    cfg = Config(match_max_side=640, ecc_max_side=640, ref_pool_k=0)

    # Act
    result = align(board, query, ~black_fill_mask(query, cfg), cfg)

    # Assert: corners land within 1.5 px of where the true homography puts them
    corners = np.float32([[50, 50], [W - 50, 50], [W - 50, H - 50], [50, H - 50]]).reshape(-1, 1, 2)
    err = np.abs(cv2.perspectiveTransform(corners, result.homography) - cv2.perspectiveTransform(corners, h_true))
    assert result.inliers >= Config().min_inliers
    assert err.max() < 1.5


def test_support_mask_matches_warped_image_extent(board):
    h = _homography()
    support = support_mask(board.shape, h, board.shape)
    warped = warp_to_query(board, h, board.shape)
    assert support.dtype == bool and support.shape == (H, W)
    assert not support[0, -1]  # corner the warp leaves empty
    assert warped[support].mean() > 30


def test_flat_occlusion_detects_grey_box_but_not_texture(board):
    query = board.copy()
    cv2.rectangle(query, (300, 150), (460, 300), (128, 128, 128), -1)

    occl = flat_occlusion_mask(query, Config())

    assert occl[225, 380]          # inside the grey box
    assert not occl[60, 60]        # textured board
    assert occl.mean() < 0.15


def test_binarize_keeps_compact_blob_and_drops_thin_strip():
    # Arrange: one 80x80 blob and one 300x14 strip of high score on a flat board
    score = np.zeros((600, 800), np.float32)
    score[100:180, 100:180] = 1.5
    score[400:414, 200:500] = 1.5
    valid = np.ones_like(score, bool)
    board_q = np.ones_like(valid)
    board_r = board_q.copy()
    board_r[100:180, 100:180] = False   # the blob is a component in one image only

    # Act
    decision = binarize(score, valid, board_q, board_r, Config())

    # Assert
    assert decision.has_change
    assert decision.mask[140, 140]
    assert not decision.mask[407, 350]


def test_binarize_rejects_blob_with_same_appearance_in_both_images():
    score = np.zeros((600, 800), np.float32)
    score[100:180, 100:180] = 1.5
    valid = np.ones_like(score, bool)
    board = np.ones_like(valid)

    decision = binarize(score, valid, board, board, Config())

    assert not decision.has_change and not decision.mask.any()


def test_process_pair_output_contract(board):
    query = cv2.warpPerspective(board, _homography(), (W, H))
    cfg = Config(match_max_side=640, ecc_max_side=640, ref_pool_k=0)

    pred = process_pair(board, query, cfg)

    for mask in (pred.change_mask, pred.valid_mask):
        assert mask.shape == (H, W) and mask.dtype == bool
    assert isinstance(pred.has_change, bool)
    assert pred.valid_mask.mean() > 0.5



def test_board_diff_on_eroded_core_ignores_board_rim():
    # a 60x60 chip in the query only, inside a blob that also covers a 10 px rim of board in both images
    comp = np.ones((80, 80), bool)
    board_q = np.ones((80, 80), bool)
    board_q[10:70, 10:70] = False
    board_r = np.ones((80, 80), bool)

    whole = _board_diff(board_q, board_r, comp, (0, 0, 80, 80))
    core = _board_diff(board_q, board_r, comp, (0, 0, 80, 80), erode_px=10)

    assert whole == pytest.approx(3600 / 6400)
    assert core == pytest.approx(1.0)


def test_view_scale_of_zoomed_out_homography():
    from roi.align import view_scale
    h = np.array([[0.5, 0, 100], [0, 0.5, 50], [0, 0, 1.0]])

    assert view_scale(h, (300.0, 200.0)) == pytest.approx(0.5)
    assert view_scale(np.eye(3), (10.0, 10.0)) == pytest.approx(1.0)


def test_scaled_sizes_only_when_enabled_and_scale_differs():
    from roi.pipeline import scaled_sizes
    cfg = Config(scale_aware_sizes=True)

    assert scaled_sizes(cfg, 1.03) is cfg
    off = Config(scale_aware_sizes=False)
    assert scaled_sizes(off, 0.6) == off
    small = scaled_sizes(cfg, 0.5)
    assert small.min_component_area == round(cfg.min_component_area * 0.25)
    assert small.open_px == round(cfg.open_px * 0.5)


def test_implausible_homographies_are_rejected():
    from roi.align import is_plausible
    cfg = Config()
    shape = (1408, 2048)

    assert is_plausible(np.eye(3), shape, cfg)
    assert is_plausible(np.array([[0.65, 0.05, 300], [-0.05, 0.65, 200], [0, 0, 1.0]]), shape, cfg)  # zoomed out
    assert not is_plausible(np.array([[1, 0, 1500], [0, 1, 0], [0, 0, 1.0]]), shape, cfg)          # huge shift
    assert not is_plausible(np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1.0]]), shape, cfg)         # collapses


def test_sum_rule_counts_several_small_blobs():
    score = np.zeros((600, 800), np.float32)
    for x0 in (100, 300, 500):
        score[100:160, x0:x0 + 60] = 1.5
    valid = np.ones_like(score, bool)
    board_q = np.ones_like(valid)
    board_r = board_q.copy()
    for x0 in (100, 300, 500):
        board_r[100:160, x0:x0 + 60] = False
    cfg = Config(min_component_area=1500, has_change_min_score=6000.0)

    by_max = binarize(score, valid, board_q, board_r, cfg)
    by_sum = binarize(score, valid, board_q, board_r, replace(cfg, has_change_rule="sum"))

    assert by_max.components == by_sum.components == 3
    assert not by_max.has_change and by_sum.has_change


def test_extra_reference_lowers_score_only_where_it_can_explain(board):
    # Arrange: a query with an 'added component' that the provided reference lacks
    from roi.pipeline import ExtraRef, compute_score, prepare_pair
    cfg = Config(match_max_side=640, ecc_max_side=640, ref_pool_k=0, use_parallax=False)
    query = board.copy()
    cv2.rectangle(query, (300, 200), (360, 250), (20, 20, 20), -1)
    prep = prepare_pair(board, query, cfg)
    explains = np.zeros(query.shape[:2], bool)
    explains[:, : query.shape[1] // 2] = True        # extra reference covers only the left half
    extra = ExtraRef("same.jpg", 1.0, query.copy(), explains & prep.compare, None)

    # Act
    alone = compute_score(prep, cfg)
    combined = compute_score(replace(prep, extra_refs=(extra,)), cfg)

    # Assert: left half explained (score drops to ~0), right half untouched
    left, right = (slice(None), slice(0, 300)), (slice(None), slice(340, None))
    assert combined[left].max() < 0.05 * max(alone[left].max(), 1e-6) + 0.05
    assert np.array_equal(combined[right], alone[right])
