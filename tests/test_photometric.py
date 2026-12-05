import numpy as np
import pytest

from roi.photometric import colour_match, correct_gradient, match_histograms, white_balance


def _scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.empty((200, 300, 3), np.float32)
    img[:] = (60, 130, 50)                         # green board
    img[40:90, 50:150] = (35, 35, 38)              # dark chip
    img[120:160, 180:260] = (40, 120, 200)         # orange part
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_histogram_matching_undoes_cast_contrast_and_gamma():
    # Arrange
    ref = _scene()
    x = ref.astype(np.float32) / 255
    query = np.clip((x ** 1.3) * np.float32([0.7, 1.1, 1.4]) * 255 + 20, 0, 255).astype(np.uint8)
    region = np.ones(ref.shape[:2], bool)

    # Act
    matched = match_histograms(query, ref, region)

    # Assert
    before = np.abs(query.astype(float) - ref).mean()
    after = np.abs(matched.astype(float) - ref).mean()
    assert after < 0.15 * before and after < 4.0


def test_statistics_ignore_pixels_outside_region():
    ref = _scene()
    query = ref.copy()
    query[:, :60] = 128                            # an occluder that only the query has
    region = np.ones(ref.shape[:2], bool)
    region[:, :60] = False

    matched = match_histograms(query, ref, region)

    assert np.abs(matched[:, 60:].astype(float) - ref[:, 60:]).mean() < 1.0


def test_gradient_correction_removes_smooth_brightness_ramp():
    ref = _scene()
    ramp = np.linspace(0.6, 1.4, ref.shape[1], dtype=np.float32)[None, :, None]
    query = np.clip(ref * ramp, 0, 255).astype(np.uint8)
    region = np.ones(ref.shape[:2], bool)

    corrected = correct_gradient(query, ref, region, sigma=40)

    assert np.abs(corrected.astype(float) - ref).mean() < 0.35 * np.abs(query.astype(float) - ref).mean()


def test_colour_match_modes():
    ref = _scene()
    region = np.ones(ref.shape[:2], bool)
    assert colour_match(ref, ref, region, "none", 50) is ref
    with pytest.raises(ValueError):
        colour_match(ref, ref, region, "auto", 50)


def test_white_balance_removes_warm_cast_using_bright_neutral_patches():
    ref = _scene()
    ref[10:30, 10:60] = (220, 220, 220)            # white label (neutral)
    warm = np.clip(ref * np.float32([0.7, 0.95, 1.1]), 0, 255).astype(np.uint8)
    region = np.ones(ref.shape[:2], bool)

    balanced = white_balance(warm, region)

    label = balanced[12:28, 12:58].reshape(-1, 3).mean(axis=0)
    assert np.ptp(label) < 6                        # label is grey again
    board = balanced[100:110, 20:40].reshape(-1, 3).mean(axis=0)
    assert board[1] > board[0] and board[1] > board[2]   # board still green
