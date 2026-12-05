import numpy as np
import pytest

from roi.metrics import image_level, mask_iou, pixel_counts


def test_pixel_counts_ignore_pixels_outside_valid_mask():
    # Arrange
    gt = np.zeros((4, 4), bool); gt[0, :2] = True
    pred = np.zeros((4, 4), bool); pred[0, 1:3] = True; pred[3, 3] = True
    valid = np.ones((4, 4), bool); valid[3, 3] = False

    # Act
    c = pixel_counts(pred, gt, valid)

    # Assert
    assert (c.tp, c.fp, c.fn, c.evaluated) == (1, 1, 1, 15)
    assert c.f1 == pytest.approx(0.5)
    assert c.iou == pytest.approx(1 / 3)


def test_empty_prediction_on_empty_gt_scores_perfectly():
    z = np.zeros((3, 3), bool)
    c = pixel_counts(z, z, ~z)
    assert c.f1 == 1.0 and c.iou == 1.0 and c.fp_rate == 0.0


def test_pixel_counts_reject_shape_mismatch():
    with pytest.raises(ValueError):
        pixel_counts(np.zeros((2, 2), bool), np.zeros((3, 3), bool), np.ones((2, 2), bool))


def test_counts_add_for_micro_average():
    a = pixel_counts(np.eye(2, dtype=bool), np.eye(2, dtype=bool), np.ones((2, 2), bool))
    total = a + a
    assert (total.tp, total.evaluated) == (4, 8)


def test_mask_iou_and_image_level():
    a = np.array([True, True, False]); b = np.array([True, False, False])
    assert mask_iou(a, b) == pytest.approx(0.5)
    lvl = image_level([True, False, True, False], [True, True, False, False])
    assert (lvl.accuracy, lvl.precision, lvl.recall) == (0.5, 0.5, 0.5)
