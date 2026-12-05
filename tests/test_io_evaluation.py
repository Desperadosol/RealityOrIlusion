import json

import numpy as np
import pytest

from roi.debug import make_panel
from roi.evaluation import format_report, load_gt, score_pair, summarize
from roi.io import DataError, load_manifest, read_color, read_mask, write_json, write_mask


def _write_gt(tmp_path, pair_id: str, change: np.ndarray, valid: np.ndarray, has_change: bool) -> dict:
    write_mask(tmp_path / pair_id / "change_mask.png", change)
    write_mask(tmp_path / pair_id / "valid_mask.png", valid)
    return {"id": pair_id, "change_mask": f"{pair_id}/change_mask.png", "valid_mask": f"{pair_id}/valid_mask.png",
            "has_change": has_change, "category": "physical_change" if has_change else "apparent_change"}


def test_mask_round_trip_preserves_binary_values(tmp_path):
    mask = np.zeros((20, 30), bool)
    mask[5:10, 3:9] = True

    write_mask(tmp_path / "m.png", mask)

    assert np.array_equal(read_mask(tmp_path / "m.png"), mask)


def test_manifest_validation_and_missing_files(tmp_path):
    write_json(tmp_path / "ok.json", [{"id": "a"}])
    (tmp_path / "bad.json").write_text(json.dumps({"id": "a"}))

    assert load_manifest(tmp_path / "ok.json") == [{"id": "a"}]
    with pytest.raises(DataError):
        load_manifest(tmp_path / "bad.json")
    with pytest.raises(DataError):
        load_manifest(tmp_path / "missing.json")
    with pytest.raises(DataError):
        read_color(tmp_path / "missing.jpg")
    with pytest.raises(DataError):
        read_mask(tmp_path / "missing.png")


def test_evaluation_scores_and_formats_report(tmp_path):
    # Arrange: one changed pair predicted half right, one unchanged pair predicted clean
    change = np.zeros((40, 40), bool)
    change[10:20, 10:20] = True
    valid = np.ones((40, 40), bool)
    e1 = _write_gt(tmp_path, "p1", change, valid, True)
    e2 = _write_gt(tmp_path, "p2", np.zeros_like(change), valid, False)
    pred = np.zeros_like(change)
    pred[10:20, 10:15] = True

    # Act
    results = [
        score_pair(e1, load_gt(e1, tmp_path), pred, valid, True),
        score_pair(e2, load_gt(e2, tmp_path), np.zeros_like(change), valid, False),
    ]
    report = summarize(results)
    text = format_report(report)

    # Assert
    assert report.micro.tp == 50 and report.micro.fn == 50 and report.micro.fp == 0
    assert report.image.accuracy == 1.0
    assert report.macro_f1 == pytest.approx(2 / 3)
    assert "physical_change" in text and "has_change acc 1.000" in text


def test_debug_panel_has_expected_width():
    img = np.zeros((100, 160, 3), np.uint8)
    mask = np.zeros((100, 160), bool)

    panel = make_panel(img, img, np.zeros((100, 160), np.float32), mask, ~mask, mask, "t")

    assert panel.shape[1] == 2048 and panel.ndim == 3
