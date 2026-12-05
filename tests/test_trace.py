"""The demo trace must run the same pipeline as predict.py and describe every stage."""
import base64

import cv2
import numpy as np
import pytest

from roi.config import Config
from roi.pipeline import process_pair
from roi.trace import normalise_size, run_trace

H, W = 480, 640
CFG = Config(match_max_side=640, ecc_max_side=640, ref_pool_k=0)


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    board = np.zeros((H, W, 3), np.uint8)
    board[:] = (60, 130, 40)
    noise = rng.integers(0, 40, (H, W), dtype=np.uint8)
    board = cv2.add(board, cv2.merge([noise, noise, noise]))
    for _ in range(60):
        x, y = int(rng.integers(10, W - 60)), int(rng.integers(10, H - 40))
        cv2.rectangle(board, (x, y), (x + int(rng.integers(20, 50)), y + int(rng.integers(12, 30))),
                      tuple(int(v) for v in rng.integers(0, 60, 3)), -1)
    h = np.array([[0.99, 0.02, 8.0], [-0.02, 0.99, -5.0], [0, 0, 1.0]])
    query = cv2.warpPerspective(board, h, (W, H))
    cv2.rectangle(query, (300, 200), (370, 260), (25, 25, 25), -1)       # an added 'chip'
    truth = np.zeros((H, W), bool)
    truth[200:261, 300:371] = True
    return board, query, truth


def test_trace_emits_all_stages_in_order_and_matches_predict(pair):
    # Arrange
    ref, query, truth = pair
    steps = []

    # Act
    verdict = run_trace(ref, query, CFG, steps.append, truth=(truth, np.ones_like(truth)))
    expected = process_pair(ref, query, CFG)

    # Assert
    assert [s.key for s in steps] == ["inputs", "align", "valid", "colour", "parallax", "refs", "score", "blobs",
                                      "verdict"]
    assert verdict.extra["has_change"] == expected.has_change
    blobs = steps[-2]
    assert verdict.extra["regions"] == sum(row[-1] == "kept" for row in blobs.table["rows"])
    mask_png = base64.b64decode(verdict.extra["mask_png"].split(",", 1)[1])
    mask = cv2.imdecode(np.frombuffer(mask_png, np.uint8), cv2.IMREAD_GRAYSCALE) > 127
    assert np.array_equal(mask, expected.change_mask)
    assert "correct" in verdict.extra


def test_steps_are_json_ready_with_valid_images(pair):
    ref, query, _ = pair
    steps = []
    run_trace(ref, query, CFG, steps.append)

    for step in steps:
        payload = step.to_json()
        assert payload["title"] and payload["summary"]
        for caption, uri in payload["images"]:
            assert caption and uri.startswith("data:image/")
            raw = base64.b64decode(uri.split(",", 1)[1])
            assert cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) is not None
    blobs = next(s for s in steps if s.key == "blobs")
    assert blobs.table["columns"][0] == "#"
    refs = next(s for s in steps if s.key == "refs")
    assert refs.level == "warn"                         # extra references disabled in this config


def test_normalise_size_keeps_aspect_ratio():
    img = np.zeros((704, 1024, 3), np.uint8)
    out = normalise_size(img)
    assert out.shape == (1408, 2048, 3)
    assert normalise_size(out) is out
