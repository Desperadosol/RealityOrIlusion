"""The demo web app: input validation, examples and a full streamed analysis."""
import io
import json

import cv2
import numpy as np
import pytest

from demo.app import create_app
from roi.config import Config


@pytest.fixture(scope="module")
def client():
    app = create_app(Config(ref_pool_k=0))
    app.testing = True
    return app.test_client()


def _png(img: np.ndarray) -> io.BytesIO:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return io.BytesIO(buf.tobytes())


def _board(seed: int = 0, w: int = 640, h: int = 440) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (60, 130, 40)
    noise = rng.integers(0, 40, (h, w), dtype=np.uint8)
    img = cv2.add(img, cv2.merge([noise, noise, noise]))
    for _ in range(50):
        x, y = int(rng.integers(10, w - 60)), int(rng.integers(10, h - 40))
        cv2.rectangle(img, (x, y), (x + 40, y + 20), tuple(int(v) for v in rng.integers(0, 60, 3)), -1)
    return img


def test_page_and_examples_are_served(client):
    assert b"Reality or Illusion" in client.get("/").data
    examples = client.get("/api/examples").get_json()
    assert {e["id"] for e in examples} == {"changed", "illusion", "occluder"}
    assert client.get("/api/examples/changed/query.jpg").status_code == 200
    assert client.get("/api/examples/changed/change_mask.jpg").status_code == 404
    assert client.get("/api/examples/nope/query.jpg").status_code == 404


@pytest.mark.parametrize("files, message", [
    ({}, "missing"),
    ({"reference": (io.BytesIO(b"not an image"), "a.png"), "query": (io.BytesIO(b"x"), "b.png")}, "could not be read"),
])
def test_bad_uploads_get_clear_errors(client, files, message):
    res = client.post("/api/analyze", data=files, content_type="multipart/form-data")
    assert res.status_code == 400
    assert message in res.get_json()["error"]


def test_too_small_photo_is_rejected(client):
    tiny = _board(w=200, h=140)
    res = client.post("/api/analyze", data={"reference": (_png(tiny), "a.png"), "query": (_png(tiny), "b.png")},
                      content_type="multipart/form-data")
    assert res.status_code == 400 and "too small" in res.get_json()["error"]


def test_unknown_example_is_rejected(client):
    res = client.post("/api/examples/../../etc/analyze")
    assert res.status_code in (400, 404)


def test_full_analysis_streams_every_step_and_a_verdict(client):
    # Arrange
    ref = _board()
    query = cv2.warpAffine(ref, np.float32([[1, 0, 6], [0, 1, -4]]), (ref.shape[1], ref.shape[0]))
    cv2.rectangle(query, (300, 200), (360, 250), (20, 20, 20), -1)

    # Act
    res = client.post("/api/analyze", data={"reference": (_png(ref), "a.png"), "query": (_png(query), "b.png")},
                      content_type="multipart/form-data")
    job = res.get_json()["job"]
    stream = client.get(f"/api/stream/{job}")
    events = [json.loads(line[6:]) for line in stream.data.decode().splitlines() if line.startswith("data: ")]

    # Assert
    keys = [e["step"]["key"] for e in events if e["type"] == "step"]
    assert keys == ["inputs", "align", "valid", "colour", "parallax", "refs", "score", "blobs", "verdict"]
    assert events[-1]["type"] == "done"
    verdict = next(e["step"] for e in events if e["type"] == "step" and e["step"]["key"] == "verdict")
    assert verdict["extra"]["verdict"] in ("REAL CHANGE", "NO REAL CHANGE")
    assert client.get(f"/api/stream/{job}").status_code == 404      # finished jobs are cleaned up
