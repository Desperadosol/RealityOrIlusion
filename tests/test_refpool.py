import numpy as np

from roi.refpool import THUMB_H, THUMB_W, ReferencePool, retrieve, similarities, thumbnail


def _photo(seed: int, shadow_x: int) -> np.ndarray:
    """Textured board photo with a dark 'shadow' band at a seed-specific position."""
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(120, 25, (THUMB_H * 4, THUMB_W * 4, 3)), 0, 255).astype(np.float32)
    img = cv2_blur(img)
    img[:, shadow_x:shadow_x + 120] *= 0.35
    return np.clip(img, 0, 255).astype(np.uint8)


def cv2_blur(img: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(img, (0, 0), 6)


def _pool(photos: list[np.ndarray]) -> ReferencePool:
    return ReferencePool("", tuple(f"p{i}.jpg" for i in range(len(photos))), np.stack([thumbnail(p) for p in photos]))


def test_thumbnail_similarity_survives_monotonic_colour_changes():
    base = _photo(0, 200)
    x = base.astype(np.float32) / 255
    perturbed = np.clip((x ** 1.4) * np.float32([0.7, 1.0, 1.3]) * 255, 0, 255).astype(np.uint8)
    pool = _pool([base, _photo(1, 500)])
    mask = np.ones((THUMB_H, THUMB_W), bool)

    sims = similarities(pool, thumbnail(perturbed), mask)

    assert sims[0] > 0.9 and sims[0] > sims[1]


def test_retrieve_ranks_by_lighting_similarity_and_skips_exclusions_and_duplicates():
    # same texture (same board), shadows in different places: retrieval should prefer the closest shadow
    photos = [_photo(0, 100), _photo(0, 130), _photo(0, 400), _photo(0, 600)]
    pool = _pool(photos)
    mask = np.ones((THUMB_H, THUMB_W), bool)
    query = thumbnail(photos[0])

    top = retrieve(pool, query, mask, k=2, max_similarity=1.1)
    assert [r.name for r in top] == ["p0.jpg", "p1.jpg"]

    deduped = retrieve(pool, query, mask, k=2, max_similarity=0.99)          # p0 is the query itself
    assert deduped[0].name == "p1.jpg"

    excluded = retrieve(pool, query, mask, k=1, max_similarity=0.99, exclude=frozenset({"p1.jpg"}))
    assert excluded[0].name not in ("p0.jpg", "p1.jpg")
