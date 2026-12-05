"""The hold-out generator must keep image, change mask and valid mask geometrically consistent."""
import numpy as np
import pytest

from tools.make_holdout import CATEGORIES, H, W, make_query, plan_pairs


def _source() -> tuple[np.ndarray, np.ndarray]:
    """Mid-grey textured image with a bright 'component' square; the mask marks that square."""
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(90, 10, (H, W, 3)), 0, 255).astype(np.uint8)
    mask = np.zeros((H, W), bool)
    mask[600:760, 900:1060] = True
    img[mask] = 230
    return img, mask


@pytest.mark.parametrize("category, geometry", [("physical_change", "mild"), ("physical_and_apparent", "strong"),
                                                ("physical_and_apparent", "extreme"), ("limited_visibility", "strong")])
def test_change_mask_follows_the_warped_component(category, geometry):
    # Arrange
    img, mask = _source()

    # Act
    query, change, valid, pert = make_query(img, mask, np.random.default_rng(3), category, geometry)

    # Assert: the warped mask lands on the warped bright square, not beside it
    gray = query.astype(np.float32).mean(axis=2)
    visible = change & valid
    if visible.sum() > 1000:
        background = valid & ~change
        assert gray[visible].mean() > gray[background].mean() + 40
    assert change.sum() > 0.5 * mask.sum() * pert.scale ** 2


def test_occluder_is_flat_and_invalid_and_fill_is_invalid():
    img, mask = _source()

    query, _, valid, pert = make_query(img, mask, np.random.default_rng(5), "limited_visibility", "strong")

    assert pert.occluder is not None
    x, y, w, h, grey = pert.occluder
    assert not valid[y:y + h, x:x + w].any()
    assert np.all(query[y:y + h, x:x + w] == grey)
    black = query.max(axis=2) == 0
    assert not (valid & black).any() or (valid & black).mean() < 1e-4


def test_plan_has_balanced_categories_and_defect_queries_where_needed():
    plan = plan_pairs(np.random.default_rng(0), 8)

    for cat in CATEGORIES:
        rows = [p for p in plan if p[0] == cat]
        assert len(rows) == 8
    assert all(d for c, d, _ in plan if c in ("physical_change", "physical_and_apparent"))
    assert not any(d for c, d, _ in plan if c == "apparent_change")
    assert sum(d for c, d, _ in plan if c == "limited_visibility") == 4
    assert sum(g == "extreme" for _, _, g in plan) == 1
