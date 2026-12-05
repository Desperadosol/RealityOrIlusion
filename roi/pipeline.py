"""End-to-end processing of one reference/query pair.

Split into `prepare_pair` (alignment + masks, the slow, parameter-stable part) and
`decide` (scoring + binarisation) so that tuning can reuse the prepared inputs.

Optionally (cfg.ref_pool_k > 0), extra unmodified reference photos similar to the query are
retrieved from a pool and aligned too; a pixel's change score is then the minimum over all
references, i.e. a patch counts as changed only if no reference explains it.
"""
import functools
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from roi import align as al
from roi import refpool

log = logging.getLogger(__name__)
from roi.config import Config
from roi.diff import change_score
from roi.parallax import ParallaxModel, model_from_matches, off_plane_matches
from roi.photometric import colour_match, white_balance
from roi.postprocess import binarize
from roi.validity import black_fill_mask, board_mask, glare_mask, valid_mask


@dataclass(frozen=True)
class Prepared:
    query: np.ndarray
    query_matched: np.ndarray   # query with colours matched to the reference (== query if disabled)
    warped_ref: np.ndarray      # reference warped into query coordinates
    valid: np.ndarray           # comparable region reported to the jury
    compare: np.ndarray         # valid minus glare: where change evidence is collected
    board_q: np.ndarray         # bare-substrate pixels in the query
    board_r: np.ndarray         # bare-substrate pixels in the warped reference
    parallax: ParallaxModel | None  # direction/range of parallax shifts; None = square search
    view_scale: float           # query scale relative to the reference (centre of the valid region)
    inliers: int
    extra_refs: tuple["ExtraRef", ...] = ()


@dataclass(frozen=True)
class ExtraRef:
    """A retrieved pool photo aligned to the query."""
    name: str
    similarity: float
    warped: np.ndarray
    compare: np.ndarray         # where this reference can explain the query
    parallax: ParallaxModel | None


@dataclass(frozen=True)
class Prediction:
    change_mask: np.ndarray     # bool, query coordinates
    valid_mask: np.ndarray      # bool, query coordinates
    has_change: bool
    score: float
    warped_ref: np.ndarray
    score_map: np.ndarray
    parallax: ParallaxModel | None
    inliers: int
    extra_refs: tuple[str, ...] = ()    # names of retrieved pool references used


StageCallback = Callable[[str, dict], None]


def _ignore_stage(_name: str, _payload: dict) -> None:
    return None


def prepare_pair(ref: np.ndarray, query: np.ndarray, cfg: Config,
                 on_stage: StageCallback = _ignore_stage) -> Prepared:
    """Stages 1-5. `on_stage(name, payload)` is told about each stage's intermediate results
    (used by the live demo); the result is the same with or without it."""
    query_content = ~black_fill_mask(query, cfg)
    alignment = al.align(ref, query, query_content, cfg)
    warped = al.warp_to_query(ref, alignment.homography, query.shape)
    support = al.support_mask(ref.shape, alignment.homography, query.shape)
    on_stage("align", {"alignment": alignment, "warped": warped, "support": support})

    valid, occlusion = valid_mask(query, support, cfg)
    glare = glare_mask(query, cfg)
    compare = valid & ~glare
    view = al.view_scale(alignment.homography, _centroid(valid))
    on_stage("valid", {"valid": valid, "occlusion": occlusion, "glare": glare, "compare": compare,
                       "fill": ~query_content})

    ref_colours = white_balance(warped, compare) if cfg.white_balance_ref else warped
    matched = colour_match(query, ref_colours, compare, cfg.colour_match, cfg.colour_match_sigma)
    board_q, board_r = board_mask(matched, cfg), board_mask(ref_colours, cfg)
    on_stage("colour", {"ref_colours": ref_colours, "matched": matched, "board_q": board_q, "board_r": board_r})

    parallax, points, residuals = None, np.zeros((0, 2)), np.zeros((0, 2))
    if cfg.use_parallax:
        points, residuals = off_plane_matches(query, warped, compare, cfg)
        parallax = model_from_matches(points, residuals, cfg)
    on_stage("parallax", {"model": parallax, "points": points, "residuals": residuals})

    extra = prepare_extra_refs(query, query_content, alignment.homography, compare, cfg)
    on_stage("refs", {"extra": extra})
    return Prepared(
        query=query,
        query_matched=matched,
        warped_ref=warped,
        valid=valid,
        compare=compare,
        board_q=board_q,
        board_r=board_r,
        parallax=parallax,
        view_scale=view,
        inliers=alignment.inliers,
        extra_refs=extra,
    )


@functools.lru_cache(maxsize=1)
def _warn_missing_pool(path: str) -> None:
    log.warning("reference pool %s not found; using only the provided reference (see README)", path)


@functools.lru_cache(maxsize=4)
def _excluded_names(path: str) -> frozenset[str]:
    if not path:
        return frozenset()
    with open(path) as f:
        return frozenset(line.strip() for line in f if line.strip() and not line.startswith("#"))


def prepare_extra_refs(query: np.ndarray, query_content: np.ndarray, h_ref_to_query: np.ndarray,
                       compare: np.ndarray, cfg: Config) -> tuple[ExtraRef, ...]:
    """Retrieve the pool photos most similar to the query and align each one to it."""
    if cfg.ref_pool_k <= 0 or not cfg.ref_pool_index:
        return ()
    if not os.path.exists(cfg.ref_pool_index):
        _warn_missing_pool(cfg.ref_pool_index)
        return ()
    pool = refpool.load_pool(cfg.ref_pool_index)
    thumb, mask = refpool.query_thumbnail(query, h_ref_to_query, compare)
    picked = refpool.retrieve(pool, thumb, mask, cfg.ref_pool_k, cfg.ref_pool_max_similarity,
                              _excluded_names(cfg.ref_pool_exclude))
    extras = []
    for r in picked:
        img = refpool.load_full(pool, r.name)
        alignment = al.align(img, query, query_content, cfg)
        if alignment.inliers == 0:
            continue                                     # alignment failed: this reference can't help
        warped = al.warp_to_query(img, alignment.homography, query.shape)
        support = al.support_mask(img.shape, alignment.homography, query.shape)
        ref_compare = compare & support & (warped.max(axis=2) > cfg.black_level)
        par = model_from_matches(*off_plane_matches(query, warped, ref_compare, cfg), cfg) if cfg.use_parallax else None
        extras.append(ExtraRef(r.name, r.similarity, warped, ref_compare, par))
    return tuple(extras)


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask.shape[1] / 2, mask.shape[0] / 2
    return float(xs.mean()), float(ys.mean())


def scaled_sizes(cfg: Config, scale: float) -> Config:
    """Blob sizes for a query seen at `scale` x the reference's size (unchanged if near 1 or disabled)."""
    if not cfg.scale_aware_sizes or abs(scale - 1.0) <= cfg.scale_aware_min_change:
        return cfg
    def lin(v: int) -> int:
        return max(1, round(v * scale))

    return replace(cfg, open_px=lin(cfg.open_px), close_px=lin(cfg.close_px), ring_px=lin(cfg.ring_px),
                   ring_gap_px=lin(cfg.ring_gap_px), final_dilate_px=lin(cfg.final_dilate_px),
                   min_component_area=round(cfg.min_component_area * scale ** 2),
                   max_component_area=round(cfg.max_component_area * scale ** 2),
                   has_change_min_score=cfg.has_change_min_score * scale ** 2)


def compute_score_detailed(prep: Prepared, cfg: Config) -> tuple[np.ndarray, list[np.ndarray]]:
    """(combined score, [score against the provided reference, then each extra reference])."""
    query = prep.query_matched if cfg.colour_match_score else prep.query
    first = change_score(query, prep.warped_ref, prep.compare, cfg, prep.parallax if cfg.use_parallax else None)
    per_ref, score = [first], first
    for extra in prep.extra_refs:
        other = change_score(query, extra.warped, extra.compare, cfg, extra.parallax if cfg.use_parallax else None)
        per_ref.append(other)
        score = np.where(extra.compare, np.minimum(score, other), score)
    return score, per_ref


def compute_score(prep: Prepared, cfg: Config) -> np.ndarray:
    """Change score against the provided reference, minimised over any extra references."""
    return compute_score_detailed(prep, cfg)[0]


def decide(prep: Prepared, cfg: Config, score: np.ndarray | None = None) -> Prediction:
    """Score (unless a precomputed score map is given) and binarise a prepared pair."""
    score = compute_score(prep, cfg) if score is None else score
    decision = binarize(score, prep.compare, prep.board_q, prep.board_r, scaled_sizes(cfg, prep.view_scale))
    return Prediction(
        change_mask=decision.mask,
        valid_mask=prep.valid,
        has_change=decision.has_change,
        score=decision.score,
        warped_ref=prep.warped_ref,
        score_map=score,
        parallax=prep.parallax,
        inliers=prep.inliers,
        extra_refs=tuple(e.name for e in prep.extra_refs),
    )


def process_pair(ref: np.ndarray, query: np.ndarray, cfg: Config) -> Prediction:
    return decide(prepare_pair(ref, query, cfg), cfg)
