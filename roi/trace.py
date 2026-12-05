"""Run the pipeline on one pair and describe every stage for humans (used by the live demo).

`run_trace()` executes exactly the same code as `predict.py` (prepare_pair -> compute_score ->
binarize via the stage callback), and converts each stage's intermediate results into a `Step`:
a plain-language summary, a few key numbers, optional table and images. Steps are handed to an
`emit` callback as soon as they are ready, so a UI can show them live.
"""
import base64
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from roi.config import Config
from roi.metrics import pixel_counts
from roi.parallax import describe_parallax, directions_at
from roi.pipeline import compute_score_detailed, prepare_pair, scaled_sizes
from roi.postprocess import binarize

IMG_WIDTH = 1100
MAGENTA, GREEN, RED, CYAN, YELLOW = (255, 0, 255), (0, 200, 0), (0, 0, 255), (255, 200, 0), (0, 230, 255)
HEAT_MAX = 1.8


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    summary: str
    facts: list[tuple[str, str]] = field(default_factory=list)
    images: list[tuple[str, str]] = field(default_factory=list)   # (caption, data URI)
    table: dict | None = None                                     # {"columns": [...], "rows": [[...]]}
    level: str = "ok"                                             # ok | warn
    extra: dict = field(default_factory=dict)                     # step-specific data (e.g. verdict)

    def to_json(self) -> dict:
        return {"key": self.key, "title": self.title, "summary": self.summary,
                "facts": [list(f) for f in self.facts], "images": [list(i) for i in self.images],
                "table": self.table, "level": self.level, "extra": self.extra}


# ----------------------------------------------------------------------------- image helpers

def data_uri(img: np.ndarray, width: int = IMG_WIDTH, fmt: str = ".jpg") -> str:
    if img.ndim == 2:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    params = [cv2.IMWRITE_JPEG_QUALITY, 82] if fmt == ".jpg" else []
    ok, buf = cv2.imencode(fmt, img, params)
    if not ok:
        raise RuntimeError("image encoding failed")
    mime = "jpeg" if fmt == ".jpg" else "png"
    return f"data:image/{mime};base64,{base64.b64encode(buf.tobytes()).decode()}"


def mask_img(mask: np.ndarray) -> np.ndarray:
    return np.where(mask, 255, 0).astype(np.uint8)


def heat(score: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(np.clip(score * 255 / HEAT_MAX, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def tint(img: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int], alpha: float = 0.6) -> np.ndarray:
    out = img.copy()
    out[mask] = (out[mask] * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)
    return out


def outline(img: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int], thickness: int = 6) -> np.ndarray:
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, colour, thickness)
    return out


def pct(mask: np.ndarray, of: np.ndarray | None = None) -> str:
    base = of.sum() if of is not None else mask.size
    return f"{100 * mask.sum() / max(base, 1):.1f}%"


def corner_shift(h: np.ndarray, shape: tuple) -> float:
    hgt, wid = shape[:2]
    corners = np.float32([[0, 0], [wid, 0], [wid, hgt], [0, hgt]]).reshape(-1, 1, 2)
    return float(np.linalg.norm(cv2.perspectiveTransform(corners, h) - corners, axis=2).max())


# ----------------------------------------------------------------------------- stage descriptions

def step_inputs(ref: np.ndarray, query: np.ndarray) -> Step:
    return Step("inputs", "Input photos",
                "Two photos of the same board: the <b>original</b> (how it should be) and the <b>query</b> (taken "
                "later, possibly modified). They are separate photographs, so viewpoint, lighting and sharpness "
                "differ; most differences are illusions that the next steps explain away.",
                [("original", f"{ref.shape[1]} x {ref.shape[0]} px"), ("query", f"{query.shape[1]} x {query.shape[0]} px")],
                [("original", data_uri(ref)), ("query", data_uri(query))])


def step_align(query: np.ndarray, p: dict) -> Step:
    al = p["alignment"]
    # locally equalised (CLAHE) so that the overlay shows alignment, not the photos' different exposure
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gq = clahe.apply(cv2.cvtColor(query, cv2.COLOR_BGR2GRAY))
    gr = clahe.apply(cv2.cvtColor(p["warped"], cv2.COLOR_BGR2GRAY))
    overlay = np.dstack([gq, gr, gq])
    failed = al.inliers == 0
    summary = ("The board is flat, so one perspective transform (a <i>homography</i>) maps the original onto the "
               "query. SIFT keypoints are matched between the photos and RANSAC keeps the consistent matches; the "
               "original is then warped into the query's frame. In the overlay, grey means the photos agree; green "
               "or magenta fringes remain only at tall parts (parallax) and real differences.")
    if failed:
        summary = ("<b>Alignment failed</b>: too few consistent feature matches between the photos, so they could "
                   "not be put in the same frame. The rest of the analysis is unreliable. Check that both photos "
                   "show the same board.")
    facts = [("consistent matches", str(al.inliers)), ("sub-pixel refinement", "yes" if al.refined else "no"),
             ("largest corner shift", f"{corner_shift(al.homography, query.shape):.0f} px")]
    return Step("align", "1. Align the photos", summary, facts,
                [("original warped into the query's frame", data_uri(p["warped"])),
                 ("overlay: query magenta, original green", data_uri(overlay))], level="warn" if failed else "ok")


def step_valid(query: np.ndarray, p: dict) -> Step:
    excluded = ~p["valid"]
    vis = outline(tint(query, excluded, MAGENTA, 0.65), p["occlusion"], YELLOW, 8)
    vis = tint(vis, p["glare"] & p["valid"], CYAN, 0.5)
    n_occ = max(cv2.connectedComponents(p["occlusion"].astype(np.uint8))[0] - 1, 0)
    return Step("valid", "2. Find what can be compared",
                "Some pixels cannot be compared: black fill where the photo was warped and flat grey boxes covering the "
                "board (magenta, occluders outlined in yellow). Large glare spots (cyan) are ignored as evidence. "
                "Everything else is the comparable area.",
                [("comparable area", pct(p["valid"])), ("occluders found", str(n_occ)),
                 ("glare ignored", pct(p["glare"] & p["valid"]))],
                [("excluded areas (magenta), occluders (yellow), glare (cyan)", data_uri(vis))])


def step_colour(query: np.ndarray, p: dict) -> Step:
    return Step("colour", "3. Normalise colours",
                "A later check asks whether a spot shows <i>bare green board</i> in one photo and a component in the "
                "other. To make colours comparable, the original is white-balanced (white labels become grey) and the "
                "query's colours are matched to it channel by channel, which cancels colour casts, contrast and gamma "
                "changes; a smooth gain map removes brightness gradients. White in the masks = bare board.",
                [("bare board in original", pct(p["board_r"])), ("bare board in query", pct(p["board_q"]))],
                [("original, white-balanced", data_uri(p["ref_colours"])),
                 ("query, colour-matched", data_uri(p["matched"])),
                 ("bare board: original", data_uri(mask_img(p["board_r"]))),
                 ("bare board: query", data_uri(mask_img(p["board_q"])))])


def _draw_parallax(query: np.ndarray, p: dict, cfg: Config) -> np.ndarray:
    vis = (query * 0.55).astype(np.uint8)
    m = p["model"]
    if m is not None:
        pts = np.mgrid[60:query.shape[0]:110, 60:query.shape[1]:110].reshape(2, -1).T[:, ::-1].astype(float)
        mags = np.linalg.norm(pts * m.epipole[2] - m.epipole[:2], axis=1)
        k = cfg.parallax_extrapolation
        for pt, u, mag in zip(pts, directions_at(m.epipole, pts), mags):
            lo = max(m.gamma_min * mag, k * m.t_obs_min) - cfg.parallax_margin_px
            hi = min(m.gamma_max * mag, k * m.t_obs_max) + cfg.parallax_margin_px
            cv2.line(vis, tuple(int(v) for v in pt + u * lo), tuple(int(v) for v in pt + u * hi), CYAN, 3)
    for pt, r in zip(p["points"], p["residuals"]):
        cv2.arrowedLine(vis, tuple(int(v) for v in pt), tuple(int(v) for v in pt + r), (0, 255, 0), 3, tipLength=0.3)
    return vis


def step_parallax(query: np.ndarray, p: dict, cfg: Config) -> Step:
    m = p["model"]
    if m is not None:
        summary = ("Tall parts (capacitors, connectors, the heatsink) still look shifted after alignment because the "
                   "photos were taken from different positions. Geometry says these shifts all run along lines through "
                   "one point (the <i>epipole</i>). Green arrows are measured shifts of tall-part features; each cyan "
                   "line is the only direction and distance in which that pixel may later search for a match.")
        facts = [("off-plane features used", f"{m.inliers} of {m.candidates}"),
                 ("model", describe_parallax(m, query.shape))]
    else:
        summary = ("Not enough consistent shifts of tall parts were found to fit a parallax model, so each pixel will "
                   f"search for a match within a small square of plus or minus {2 * cfg.search_radius} px instead.")
        facts = [("off-plane features found", str(len(p["points"]))), ("search", "square fallback")]
    return Step("parallax", "4. Model how tall parts shift", summary, facts,
                [("measured shifts (green) and allowed search lines (cyan)", data_uri(_draw_parallax(query, p, cfg)))])


def step_refs(p: dict, cfg: Config) -> Step:
    extra = p["extra"]
    if not extra:
        why = ("the reference-photo pool is not available on this machine" if cfg.ref_pool_k > 0
               else "extra references are disabled")
        return Step("refs", "5. Find similar photos of the unmodified board",
                    f"Skipped: {why}. The comparison uses only the original photo.", [("extra references", "0")],
                    level="warn")
    return Step("refs", "5. Find similar photos of the unmodified board",
                f"A shadow or reflection that the original cannot explain is often normal in another photo of the "
                f"unmodified board taken under similar light. The {len(extra)} most similar photos are retrieved from "
                f"a pool of unmodified photos and aligned to the query. A real modification is in none of them.",
                [("extra references", str(len(extra))), ("best similarity", f"{max(e.similarity for e in extra):.2f}")],
                [(f"{e.name} (similarity {e.similarity:.2f})", data_uri(e.warped)) for e in extra])


def step_score(score: np.ndarray, per_ref: list[np.ndarray], compare: np.ndarray, cfg: Config) -> Step:
    images = [("against the original only", data_uri(heat(per_ref[0])))]
    if len(per_ref) > 1:
        images.append((f"minimum over all {len(per_ref)} references", data_uri(heat(score))))
    above = lambda s: pct((s >= cfg.score_thresh) & compare, compare)
    facts = [("suspicious area, original only", above(per_ref[0]))]
    if len(per_ref) > 1:
        facts.append(("suspicious area, all references", above(score)))
    return Step("score", "6. Compute the change score",
                "For every small patch of the query the program asks: <i>is there a matching patch in a reference, at a "
                "position the parallax model allows?</i> It compares texture (ignoring brightness) and average colour, "
                "in both directions, and keeps the best match over all references. Dark = explained, bright = "
                "unexplained.", facts, images)


def step_blobs(query: np.ndarray, decision, cfg: Config) -> Step:
    a = decision.analysis
    vis = (query * 0.6).astype(np.uint8)
    rows = []
    for num, cand in enumerate(a.candidates, start=1):
        x, y, w, h = cand.bbox
        colour = GREEN if cand.kept else RED
        cv2.rectangle(vis, (x - 6, y - 6), (x + w + 6, y + h + 6), colour, 5)
        cv2.putText(vis, str(num), (x, max(y - 14, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, colour, 4, cv2.LINE_AA)
        rows.append([str(num), f"{cand.area:,}", "yes" if cand.compact else "no", f"{cand.board_diff:.2f}",
                     f"{cand.ring_contrast:.2f}", "kept" if cand.kept else cand.reason])
    return Step("blobs", "7. Keep only component-like changes",
                "Suspicious areas are thresholded and cleaned (thin strips along part edges are erased). Each remaining "
                "blob must be <b>compact</b> (chip-shaped), show <b>bare board in one photo and not in the other</b> "
                f"(difference at least {cfg.min_board_diff}) and <b>stand out</b> from its surroundings (contrast at "
                f"least {cfg.min_ring_contrast}). Green boxes passed, red boxes were rejected.",
                [("candidates", str(len(a.candidates))), ("kept", str(sum(c.kept for c in a.candidates)))],
                [("above threshold", data_uri(mask_img(a.raw))), ("after clean-up", data_uri(mask_img(a.cleaned))),
                 ("candidates: green kept, red rejected", data_uri(vis))],
                {"columns": ["#", "area (px)", "compact", "board difference", "stands out", "decision"], "rows": rows})


def step_verdict(query: np.ndarray, decision, valid: np.ndarray, threshold: float,
                 truth: tuple[np.ndarray, np.ndarray] | None, seconds: float) -> Step:
    vis = outline(tint(query, decision.mask, GREEN, 0.45), decision.mask, GREEN, 6)
    verdict = "REAL CHANGE" if decision.has_change else "NO REAL CHANGE"
    summary = (f"<b>{decision.components}</b> changed region(s) kept. The image score (largest region area x contrast) "
               f"is <b>{decision.score:,.0f}</b> against a threshold of {threshold:,.0f}, so the verdict is "
               f"<b>{verdict}</b>." + ("" if decision.has_change else " All differences were explained as illusions."))
    images = [("predicted changes (green)", data_uri(vis))]
    facts = [("verdict", verdict), ("image score", f"{decision.score:,.0f} / threshold {threshold:,.0f}"),
             ("changed regions", str(decision.components)), ("analysis time", f"{seconds:.0f} s")]
    extra = {"has_change": decision.has_change, "verdict": verdict, "score": round(decision.score, 1),
             "threshold": threshold, "regions": decision.components,
             "mask_png": data_uri(mask_img(decision.mask), width=10**6, fmt=".png")}
    if truth is not None:
        gt, gt_valid = truth
        counts = pixel_counts(decision.mask, gt, gt_valid)
        cmp = (query * 0.55).astype(np.uint8)
        cmp[decision.mask & gt] = GREEN
        cmp[decision.mask & ~gt & gt_valid] = RED
        cmp[~decision.mask & gt] = (255, 80, 0)
        images.append(("answer key: green correct, red false alarm, blue missed", data_uri(cmp)))
        expected = bool(gt[gt_valid].any())
        facts += [("expected", "REAL CHANGE" if expected else "NO REAL CHANGE"),
                  ("pixel IoU / F1", "n/a (no change)" if not expected else f"{counts.iou:.2f} / {counts.f1:.2f}")]
        extra["correct"] = expected == decision.has_change
    return Step("verdict", "8. Verdict", summary, facts, images, extra=extra)


# ----------------------------------------------------------------------------- orchestration

def run_trace(ref: np.ndarray, query: np.ndarray, cfg: Config, emit: Callable[[Step], None],
              truth: tuple[np.ndarray, np.ndarray] | None = None) -> Step:
    """Analyse one pair, emitting a Step after each stage; returns the verdict Step."""
    started = time.perf_counter()
    emit(step_inputs(ref, query))

    def on_stage(name: str, payload: dict) -> None:
        builders = {"align": lambda: step_align(query, payload), "valid": lambda: step_valid(query, payload),
                    "colour": lambda: step_colour(query, payload),
                    "parallax": lambda: step_parallax(query, payload, cfg), "refs": lambda: step_refs(payload, cfg)}
        emit(builders[name]())

    prep = prepare_pair(ref, query, cfg, on_stage)
    score, per_ref = compute_score_detailed(prep, cfg)
    emit(step_score(score, per_ref, prep.compare, cfg))
    sized = scaled_sizes(cfg, prep.view_scale)
    decision = binarize(score, prep.compare, prep.board_q, prep.board_r, sized)
    emit(step_blobs(query, decision, sized))
    verdict = step_verdict(query, decision, prep.valid, sized.has_change_min_score, truth,
                           time.perf_counter() - started)
    emit(verdict)
    return verdict


def normalise_size(img: np.ndarray, target_width: int = 2048) -> np.ndarray:
    """Resize to the width the pipeline's pixel-based settings were tuned for (aspect ratio kept)."""
    if img.shape[1] == target_width:
        return img
    scale = target_width / img.shape[1]
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (target_width, max(1, math.floor(img.shape[0] * scale + 0.5))), interpolation=interp)
