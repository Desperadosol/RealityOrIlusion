"""Generate the figures for the explanation document from the real pipeline on validation pairs.

Figures use the generated validation set (derived from the public MPI-PCB dataset, CC BY 4.0), not the
organizers' data. Requires validation/, data_cache/ref_pool.npz and the cached pool photos.

Usage:
    .venv/bin/python docs/make_figures.py
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from roi import postprocess as P
from roi.config import Config
from roi.io import read_color, read_mask
from roi.parallax import directions_at, off_plane_matches
from roi.pipeline import compute_score, prepare_pair, scaled_sizes
from roi.validity import flat_occlusion_mask

OUT = ROOT / "docs" / "figures"
VAL = ROOT / "validation"
YELLOW = (0, 230, 255)
HEAT_MAX = 1.8


def load(pid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = read_color(VAL / f"pairs/{pid}/reference.jpg")
    query = read_color(VAL / f"pairs/{pid}/query.jpg")
    gt = read_mask(VAL / f"ground_truth/{pid}/change_mask.png")
    return ref, query, gt


def label(img: np.ndarray, text: str, scale: float = 1.6) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], int(48 * scale)), (0, 0, 0), -1)
    cv2.putText(out, text, (14, int(36 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, YELLOW, 3, cv2.LINE_AA)
    return out


def heat(score: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(np.clip(score * 255 / HEAT_MAX, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def outline(img: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int], thickness: int = 6) -> np.ndarray:
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, colour, thickness)
    return out


def grid(tiles: list[np.ndarray], cols: int, width: int = 1800) -> np.ndarray:
    _h, _w = tiles[0].shape[:2]
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    img = np.vstack(rows)
    return cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)


def save(name: str, img: np.ndarray) -> None:
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", name)


def fig_problem(cfg: Config) -> None:
    ref, query, gt = load("val_006")
    _, q2, _ = load("val_008")
    r2 = read_color(VAL / "pairs/val_008/reference.jpg")
    tiles = [label(ref, "reference"), label(query, "query (4 chips + wire added)"),
             label(outline(query, gt, (0, 0, 255)), "ground truth: real changes"),
             label(r2, "reference"), label(q2, "query: lighting + view only"),
             label(np.full_like(q2, 40), "ground truth: no change")]
    save("fig_problem.jpg", grid(tiles, 3))


def fig_alignment(cfg: Config) -> None:
    ref, query, _ = load("val_006")
    prep = prepare_pair(ref, query, replace(cfg, ref_pool_k=0))
    gq = cv2.cvtColor(prep.query, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(prep.warped_ref, cv2.COLOR_BGR2GRAY)
    sl = (slice(420, 900), slice(700, 1400))
    blend = np.dstack([gq, gr, gq])[sl]
    tiles = [label(cv2.resize(ref, (1400, 960)), "reference (unaligned)", 1.4),
             label(cv2.resize(prep.warped_ref, (1400, 960)), "reference warped into query frame", 1.4),
             label(cv2.resize(blend, (1400, 960), interpolation=cv2.INTER_NEAREST),
                   "overlay crop: grey = aligned, green/magenta = differs", 1.2)]
    save("fig_alignment.jpg", grid(tiles, 3))


def fig_validity(cfg: Config) -> None:
    ref, query, _ = load("val_018")
    prep = prepare_pair(ref, query, replace(cfg, ref_pool_k=0))
    occ = flat_occlusion_mask(query, cfg)
    over = query.copy()
    over[~prep.valid] = (over[~prep.valid] * 0.3 + np.array([255, 0, 255]) * 0.7).astype(np.uint8)
    over = outline(over, occ, (0, 255, 255), 8)
    tiles = [label(query, "query"), label(over, "excluded: black fill + grey occluder (magenta)")]
    save("fig_validity.jpg", grid(tiles, 2))


def fig_colour(cfg: Config) -> None:
    ref, query, _ = load("val_023")
    prep = prepare_pair(ref, query, replace(cfg, ref_pool_k=0))
    from roi.photometric import white_balance
    wb = white_balance(prep.warped_ref, prep.compare)
    tiles = [label(prep.warped_ref, "reference (natural warm cast)"), label(wb, "reference, white-balanced"),
             label(prep.query, "query (synthetic lighting)"), label(prep.query_matched, "query, colour-matched"),
             label(cv2.cvtColor((prep.board_r * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), "bare board: reference"),
             label(cv2.cvtColor((prep.board_q * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), "bare board: query")]
    save("fig_colour.jpg", grid(tiles, 2))


def fig_parallax(cfg: Config) -> None:
    for pid in ("val_006", "val_010", "val_016", "val_005"):
        ref, query, _ = load(pid)
        prep = prepare_pair(ref, query, replace(cfg, ref_pool_k=0))
        if prep.parallax is not None:
            break
    m = prep.parallax
    vis = (prep.query * 0.55).astype(np.uint8)
    pts = np.mgrid[60:1408:110, 60:2048:110].reshape(2, -1).T[:, ::-1].astype(float)
    mags = np.linalg.norm(pts * m.epipole[2] - m.epipole[:2], axis=1)
    for p, u, mag in zip(pts, directions_at(m.epipole, pts), mags):
        lo = max(m.gamma_min * mag, 1.25 * m.t_obs_min) - 6
        hi = min(m.gamma_max * mag, 1.25 * m.t_obs_max) + 6
        cv2.line(vis, tuple(int(v) for v in p + u * lo), tuple(int(v) for v in p + u * hi), (255, 200, 0), 3)
    q, res = off_plane_matches(prep.query, prep.warped_ref, prep.compare, cfg)
    for p, r in zip(q, res):
        cv2.arrowedLine(vis, tuple(int(v) for v in p), tuple(int(v) for v in p + r), (0, 255, 0), 3, tipLength=0.3)
    save("fig_parallax.jpg", grid([label(vis, f"{pid}: cyan = allowed search line per pixel, green = measured "
                                              f"shifts of off-plane features", 1.3)], 1, 1600))


def fig_extra_refs(cfg: Config) -> tuple:
    ref, query, _gt = load("val_008")
    prep1 = prepare_pair(ref, query, replace(cfg, ref_pool_k=0))
    prep3 = prepare_pair(ref, query, cfg)
    tiles = [label(query, "query"), label(prep3.warped_ref, "provided reference")]
    tiles += [label(e.warped, f"pool photo {e.name}  (similarity {e.similarity:.2f})") for e in prep3.extra_refs]
    save("fig_extra_refs.jpg", grid(tiles, 3))
    s1, s3 = compute_score(prep1, replace(cfg, ref_pool_k=0)), compute_score(prep3, cfg)
    save("fig_score_multi.jpg", grid([label(heat(s1), "change score: 1 reference"),
                                      label(heat(s3), "change score: min over 4 references")], 2))
    return prep3, s3


def fig_blobs(cfg: Config) -> None:
    ref, query, gt = load("val_006")
    prep = prepare_pair(ref, query, cfg)
    score = compute_score(prep, cfg)
    c = scaled_sizes(cfg, prep.view_scale)
    raw = (score >= c.score_thresh) & prep.compare
    cleaned = P._morph(P._morph(raw, cv2.MORPH_CLOSE, c.close_px), cv2.MORPH_OPEN, c.open_px)
    dec = P.binarize(score, prep.compare, prep.board_q, prep.board_r, c)
    def to_img(m: np.ndarray) -> np.ndarray:
        return cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    final = outline(outline((query * 0.6).astype(np.uint8), gt, (0, 0, 255), 5), dec.mask, (0, 255, 0), 5)
    tiles = [label(heat(score), "1. change score"), label(to_img(raw), "2. score >= threshold"),
             label(to_img(cleaned), "3. after close + open (strips removed)"),
             label(final, "4. kept blobs (green) vs truth (red)")]
    save("fig_blobs.jpg", grid(tiles, 2))


def fig_panel() -> None:
    panel = cv2.imread(str(ROOT / "predictions_val" / "val_006" / "debug.jpg"))
    if panel is not None:
        save("fig_debug_panel.jpg", cv2.resize(panel, (1600, int(panel.shape[0] * 1600 / panel.shape[1]))))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    if not os.path.exists(ROOT / cfg.ref_pool_index):
        print("reference pool missing: build it first (see README)", file=sys.stderr)
        return 1
    fig_problem(cfg)
    fig_alignment(cfg)
    fig_validity(cfg)
    fig_colour(cfg)
    fig_parallax(cfg)
    fig_extra_refs(cfg)
    fig_blobs(cfg)
    fig_panel()
    return 0


if __name__ == "__main__":
    sys.exit(main())
