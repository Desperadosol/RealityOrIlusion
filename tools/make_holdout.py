"""Build a hold-out test set from MPI-PCB photos the pipeline was never developed on.

Mimics the organizers' construction, with perturbation ranges measured on the 16 labelled pairs
(see README, "Hold-out evaluation"):
- reference: an unmodified (good) aligned photo, resized to 2048x1408;
- query: a modified (defect) or another good photo, resized, then warped by a random homography,
  photometrically changed (colour cast, contrast, gamma, brightness gradient), optionally blurred,
  optionally occluded by a flat grey rectangle;
- change mask: the source defect mask (inverted in MPI-PCB) warped like the query;
- valid mask: warped image support minus occluders.

Defect photos listed as top-3 candidates for any labelled pair (tools/identify_sources.py) are
excluded, and good photos duplicating a labelled reference are skipped.

Usage:
    python tools/make_holdout.py --cache data_cache/mpi_pcb --out holdout --seed 7 --per-category 8
"""
import argparse
import glob
import json
import math
import os
import sys
from dataclasses import asdict, dataclass

import cv2
import numpy as np

W, H = 2048, 1408
CATEGORIES = ("physical_change", "apparent_change", "limited_visibility", "physical_and_apparent")
MIN_VISIBLE_CHANGE_PX = 1000
DUPLICATE_MAD = 4.0            # mean abs difference (grey levels) below which two photos are the same


@dataclass(frozen=True)
class Perturbation:
    geometry: str              # mild | strong | extreme
    rotation_deg: float
    scale: float
    corner_disp_max: float
    gains: tuple[float, float, float]
    offset: float
    gamma: float
    gradient: float
    blur_sigma: float
    occluder: tuple[int, int, int, int, int] | None   # x, y, w, h, grey


# ---------------------------------------------------------------- sampling

def sample_geometry(rng: np.random.Generator, kind: str) -> tuple[np.ndarray, float, float]:
    """Homography about the image centre: rotation, scale, translation and corner jitter."""
    if kind == "mild":
        rot, scale, shift, jitter = rng.uniform(-1, 1), rng.uniform(0.97, 1.04), 15, 12
    elif kind == "strong":
        rot, scale, shift, jitter = rng.choice([-1, 1]) * rng.uniform(3, 10), rng.uniform(0.95, 1.08), 60, 35
    else:  # extreme: zoomed-out, strongly oblique view (like labelled pair 016)
        rot, scale, shift, jitter = rng.choice([-1, 1]) * rng.uniform(5, 8), rng.uniform(0.6, 0.7), 60, 35
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    centre = np.float32([W / 2, H / 2])
    t = math.radians(rot)
    rmat = np.float32([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) * scale
    dst = (src - centre) @ rmat.T + centre + rng.uniform(-shift, shift, 2).astype(np.float32)
    dst += rng.normal(0, jitter, dst.shape).astype(np.float32)
    if kind == "extreme":
        side = rng.integers(4)
        dst[side] += (centre - dst[side]) * 0.25          # pull one corner in: strong perspective
    return cv2.getPerspectiveTransform(src, dst), float(rot), float(scale)


def sample_photometric(rng: np.random.Generator, strong: bool) -> dict:
    cast, (clo, chi), off, (glo, ghi), (dlo, dhi) = (
        (0.15, (0.8, 1.5), 50, (0.75, 1.35), (0.2, 0.7)) if strong else
        (0.05, (0.9, 1.2), 25, (0.9, 1.1), (0.0, 0.3)))
    contrast = rng.uniform(clo, chi)
    gains = tuple(float(contrast * math.exp(rng.normal(0, cast))) for _ in range(3))
    return {"gains": gains, "offset": float(rng.uniform(-off, off)), "gamma": float(rng.uniform(glo, ghi)),
            "gradient": float(rng.uniform(dlo, dhi)), "gradient_angle": float(rng.uniform(0, 2 * math.pi))}


def sample_occluder(rng: np.random.Generator, support: np.ndarray, big: bool) -> tuple[int, int, int, int, int] | None:
    """Flat grey rectangle fully inside the warped image support (tries a few positions)."""
    w, h = (int(rng.uniform(440, 500)), int(rng.uniform(340, 400))) if big else \
        (int(rng.uniform(150, 450)), int(rng.uniform(90, 400)))
    for _ in range(50):
        x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
        if support[y:y + h, x:x + w].all():
            return x, y, w, h, int(rng.uniform(70, 150))
    return None


# ---------------------------------------------------------------- applying

def apply_photometric(img: np.ndarray, p: dict) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    x = np.power(np.clip(x, 0, 1), p["gamma"]) * 255.0
    x = x * np.float32(p["gains"]) + p["offset"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ramp = ((xx - W / 2) * math.cos(p["gradient_angle"]) + (yy - H / 2) * math.sin(p["gradient_angle"])) / W
    return np.clip(x * np.exp(p["gradient"] * ramp)[..., None], 0, 255)


def make_query(src: np.ndarray, mask: np.ndarray, rng: np.random.Generator, category: str,
               geometry: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, Perturbation]:
    hmat, rot, scale = sample_geometry(rng, geometry)
    query = cv2.warpPerspective(src, hmat, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    support = cv2.warpPerspective(np.full((H, W), 255, np.uint8), hmat, (W, H), flags=cv2.INTER_NEAREST) > 0
    change = cv2.warpPerspective(mask.astype(np.uint8) * 255, hmat, (W, H), flags=cv2.INTER_NEAREST) > 0
    photo = sample_photometric(rng, strong=category != "physical_change")
    out = apply_photometric(query, photo)
    blur_p = {"physical_change": 0.1, "apparent_change": 0.3, "limited_visibility": 0.15}.get(category, 0.2)
    blur = float(rng.uniform(1.2, 2.5)) if rng.random() < blur_p else 0.0
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    out = np.clip(out + rng.normal(0, 2.0, out.shape), 0, 255)
    out[~support] = 0
    big = category == "limited_visibility"
    occ = sample_occluder(rng, support, big) if big or rng.random() < 0.25 else None
    valid = support.copy()
    if occ:
        x, y, w, h, g = occ
        out[y:y + h, x:x + w] = g
        valid[y:y + h, x:x + w] = False
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)
    disp = float(np.linalg.norm(cv2.perspectiveTransform(corners, hmat) - corners, axis=2).max())
    pert = Perturbation(geometry, rot, scale, disp, photo["gains"], photo["offset"], photo["gamma"],
                        photo["gradient"], blur, occ)
    return out.astype(np.uint8), change, valid, pert


# ---------------------------------------------------------------- sources

def load_resized(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def load_defect_mask(cache: str, name: str) -> np.ndarray:
    m = cv2.imread(os.path.join(cache, "original_aligned/ground_truth/defect", f"{name}.JPG_mask2.jpg"),
                   cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"missing mask for {name}")
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) < 128   # MPI-PCB masks: black = modification


def read_pool(path: str | None) -> set[str] | None:
    """Photo basenames listed one per line (None = no restriction)."""
    if not path:
        return None
    with open(path) as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def used_sources(audit_paths: list[str]) -> set[str]:
    """Every source photo used by other generated sets (their sources_audit.json)."""
    used = set()
    for path in audit_paths:
        with open(path) as f:
            for row in json.load(f):
                used |= {row["reference_source"], row["query_source"]}
    return used


def usable_good_photos(cache: str, labelled_refs: list[np.ndarray], pool: set[str] | None,
                       excluded: set[str]) -> list[str]:
    """Good photos in `pool` (if given), not used elsewhere, not duplicating any labelled reference."""
    small_refs = [cv2.resize(r, (W // 8, H // 8), interpolation=cv2.INTER_AREA).astype(np.float32) for r in labelled_refs]
    keep = []
    for path in sorted(glob.glob(os.path.join(cache, "original_aligned/train/good/*.jpg"))):
        name = os.path.basename(path)
        if (pool is not None and name not in pool) or name in excluded:
            continue
        small = cv2.resize(load_resized(path), (W // 8, H // 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        if min(float(np.abs(small - r).mean()) for r in small_refs) >= DUPLICATE_MAD:
            keep.append(path)
        else:
            print(f"skipping {os.path.basename(path)}: duplicates a labelled reference")
    return keep


def available_defects(cache: str, pool: str, excluded_sources: set[str]) -> list[str]:
    """Defect photos to draw queries from.

    pool="unseen": exclude every top-3 candidate source of the labelled pairs (for a test set);
    pool="any": allow them (fine for a validation set, which only has to be independent of the test set).
    """
    names = sorted(os.path.basename(p).split(".")[0]
                   for p in glob.glob(os.path.join(cache, "original_aligned/test/defect/*.jpg")))
    excluded = {n.split(".")[0] for n in excluded_sources}
    if pool == "unseen":
        with open(os.path.join(cache, "sources.json")) as f:
            sources = json.load(f)
        excluded |= {n for v in sources["used"].values() for n in v["top3"]}
    return [n for n in names if n not in excluded]


# ---------------------------------------------------------------- main

def plan_pairs(rng: np.random.Generator, per_category: int) -> list[tuple[str, bool, str]]:
    """(category, query_is_defect, geometry) per pair."""
    plan = []
    for cat in CATEGORIES:
        for k in range(per_category):
            defect = cat in ("physical_change", "physical_and_apparent") or (cat == "limited_visibility" and k % 2 == 0)
            geometry = ("mild" if cat == "physical_change" else
                        "extreme" if cat == "physical_and_apparent" and k == 0 else
                        "mild" if cat == "apparent_change" and k % 2 == 0 else "strong")
            plan.append((cat, defect, geometry))
    order = rng.permutation(len(plan))
    return [plan[i] for i in order]


def write_pair(out: str, pair_id: str, ref: np.ndarray, query: np.ndarray, change: np.ndarray, valid: np.ndarray) -> None:
    pdir, gdir = os.path.join(out, "pairs", pair_id), os.path.join(out, "ground_truth", pair_id)
    os.makedirs(pdir, exist_ok=True)
    os.makedirs(gdir, exist_ok=True)
    cv2.imwrite(os.path.join(pdir, "reference.jpg"), ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(pdir, "query.jpg"), query, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(gdir, "change_mask.png"), np.where(change, 255, 0).astype(np.uint8))
    cv2.imwrite(os.path.join(gdir, "valid_mask.png"), np.where(valid, 255, 0).astype(np.uint8))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--per-category", type=int, default=8)
    ap.add_argument("--labelled", default="REalityOrIlusion", help="labelled set, to avoid duplicate references")
    ap.add_argument("--prefix", default="hold", help="pair id prefix, e.g. 'val' for a validation set")
    ap.add_argument("--good-pool", help="file listing the good photos (basenames) this set may use")
    ap.add_argument("--defect-pool", choices=("unseen", "any"), default="unseen")
    ap.add_argument("--exclude-audit", action="append", default=[],
                    help="sources_audit.json of another set whose photos must not be reused")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    labelled_refs = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(args.labelled, "pairs/*/reference.jpg")))]
    excluded = used_sources(args.exclude_audit)
    goods = list(rng.permutation(usable_good_photos(args.cache, labelled_refs, read_pool(args.good_pool), excluded)))
    defects = list(rng.permutation(available_defects(args.cache, args.defect_pool, excluded)))
    plan = plan_pairs(rng, args.per_category)
    n_def = sum(d for _, d, _ in plan)
    if len(defects) < n_def or len(goods) < len(plan) + len(plan) - n_def:
        print(f"not enough source photos: need {n_def} defect / {2 * len(plan) - n_def} good, "
              f"have {len(defects)} / {len(goods)}", file=sys.stderr)
        return 1

    inputs, truth, audit = [], [], []
    for k, (cat, is_defect, geometry) in enumerate(plan):
        pair_id = f"{args.prefix}_{k + 1:03d}"
        ref_path = goods.pop()
        if is_defect:
            qname = defects.pop()
            q_path = os.path.join(args.cache, "original_aligned/test/defect", f"{qname}.JPG.jpg")
            src_mask = load_defect_mask(args.cache, qname)
        else:
            q_path = goods.pop()
            src_mask = np.zeros((H, W), bool)
        query, change, valid, pert = make_query(load_resized(q_path), src_mask, rng, cat, geometry)
        has_change = bool(np.count_nonzero(change & valid) >= MIN_VISIBLE_CHANGE_PX)
        write_pair(args.out, pair_id, load_resized(ref_path), query, change, valid)
        rel = {"reference": f"pairs/{pair_id}/reference.jpg", "query": f"pairs/{pair_id}/query.jpg"}
        inputs.append({"id": pair_id, **rel})
        truth.append({"id": pair_id, **rel, "change_mask": f"ground_truth/{pair_id}/change_mask.png",
                      "valid_mask": f"ground_truth/{pair_id}/valid_mask.png", "has_change": has_change,
                      "category": cat, "width": W, "height": H})
        audit.append({"id": pair_id, "reference_source": os.path.basename(ref_path),
                      "query_source": os.path.basename(q_path), **asdict(pert)})
        print(f"{pair_id} {cat:22s} {geometry:7s} has_change={has_change} corner={pert.corner_disp_max:.0f}px "
              f"blur={pert.blur_sigma:.1f} occluder={pert.occluder is not None}", flush=True)
    for name, payload in (("inputs.json", inputs), ("ground_truth.json", truth), ("sources_audit.json", audit)):
        with open(os.path.join(args.out, name), "w") as f:
            json.dump(payload, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
