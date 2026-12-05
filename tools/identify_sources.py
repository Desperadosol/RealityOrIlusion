"""Identify which MPI-PCB defect photos / modification layouts the 16 organizer pairs were built from.

Writes <cache>/sources.json with each pair's top-3 candidate source photos; make_holdout.py excludes
all of them, so the hold-out set never reuses a photo the pipeline was developed on.

Usage: python tools/identify_sources.py data_cache/mpi_pcb
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np

from roi.align import align
from roi.config import Config
from roi.io import load_manifest, read_color, read_mask
from roi.validity import black_fill_mask

CACHE = sys.argv[1]
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "REalityOrIlusion") + "/"
W, H = 2048, 1408
defect_imgs = sorted(glob.glob(f"{CACHE}/original_aligned/test/defect/*.jpg"))
names = [os.path.basename(p).split(".")[0] for p in defect_imgs]
masks = {}
for n in names:
    m = cv2.imread(f"{CACHE}/original_aligned/ground_truth/defect/{n}.JPG_mask2.jpg", cv2.IMREAD_GRAYSCALE)
    # source masks are inverted: black (0) marks the modification
    masks[n] = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) < 128
grays = {n: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
         for n, p in zip(names, defect_imgs)}

def iou(a, b):
    u = np.count_nonzero(a | b); return np.count_nonzero(a & b) / u if u else 1.0

# layouts: group masks with IoU > 0.5
layouts, layout_of = [], {}
for n in names:
    for k, rep in enumerate(layouts):
        if iou(masks[n], masks[rep]) > 0.5:
            layout_of[n] = k; break
    else:
        layout_of[n] = len(layouts); layouts.append(n)
sizes = {k: sum(1 for v in layout_of.values() if v == k) for k in range(len(layouts))}
print(f"{len(layouts)} modification layouts among {len(names)} defect photos; photos per layout: {sizes}")

def zncc(a, b, m):
    a, b = a[m].astype(np.float64), b[m].astype(np.float64)
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))

cfg = Config(); used = {}
for e in load_manifest(D + "ground_truth.json"):
    ref, q = read_color(D + e["reference"]), read_color(D + e["query"])
    al = align(ref, q, ~black_fill_mask(q, cfg), cfg)
    hinv = np.linalg.inv(al.homography)
    q_in_ref = cv2.warpPerspective(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), hinv, (W, H))
    valid_in_ref = cv2.warpPerspective(read_mask(D + e["valid_mask"]).astype(np.uint8), hinv, (W, H), flags=cv2.INTER_NEAREST) > 0
    small_q = cv2.resize(q_in_ref, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    small_v = cv2.resize(valid_in_ref.astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_NEAREST) > 0
    # local-structure correlation (high-pass) is insensitive to the organizers' lighting changes
    hp = lambda g: g.astype(np.float32) - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 8)
    scores = sorted(((zncc(hp(small_q), hp(grays[n]), small_v), n) for n in names), reverse=True)
    line = f"{e['id']} has_change={int(e['has_change'])} best photo {scores[0][1]} ({scores[0][0]:.3f}, 2nd {scores[1][0]:.3f})"
    if e["has_change"]:
        gt_in_ref = cv2.warpPerspective(read_mask(D + e["change_mask"]).astype(np.uint8), hinv, (W, H), flags=cv2.INTER_NEAREST) > 0
        best_layout = max(range(len(layouts)), key=lambda k: iou(gt_in_ref, masks[layouts[k]]))
        line += f"  layout {best_layout} (IoU {iou(gt_in_ref, masks[layouts[best_layout]]):.2f}); photo's layout {layout_of[scores[0][1]]}"
    used[e["id"]] = {"top3": [n for _, n in scores[:3]], "scores": [round(v, 3) for v, _ in scores[:3]]}
    print(line, flush=True)
with open(f"{CACHE}/sources.json", "w") as f:
    json.dump({"layout_of": layout_of, "used": used}, f, indent=1)
