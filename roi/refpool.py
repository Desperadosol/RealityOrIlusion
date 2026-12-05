"""A pool of extra unmodified reference photos, and retrieval of the ones most like a query.

MPI-PCB's unmodified photos show the same board under many viewpoints and lightings (hard shadows,
specular highlights, tall-part parallax). A query patch that one reference can't explain may be
perfectly explained by another photo taken under similar conditions; a real modification is
explained by none, because no unmodified photo contains it.

Pool photos are in the dataset's common (aligned) frame, like the provided references. The index
stores a small, histogram-equalised greyscale thumbnail of each, so retrieval is cheap and
insensitive to monotonic colour/contrast/gamma changes of the query.
"""
import functools
import os
from dataclasses import dataclass

import cv2
import numpy as np

THUMB_W, THUMB_H = 192, 132
FULL_W, FULL_H = 2048, 1408


@dataclass(frozen=True)
class ReferencePool:
    root: str                   # directory holding the pool photos
    names: tuple[str, ...]
    thumbs: np.ndarray          # (N, THUMB_H, THUMB_W) uint8, equalised greyscale, common frame


@dataclass(frozen=True)
class Retrieved:
    name: str
    similarity: float


def thumbnail(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Equalised greyscale thumbnail; pixels outside `mask` (e.g. black fill) are excluded from equalisation."""
    gray = cv2.cvtColor(cv2.resize(bgr, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if mask is None:
        return cv2.equalizeHist(gray)
    m = cv2.resize(mask.astype(np.uint8), (THUMB_W, THUMB_H), interpolation=cv2.INTER_NEAREST) > 0
    if not m.any():
        return cv2.equalizeHist(gray)
    # rank-based equalisation restricted to the mask
    vals = np.sort(gray[m])
    ranks = np.searchsorted(vals, gray, side="right").astype(np.float32) / len(vals)
    return np.clip(ranks * 255, 0, 255).astype(np.uint8)


def build_pool(root: str, names: list[str]) -> ReferencePool:
    thumbs = []
    for name in names:
        img = cv2.imread(os.path.join(root, name), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cannot read pool photo {name}")
        thumbs.append(thumbnail(img))
    return ReferencePool(root, tuple(names), np.stack(thumbs))


def save_pool(pool: ReferencePool, path: str) -> None:
    np.savez_compressed(path, root=pool.root, names=np.array(pool.names), thumbs=pool.thumbs)


@functools.lru_cache(maxsize=4)
def load_pool(path: str) -> ReferencePool:
    data = np.load(path, allow_pickle=False)
    return ReferencePool(_resolve_root(str(data["root"]), path), tuple(str(n) for n in data["names"]), data["thumbs"])


def _resolve_root(root: str, index_path: str) -> str:
    """Pool photo folder; a relative root is relative to the project root (the index's parent folder's parent)
    when it does not exist from the current working directory."""
    if os.path.isabs(root) or os.path.isdir(root):
        return root
    candidate = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(index_path))), root)
    return candidate if os.path.isdir(candidate) else root


def query_thumbnail(query: np.ndarray, h_ref_to_query: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The query warped into the common frame (via the provided reference's alignment), as a thumbnail."""
    h_q2c = np.linalg.inv(h_ref_to_query)
    canonical = cv2.warpPerspective(query, h_q2c, (FULL_W, FULL_H), flags=cv2.INTER_LINEAR)
    canon_valid = cv2.warpPerspective(valid.astype(np.uint8), h_q2c, (FULL_W, FULL_H), flags=cv2.INTER_NEAREST) > 0
    small_valid = cv2.resize(canon_valid.astype(np.uint8), (THUMB_W, THUMB_H), interpolation=cv2.INTER_NEAREST) > 0
    return thumbnail(canonical, canon_valid), small_valid


def similarities(pool: ReferencePool, thumb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """ZNCC of the query thumbnail with every pool thumbnail inside `mask`."""
    if not mask.any():
        return np.zeros(len(pool.names))
    q = thumb[mask].astype(np.float32)
    q = (q - q.mean()) / (q.std() + 1e-6)
    p = pool.thumbs[:, mask].astype(np.float32)
    p = (p - p.mean(axis=1, keepdims=True)) / (p.std(axis=1, keepdims=True) + 1e-6)
    return (p @ q) / len(q)


def retrieve(pool: ReferencePool, thumb: np.ndarray, mask: np.ndarray, k: int, max_similarity: float,
             exclude: frozenset[str] = frozenset()) -> list[Retrieved]:
    """Top-k most similar pool photos, skipping excluded names and near-duplicates (> max_similarity).

    A near-duplicate is almost certainly the query's own source photo; using it would explain the query
    trivially and inflate any evaluation.
    """
    sims = similarities(pool, thumb, mask)
    order = np.argsort(-sims)
    picked = []
    for i in order:
        if len(picked) == k:
            break
        if pool.names[i] in exclude or sims[i] > max_similarity:
            continue
        picked.append(Retrieved(pool.names[i], float(sims[i])))
    return picked


def load_full(pool: ReferencePool, name: str) -> np.ndarray:
    img = cv2.imread(os.path.join(pool.root, name), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read pool photo {name}")
    return cv2.resize(img, (FULL_W, FULL_H), interpolation=cv2.INTER_AREA)
