"""Reading dataset manifests/images and writing predictions."""
import json
from pathlib import Path

import cv2
import numpy as np


class DataError(RuntimeError):
    """Raised when an input file is missing or unreadable."""


def load_manifest(path: Path) -> list[dict]:
    try:
        entries = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(entries, list) or not all("id" in e for e in entries):
        raise DataError(f"manifest {path} must be a list of objects with an 'id'")
    return entries


def read_color(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise DataError(f"cannot read image {path}")
    return img


def read_mask(path: Path) -> np.ndarray:
    """Read a mask as a boolean array (pixel > 127)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise DataError(f"cannot read mask {path}")
    return img > 127


def write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.where(mask, 255, 0).astype(np.uint8)):
        raise DataError(f"cannot write mask {path}")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
