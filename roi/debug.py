"""2x2 debug panel: query | warped reference / score heatmap | prediction vs ground truth."""
import cv2
import numpy as np

PANEL_WIDTH = 1024
HEAT_MAX = 1.8          # score mapped to full heatmap intensity (2x the default threshold)
GREEN, RED, BLUE, GREY = (0, 200, 0), (0, 0, 255), (255, 80, 0), (90, 90, 90)


def _label(img: np.ndarray, text: str, subtitle: str = "") -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4, cv2.LINE_AA)
    if subtitle:
        cv2.putText(out, subtitle, (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    return out


def _overlay(query: np.ndarray, pred: np.ndarray, gt: np.ndarray | None, valid: np.ndarray) -> np.ndarray:
    out = (query * 0.6).astype(np.uint8)
    out[~valid] = GREY
    if gt is None:
        out[pred] = RED
        return out
    out[pred & gt] = GREEN
    out[pred & ~gt] = RED
    out[~pred & gt] = BLUE
    return out


def make_panel(query: np.ndarray, warped_ref: np.ndarray, score_map: np.ndarray,
               pred: np.ndarray, valid: np.ndarray, gt: np.ndarray | None, title: str,
               search_note: str = "") -> np.ndarray:
    heat = cv2.applyColorMap(np.clip(score_map * 255 / HEAT_MAX, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    legend = "pred vs GT (G=TP R=FP B=FN)" if gt is not None else "prediction"
    tiles = [
        _label(query, f"{title} query"),
        _label(warped_ref, "warped reference", search_note),
        _label(heat, "change score"),
        _label(_overlay(query, pred, gt, valid), legend),
    ]
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    scale = 2 * PANEL_WIDTH / grid.shape[1]
    return cv2.resize(grid, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
