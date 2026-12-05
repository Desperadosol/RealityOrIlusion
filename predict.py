"""Predict change masks for every pair in an inputs.json manifest.

Usage:
    python predict.py --data REalityOrIlusion --inputs REalityOrIlusion/inputs.json --out predictions [--debug]
"""
import argparse
import logging
import sys
from pathlib import Path

import cv2

from roi.config import Config
from roi.debug import make_panel
from roi.io import DataError, load_manifest, read_color, read_mask, write_json, write_mask
from roi.parallax import describe_parallax
from roi.pipeline import process_pair

log = logging.getLogger("predict")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="dataset root that manifest paths are relative to")
    p.add_argument("--inputs", type=Path, required=True, help="inputs.json manifest")
    p.add_argument("--out", type=Path, default=Path("predictions"))
    p.add_argument("--debug", action="store_true", help="write debug.jpg panels (uses GT masks if present)")
    p.add_argument("--gt", type=Path, help="optional ground_truth.json for debug overlays")
    return p.parse_args()


def predict_entry(entry: dict, args: argparse.Namespace, cfg: Config, gt_by_id: dict) -> dict:
    pair_id = entry["id"]
    ref = read_color(args.data / entry["reference"])
    query = read_color(args.data / entry["query"])
    pred = process_pair(ref, query, cfg)

    out_dir = args.out / pair_id
    write_mask(out_dir / "change_mask.png", pred.change_mask)
    write_mask(out_dir / "valid_mask.png", pred.valid_mask)
    if args.debug:
        gt_entry = gt_by_id.get(pair_id)
        gt = read_mask(args.data / gt_entry["change_mask"]) if gt_entry else None
        note = "search: " + describe_parallax(pred.parallax, query.shape).split(", ")[0]
        panel = make_panel(query, pred.warped_ref, pred.score_map, pred.change_mask, pred.valid_mask, gt, pair_id,
                           note)
        cv2.imwrite(str(out_dir / "debug.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])

    log.info("%s  inliers=%d  parallax=%s  extra_refs=%s  has_change=%s  score=%.0f", pair_id, pred.inliers,
             describe_parallax(pred.parallax, query.shape), ",".join(pred.extra_refs) or "-", pred.has_change,
             pred.score)
    return {
        "id": pair_id,
        "change_mask": f"{pair_id}/change_mask.png",
        "valid_mask": f"{pair_id}/valid_mask.png",
        "has_change": pred.has_change,
        "score": round(pred.score, 2),
        "extra_refs": list(pred.extra_refs),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    cfg = Config()
    try:
        entries = load_manifest(args.inputs)
        gt_by_id = {e["id"]: e for e in load_manifest(args.gt)} if args.gt else {}
    except DataError as exc:
        log.error("%s", exc)
        return 1

    results, failures = [], 0
    for entry in entries:
        try:
            results.append(predict_entry(entry, args, cfg, gt_by_id))
        except DataError as exc:
            failures += 1
            log.error("skipping %s: %s", entry["id"], exc)
    write_json(args.out / "predictions.json", results)
    log.info("wrote %d predictions to %s (%d failed)", len(results), args.out, failures)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
