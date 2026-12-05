"""Score a predictions/ folder against ground_truth.json.

Usage:
    python evaluate.py --data REalityOrIlusion --pred predictions
"""
import argparse
import sys
from pathlib import Path

from roi.evaluation import format_report, load_gt, score_pair, summarize
from roi.io import DataError, load_manifest, read_mask


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--gt", type=Path, help="defaults to <data>/ground_truth.json")
    p.add_argument("--pred", type=Path, default=Path("predictions"))
    args = p.parse_args()

    try:
        gt_entries = load_manifest(args.gt or args.data / "ground_truth.json")
        preds = {e["id"]: e for e in load_manifest(args.pred / "predictions.json")}
        results = []
        for gt in gt_entries:
            pred = preds.get(gt["id"])
            if pred is None:
                print(f"missing prediction for {gt['id']}", file=sys.stderr)
                return 1
            results.append(score_pair(gt, load_gt(gt, args.data), read_mask(args.pred / pred["change_mask"]),
                                      read_mask(args.pred / pred["valid_mask"]), bool(pred["has_change"])))
    except (DataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(format_report(summarize(results)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
