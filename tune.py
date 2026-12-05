"""Compare pipeline variants and tune blob thresholds on one or more labelled datasets.

For every variant (Config overrides affecting alignment/scoring), pairs are prepared and scored once
(in parallel), then the blob-threshold grid runs on the cached score maps. The has_change threshold
doesn't change the mask, so all its values are evaluated from a single blob pass.

Never pass the hold-out TEST set here: tuning on it would stop it measuring generalisation.

Usage:
    python tune.py --data REalityOrIlusion --data validation [--variant colour_match=histogram ...]
"""
import argparse
import itertools
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from roi.config import Config
from roi.evaluation import Report, load_gt, score_pair, summarize
from roi.io import DataError, load_manifest, read_color
from roi.pipeline import compute_score, prepare_pair, scaled_sizes
from roi.postprocess import binarize

BINARIZE_GRID = {
    "score_thresh": [0.8, 0.9, 1.0],
    "min_ring_contrast": [0.45, 0.6, 0.75],
    "min_board_diff": [0.5, 0.6, 0.7],
}
HAS_CHANGE_GRID = [1000.0, 2000.0, 3000.0, 4500.0, 6000.0, 9000.0]
WORKERS = 4

log = logging.getLogger("tune")


@dataclass(frozen=True)
class ScoredPair:
    dataset: str
    entry: dict
    score: np.ndarray           # float16 to keep memory small
    compare: np.ndarray
    valid: np.ndarray
    board_q: np.ndarray
    board_r: np.ndarray
    view_scale: float


def parse_override(item: str) -> tuple[str, object]:
    """'key=value' -> (key, value) with value converted to the type of the Config default."""
    key, _, raw = item.partition("=")
    default = getattr(Config(), key)
    if isinstance(default, bool):
        return key, raw.lower() in ("1", "true", "yes")
    return key, type(default)(raw)


def parse_overrides(items: list[str]) -> dict:
    return dict(parse_override(item) for item in items)


def _score_one(args: tuple[str, dict, Config]) -> ScoredPair:
    data_dir, entry, cfg = args
    root = Path(data_dir)
    prep = prepare_pair(read_color(root / entry["reference"]), read_color(root / entry["query"]), cfg)
    score = compute_score(prep, cfg)
    return ScoredPair(data_dir, entry, score.astype(np.float16), prep.compare, prep.valid, prep.board_q, prep.board_r,
                      prep.view_scale)


def score_all(datasets: list[str], cfg: Config) -> list[ScoredPair]:
    jobs = [(d, e, cfg) for d in datasets for e in load_manifest(Path(d) / "ground_truth.json")]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(_score_one, jobs))


def objective(report: Report) -> float:
    """Pixel F1 matters most; image-level accuracy breaks ties and guards against degenerate masks."""
    return report.micro.f1 + 0.5 * report.macro_f1 + 0.5 * report.image.accuracy


def evaluate_grid(pairs: list[ScoredPair], gts: dict, cfg: Config) -> list[tuple[dict, dict[str, Report]]]:
    """[(params, {dataset: report, 'all': report})] for every blob config x has_change threshold."""
    rows = []
    keys = list(BINARIZE_GRID)
    for values in itertools.product(*(BINARIZE_GRID[k] for k in keys)):
        bcfg = replace(cfg, **dict(zip(keys, values)))
        decided = []
        for sp in pairs:
            dec = binarize(sp.score.astype(np.float32), sp.compare, sp.board_q, sp.board_r,
                           scaled_sizes(bcfg, sp.view_scale))
            base = score_pair(sp.entry, gts[(sp.dataset, sp.entry["id"])], dec.mask, sp.valid, dec.has_change)
            decided.append((sp.dataset, base, dec.score))
        for hc in HAS_CHANGE_GRID:
            results = [(d, replace(r, pred_has_change=bool(s >= hc))) for d, r, s in decided]
            reports = {d: summarize([r for dd, r in results if dd == d]) for d in {d for d, _ in results}}
            reports["all"] = summarize([r for _, r in results])
            rows.append(({**dict(zip(keys, values)), "has_change_min_score": hc}, reports))
    return rows


def format_reports(reports: dict[str, Report]) -> str:
    parts = []
    for name in sorted(reports, key=lambda n: (n == "all", n)):
        r = reports[name]
        parts.append(f"{Path(name).name}: F1 {r.micro.f1:.3f}/{r.macro_f1:.3f} acc {r.image.accuracy:.3f}")
    return " | ".join(parts)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", action="append", required=True, help="labelled dataset dir (repeatable)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="base Config overrides")
    p.add_argument("--variant", action="append", default=[], metavar="'K=V K=V'",
                   help="a variant to compare (space-separated overrides); repeatable; default: base only")
    p.add_argument("--top", type=int, default=3)
    args = p.parse_args()
    if any(Path(d).name == "holdout" for d in args.data):
        log.error("refusing to tune on the hold-out test set")
        return 1

    base = replace(Config(), **parse_overrides(args.set))
    try:
        gts = {(d, e["id"]): load_gt(e, Path(d)) for d in args.data for e in load_manifest(Path(d) / "ground_truth.json")}
    except DataError as exc:
        log.error("%s", exc)
        return 1

    summary = []
    for variant in args.variant or [""]:
        cfg = replace(base, **parse_overrides(variant.split()))
        started = time.perf_counter()
        pairs = score_all(args.data, cfg)
        log.info("variant [%s]: scored %d pairs in %.0fs", variant or "base", len(pairs), time.perf_counter() - started)
        rows = sorted(evaluate_grid(pairs, gts, cfg), key=lambda row: objective(row[1]["all"]), reverse=True)
        for params, reports in rows[: args.top]:
            log.info("  obj %.3f  %s  %s", objective(reports["all"]), format_reports(reports), params)
        summary.append((variant or "base", rows[0]))
    log.info("\nbest per variant (objective on all datasets combined):")
    for name, (params, reports) in sorted(summary, key=lambda s: objective(s[1][1]["all"]), reverse=True):
        log.info("  %-45s obj %.3f  %s  %s", name, objective(reports["all"]), format_reports(reports), params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
