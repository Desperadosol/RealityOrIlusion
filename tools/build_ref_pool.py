"""Build the extra-reference pool index from cached unmodified MPI-PCB photos.

The pool is every cached train/good photo EXCEPT those in the validation/test photo pools, so the
evaluation sets stay independent of the references the pipeline can retrieve.

Usage:
    python tools/build_ref_pool.py --cache data_cache/mpi_pcb --out data_cache/ref_pool.npz \
        --exclude-pool tools/pools/test_good.txt --exclude-pool tools/pools/val_good.txt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roi.refpool import build_pool, save_pool  # noqa: E402


def read_names(path: str) -> set[str]:
    with open(path) as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-pool", action="append", default=[], help="photo list that must not enter the pool")
    ap.add_argument("--list-out", default="tools/pools/ref_pool.txt", help="where to record the pool's photo list")
    args = ap.parse_args()

    root = os.path.join(args.cache, "original_aligned/train/good")
    excluded = set().union(*(read_names(p) for p in args.exclude_pool)) if args.exclude_pool else set()
    names = sorted(n for n in os.listdir(root) if n.endswith(".jpg") and n not in excluded)
    if not names:
        print("no pool photos found", file=sys.stderr)
        return 1
    pool = build_pool(root, names)
    save_pool(pool, args.out)
    with open(args.list_out, "w") as f:
        f.write("# unmodified photos in the extra-reference pool (excludes validation/test photos)\n")
        f.write("\n".join(names) + "\n")
    print(f"pool: {len(names)} photos -> {args.out} (excluded {len(excluded)} validation/test photos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
