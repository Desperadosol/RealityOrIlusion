"""Fetch selected members of the remote MPI-PCB zip into a cache directory (skips files already present)."""
import argparse
import fnmatch
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ only holds our own scripts
from remote_zip import open_remote_zip

URL = "https://zenodo.org/api/records/8213098/files/original_aligned.zip/content"
p = argparse.ArgumentParser()
p.add_argument("--cache", required=True)
p.add_argument("--pattern", action="append", default=[])
p.add_argument("--sample", type=int, default=0, help="random sample of N members matching --sample-pattern")
p.add_argument("--sample-pattern", default="")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()
z = open_remote_zip(URL)
infos = [i for i in z.infolist() if not i.is_dir()]
chosen = [i for i in infos if any(fnmatch.fnmatch(i.filename, pat) for pat in a.pattern)]
if a.sample:
    pool = sorted((i for i in infos if fnmatch.fnmatch(i.filename, a.sample_pattern)), key=lambda i: i.filename)
    chosen += random.Random(a.seed).sample(pool, a.sample)
print(f"{len(chosen)} files, {sum(i.compress_size for i in chosen) / 1e6:.0f} MB to transfer")
if a.dry_run: sys.exit(0)
for k, info in enumerate(chosen):
    dst = os.path.join(a.cache, info.filename)
    if os.path.exists(dst) and os.path.getsize(dst) == info.file_size: continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with z.open(info) as src, open(dst + ".part", "wb") as out:
        out.write(src.read())
    os.replace(dst + ".part", dst)
    if k % 10 == 0: print(f"  {k + 1}/{len(chosen)} {info.filename}", flush=True)
print("done")
