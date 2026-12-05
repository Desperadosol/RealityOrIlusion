# Reality or Illusion: PCB change detection

*Wersja polska: [README.pl.md](README.pl.md)*

For each reference/query pair of PCB photos (MPI-PCB dataset, modified by the organizers), predict
**where the board physically changed** (`change_mask`, in query coordinates) and **whether it changed**
(`has_change`). Changes that only look real must be ignored: viewpoint/homography, lighting, glare and
synthetic grey occluders.

Classical computer vision on the CPU only (OpenCV + NumPy). No training. About 15–25 s per pair, because each query
is also compared with 3 similar unmodified photos retrieved from a pool (see "Extra references").

**Full explanation:** [`docs/Reality_or_Illusion_explained.pdf`](docs/Reality_or_Illusion_explained.pdf), a 29-page
walkthrough of the concept, every pipeline stage (with file and function references), the evaluation method and
the results. Rebuild it with `docs/make_figures.py` and `docs/build_explainer.py` (needs `docs/requirements.txt`).

## Quick start

The organizers' data isn't in this repository. Put their folder at `REalityOrIlusion/` (with `inputs.json`,
`ground_truth.json`, `pairs/`, `ground_truth/`) next to `predict.py`.

```bash
uv venv && uv pip install -r requirements.txt
# without uv: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# predict (writes predictions/<id>/{change_mask,valid_mask}.png and predictions/predictions.json)
.venv/bin/python predict.py --data REalityOrIlusion --inputs REalityOrIlusion/inputs.json --out predictions

# optional: 2x2 debug panels (query | warped ref | score | pred vs GT)
.venv/bin/python predict.py --data REalityOrIlusion --inputs REalityOrIlusion/inputs.json --out predictions \
    --debug --gt REalityOrIlusion/ground_truth.json

# score against the labels
.venv/bin/python evaluate.py --data REalityOrIlusion --pred predictions

# extra-reference pool (strongly recommended; without it the pipeline falls back to one reference)
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --sample 300 --sample-pattern "original_aligned/train/good/*" --seed 2028
.venv/bin/python -I tools/build_ref_pool.py --cache data_cache/mpi_pcb --out data_cache/ref_pool.npz \
    --exclude-pool tools/pools/test_good.txt --exclude-pool tools/pools/val_good.txt --exclude-pool tools/pools/corrupt.txt

# tests
.venv/bin/pytest --cov=roi
```

For a hidden or jury set, point `--data` and `--inputs` at it. Paths in the manifest are resolved relative to `--data`.

## Live demo

A small local web app: upload a photo of the original board and a later photo (or pick one of three bundled
examples), watch every pipeline step appear as it is computed, and get the verdict with the change mask.

```bash
.venv/bin/python demo/app.py                    # open http://127.0.0.1:8000
.venv/bin/python demo/app.py --host 0.0.0.0     # reachable from other devices on the same network
```

Each step card shows a plain-language explanation, the key numbers and images:
1. alignment overlay;
2. comparable area;
3. colour normalisation;
4. parallax model;
5. retrieved reference photos;
6. change score;
7. every candidate blob with its checks;
8. the verdict, plus an answer key for the examples.

Under the hood, `roi/trace.py` runs exactly the same code as `predict.py`. A test checks that the demo's mask
and verdict match `process_pair()`. `demo/app.py` (Flask) streams the steps with server-sent events and runs
one analysis at a time, about 15 s per pair. Uploads are processed in memory and resized to 2048 px wide.
The bundled examples are generated validation pairs built from the public MPI-PCB data.

## How it works

The reference and query are **different photographs** of the board, not one image re-warped. Tall parts
(connectors, capacitors, heatsink) shift by parallax, and the side faces and shadows of ICs differ. So a
pixel difference is useless. The pipeline (`roi/pipeline.py`):

1. **Align** (`align.py`): SIFT + Lowe ratio test + RANSAC homography on CLAHE-equalised images at
   1024 px. If that gives fewer than 40 inliers (over-exposed or blurred queries), it retries with 20,000
   lower-contrast features and keeps the better fit. Implausible fits (a corner moving by more than 40% of
   the diagonal, or extreme scale) are rejected. Then ECC refinement (rejected if it drifts more than 8 px).
   The reference is warped into query coordinates.
2. **Valid region** (`validity.py`): warp support, minus black homography fill (dark pixels connected
   to the border), minus **synthetic occluders**: large, perfectly flat, low-saturation, rectangular regions.
   Large saturated **glare** blobs are excluded from the change evidence.
3. **Colour normalisation** (`photometric.py`), used only by the colour-based "bare board" check:
   - the reference is white-balanced (its brightest low-saturation pixels, i.e. labels and solder, become
     grey), because some reference photos have a natural warm cast;
   - the query's colours are histogram-matched to it per channel, which undoes casts, contrast and gamma;
   - a low-frequency gain map then removes brightness gradients.
4. **Parallax model** (`parallax.py`, plane + parallax). After the board-plane alignment, a point at
   another height shifts along the line through one point, the **epipole**:
   `x_ref − x_query ≈ γ·(x·e_w − e_xy)`, where only γ depends on its height.
   - Mutual SIFT matches between the query and the warped reference that the plane doesn't explain
     (residual 4–120 px) are collected.
   - RANSAC plus least squares on their residual lines gives the epipole. The γ percentiles give the
     shift range, bounded by the shifts actually observed times 1.25. A badly conditioned epipole
     therefore can't extrapolate to shifts nobody measured.
   - If there are fewer than 20 consistent matches (or fewer than 40% of the total), the pair falls back
     to a ±16 px square search. Today that's 4 of 16 pairs.
5. **Extra references** (`refpool.py`). MPI-PCB's unmodified photos show the board under many viewpoints
   and lightings, so a shadow or tall-part view that one reference can't explain is often normal in another
   photo.
   - The query is warped into the dataset's common frame and turned into an equalised thumbnail, which is
     insensitive to colour, contrast and gamma changes.
   - The 3 most similar photos are retrieved from a pool of 279 unmodified `train/good` photos. The pool
     excludes every validation/test photo and near-duplicates (similarity > 0.9).
   - Each retrieved photo is aligned to the query like the provided reference.
   - A pixel's change score is the **minimum over all references**: a patch counts as changed only if no
     unmodified photo explains it, and no unmodified photo contains a real modification.
6. **Change score** (`diff.py`), at half resolution:
   - match sharpness (blur the sharper image), remove lighting gradients (L / local mean,
     a/b minus local mean);
   - joint patch dissimilarity `(1 − ZNCC)/2 + w_L·|ΔL̄| + w_c·|Δab̄|`. ZNCC covers texture and is invariant
     to brightness and contrast; the patch-mean terms cover appearance (a black chip versus green board is
     flat in both images);
   - each pixel searches only the shifts its parallax band allows: a thin wedge along its parallax
     direction over its shift range, plus a ±3 px disc for alignment error. This runs tile by tile, so only
     reachable shifts are evaluated;
   - a patch counts as changed if **either image's content can't be explained** by the other within that
     band (`direction_combine="max"`). The older rule ("min", both directions must fail) breaks with long
     ranges: the bare board around an added chip always finds bare board nearby, so the change cancels
     out. `tests/test_diff.py` demonstrates this.
7. **Blobs** (`postprocess.py`): threshold (0.8) → close → **open with r=15 px**, which erases thin strips
   along component edges. Each remaining component must then:
   - be **compact** (aspect ≤ 2.5, fill ≥ 0.5, 2k–30k px²);
   - be an **isolated anomaly**: its mean score is at least 0.45 above a ring around it;
   - **differ in substance**: the fraction of bare green board (hue 25–100, saturation ≥ 40, on the
     colour-normalised images) differs by at least 0.5 between the two images. A component is present in
     one image and absent in the other; parallax mixes the same component and board in both.

   All sizes are scaled by the query's view scale (from the homography) when it differs from 1 by more
   than 5%, so zoomed-out views keep their chips.
8. `has_change` = the strongest kept blob (area × ring contrast) is at least 2000.

All thresholds live in `roi/config.py`. `tune.py` compares variants and grid-searches thresholds on one
or more labelled sets (development plus validation), scoring pairs in parallel. It refuses to run on the
hold-out test set.

## Results

`evaluate.py` scores pixels only inside the ground-truth `valid_mask`. The organizers haven't published the
metric yet, so pixel F1/IoU plus `has_change` accuracy is our guess at it. There are three sets:
- **development:** the organizers' 16 labelled pairs;
- **validation:** 48 generated pairs, used to choose improvements (`tools/make_holdout.py --prefix val`);
- **test:** 32 generated pairs from photos never used in development or validation, scored only to
  measure the final pipeline (see the hold-out section below).

| current pipeline | development (16) | validation (48) | **test (32)** |
|---|---|---|---|
| `has_change` accuracy | 0.938 | 0.938 | **0.906** (29/32) |
| `has_change` precision / recall | 1.00 / 0.90 | 0.97 / 0.93 | 0.95 / 0.90 |
| pixel micro F1 / IoU | 0.660 / 0.492 | 0.609 / 0.437 | **0.637 / 0.468** |
| pixel macro F1 / IoU (changed pairs) | 0.612 / 0.485 | 0.601 / — | **0.590 / 0.461** |

All three sets agree, so these numbers reflect what to expect on similar unseen pictures. On the
development set, a few no-change pairs may have their source photo in the reference pool (their sources
are unknown), so validation and test are the trustworthy measures. There, every source photo is
excluded from the pool by filename, and a per-pair leak check confirmed it.

**Compared with the dataset paper** (de Oliveira et al., 2023: IoU 0.677, segmentation F 0.811 with deep
autoencoders trained on 1,518 photos): those numbers are on 6 crop regions that each contain a
modification, on registered photos without synthetic perturbations, with the **best threshold chosen on
the test set itself**. Ours are full images, including no-change pairs, with synthetic warps, colour casts,
blur and occluders, and thresholds fixed beforehand on validation. The paper's PaDiM baseline scored
IoU 0.507 under its protocol.

How the score evolved on the development set: naive pixel difference gave F1 0.03 → ZNCC with shift
search 0.03 → plus appearance terms 0.15 → plus ring contrast 0.29 → plus board-substance check 0.34 →
plus parallax-constrained search 0.375.

Rounds 2 and 3 were chosen on development plus validation (64 pairs, thresholds
re-tuned for each variant):

| step | pixel F1 (micro / macro) | `has_change` |
|---|---|---|
| parallax pipeline (start of round 2) | 0.278 / 0.324 | 0.719 |
| + colour matching (histogram + gradient) | 0.343 / 0.372 | 0.797 |
| + robust alignment (retry, plausibility check) | 0.356 / 0.372 | 0.812 |
| + scale-aware blob sizes | 0.359 / 0.396 | 0.828 |
| + reference white balance, widened board range | 0.349 / 0.413 | 0.844 |
| **+ 3 extra references from the unmodified-photo pool (round 3)** | **0.621 / 0.604** | **0.938** |
| (+ 6 extra references instead) | 0.596 / 0.581 | 0.938 |

Effect of the parallax search (round 1, development set, thresholds re-tuned per variant):

| search | micro F1 | macro F1 | `has_change` acc |
|---|---|---|---|
| ±16 px square, "min" rule | 0.323 | 0.361 | 0.875 |
| parallax band, "min" rule | 0.272 | 0.242 | 0.875 |
| parallax band (constant range), "max" rule | 0.355 | 0.388 | 0.875 |
| **parallax band (γ model, bounded), "max" rule** | **0.375** | **0.397** | **0.875** |

## Hold-out evaluation (unseen pictures)

All thresholds and design choices were developed on the 16 labelled pairs. A leave-one-pair-out
check picks identical thresholds in all 16 folds, so the tuning itself isn't fitted to particular
pairs. That check can't measure **design overfitting**, though: choices made by looking at failures
on those same pairs. To measure that, we built a hold-out set of 32 new pairs and scored the
**frozen** pipeline on it once.

How the hold-out set is built (`tools/`, reproducible with the same seed):
1. `fetch.py` reads only the needed files from the public MPI-PCB zip (Zenodo 8213098, CC BY 4.0)
   via HTTP range requests, into `data_cache/`.
2. `identify_sources.py` finds which modified photos the organizers' pairs could have come from. It
   excludes every top-3 candidate (28 of 55), leaving 27 unseen modified photos. Unmodified photos are
   random `train/good` images, checked not to duplicate any labelled reference.
3. `make_holdout.py` builds the pairs like the organizers did:
   - the reference is an unmodified photo;
   - the query is warped, colour/contrast/gamma-shifted, given a brightness gradient, sometimes blurred,
     and sometimes occluded by a grey rectangle;
   - the change mask is the source mask (inverted in MPI-PCB) warped the same way;
   - perturbation ranges were **measured on the 16 labelled pairs**;
   - 8 pairs per category; `sources_audit.json` records every pair's sources and parameters.

```bash
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --pattern "original_aligned/test/defect/*" \
    --pattern "original_aligned/ground_truth/defect/*mask2.jpg"
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --sample 48 --sample-pattern "original_aligned/train/good/*" --seed 2026
.venv/bin/python -I tools/identify_sources.py data_cache/mpi_pcb
.venv/bin/python -I tools/make_holdout.py --cache data_cache/mpi_pcb --out holdout --seed 7 --per-category 8 \
    --good-pool tools/pools/test_good.txt
.venv/bin/python predict.py --data holdout --inputs holdout/inputs.json --out predictions_holdout
.venv/bin/python evaluate.py --data holdout --pred predictions_holdout
```

The test set has been scored once after each round: round 1 (which revealed design overfitting), round 2
and round 3. No round was tuned on it; rounds 2 and 3 were developed only on development plus validation.

| test set (32 unseen pairs) | round 1 | round 2 | **round 3 (final)** |
|---|---|---|---|
| `has_change` accuracy | 0.750 | 0.750 | **0.906** (29/32; 95% CI ≈ 0.76–0.97) |
| `has_change` precision / recall | 0.77 / 0.85 | 0.75 / 0.90 | 0.95 / 0.90 |
| pixel micro F1 / IoU | 0.269 / 0.155 | 0.355 / 0.215 | **0.637 / 0.468** |
| pixel macro F1 / IoU (changed pairs) | 0.296 / 0.215 | 0.414 / 0.295 | **0.590 / 0.461** |
| valid-mask IoU | 0.966 | 0.968 | 0.968 |

| test category (final) | n | `has_change` acc | micro F1 |
|---|---|---|---|
| physical_change | 8 | 1.00 | 0.68 |
| apparent_change | 8 | 0.88 | n/a |
| limited_visibility | 8 | 0.88 | 0.54 |
| physical_and_apparent | 8 | 0.88 | 0.65 |

**Reading it:** round 2 improved localisation but not the yes/no answer. Its remaining errors were false
alarms from shadows and tall parts that a single reference can't explain. Round 3's extra references fix
exactly that: false-positive pixels fall by about 84% on validation, which also lets a lower threshold
find more of each real change. Retrieved references are logged per pair (`extra_refs` in
`predictions.json`); the leak check found none from the validation or test sets.

Caveats: the generator approximates the organizers' perturbations, so the real jury set may be easier
or harder. Only two modification layouts exist in MPI-PCB, so the hold-out tests new photos and
perturbations, not new kinds of change. The test pairs must not be used for tuning, or they stop
measuring generalisation. It has now been looked at three times; a further round of changes should be
checked on a freshly generated test set (only 7 unused modified photos remain, so some would be reused
with new perturbations).

Validation set (used for development decisions; shares no photo with the test set):

```bash
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --sample 90 --sample-pattern "original_aligned/train/good/*" --seed 2027
.venv/bin/python -I tools/make_holdout.py --cache data_cache/mpi_pcb --out validation --seed 11 --per-category 12 \
    --prefix val --good-pool tools/pools/val_good.txt --defect-pool any --exclude-audit holdout/sources_audit.json
.venv/bin/python tune.py --data REalityOrIlusion --data validation --variant "" --variant "scale_aware_sizes=false"
```

`tools/pools/` pins the photo pool of each set, so adding photos to the cache never changes an existing set.

## Tried and not adopted

- **Per-image adaptive board-colour model**, in place of the fixed green/teal hue range used by the
  "bare board in one image" check. It used white balance, chromaticity and relative lightness, with the
  board taken as the greenest k-means cluster, refined by robust Mahalanobis trimming. It handles colour
  casts on synthetic data, but on the real photos it absorbs desaturated chip tops into the board.
  End to end it halved pixel F1 (0.375 → 0.178), so the fixed range stays.
- **Splitting merged blobs** by multi-scale opening: of the 6 chips lost by merging with a neighbour,
  only 1 separated cleanly. Fragments of large false regions (capacitor, heatsink) passed every check,
  so it found 2 more chips but added 6 false blobs, with no gain in pixel F1.
- **Blob-level texture verification** (does a blob's high-pass texture reappear nearby in the other
  image?): real and false blobs score alike (median ZNCC 0.20 vs 0.23), so it can't separate them.
- **Colour-matched query inside the change score** (not just the board check): worse (objective 0.895
  vs 0.949).
- **Sum of blob scores for `has_change`** (instead of the strongest blob): neutral overall; it helped
  development and hurt validation.
- **Measuring the board difference on the blob's eroded core** (`board_core_erode_px`, default 0):
  8–12 px gives `has_change` 15/16 instead of 14/16, but pixel F1 drops to 0.346. Worth switching on
  if the official metric turns out to be image-level only.

## Known limitations

- **The extra-reference pool comes from the same public dataset as the jury's pairs.** The hackathon rules
  allow this (unmodified `train/good` photos only), but if a jury pair's own source photo happens to be in
  the pool, that pair becomes easier. Validation and test exclude their sources, so their numbers aren't
  affected.
- **Speed:** about 15–25 s per pair (3 extra alignments and scoring passes). `ref_pool_k=0` gives the
  single-reference pipeline at about 5–7 s per pair.
- **Without the pool** (`data_cache/ref_pool.npz` missing), the pipeline warns and falls back to one
  reference, with the round-2 accuracy.
- Remaining errors include extreme zoomed-out views, self-occlusion of very tall parts, and changes that
  are mostly hidden by an occluder.
- The wire change is thin, so the strip-removing opening deliberately drops it.
- The generated validation and test sets approximate the organizers' perturbations; the jury set may be
  easier or harder.

## Layout

```
roi/        config, io, align, photometric, refpool, parallax, validity, diff, postprocess, pipeline,
            metrics, evaluation, trace, debug
predict.py  evaluate.py  tune.py
demo/       live demo web app (app.py, static/, examples/)
docs/       the full explanation PDF and the scripts that build it
tools/      remote_zip, fetch, identify_sources, make_holdout (validation/test generation),
            build_ref_pool (extra-reference pool), pools/
tests/      synthetic alignment/occlusion/shape tests, colour matching and white balance, epipole fitting
            and band geometry, square-vs-band search equivalence, generator consistency, metrics, I/O,
            demo trace and web app
```

Data: MPI-PCB Dataset, de Oliveira, Nassu, Wehrmeister (2023), CC BY 4.0. See `REalityOrIlusion/SOURCE.txt`.
