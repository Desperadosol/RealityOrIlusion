# Reality or Illusion: PCB change detection

For each reference/query pair of PCB photos (MPI-PCB dataset, modified by the organizers), predict
**where the board physically changed** (`change_mask`, in query coordinates) and **whether it changed**
(`has_change`). Changes that only look real must be ignored: viewpoint/homography, lighting, glare and
synthetic grey occluders.

Classical computer vision on the CPU only (OpenCV + NumPy). No training, about 5–7 s per pair.

## Quick start

The organizers' data isn't in this repository. Put their folder at `REalityOrIlusion/` (with `inputs.json`,
`ground_truth.json`, `pairs/`, `ground_truth/`) next to `predict.py`.

```bash
uv venv && uv pip install -r requirements.txt

# predict (writes predictions/<id>/{change_mask,valid_mask}.png and predictions/predictions.json)
.venv/bin/python predict.py --data REalityOrIlusion --inputs REalityOrIlusion/inputs.json --out predictions

# optional: 2x2 debug panels (query | warped ref | score | pred vs GT)
.venv/bin/python predict.py --data REalityOrIlusion --inputs REalityOrIlusion/inputs.json --out predictions \
    --debug --gt REalityOrIlusion/ground_truth.json

# score against the labels
.venv/bin/python evaluate.py --data REalityOrIlusion --pred predictions

# tests (94% coverage of roi/)
.venv/bin/pytest --cov=roi
```

For a hidden or jury set, point `--data` and `--inputs` at it. Paths in the manifest are resolved relative to `--data`.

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
5. **Change score** (`diff.py`), at half resolution:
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
6. **Blobs** (`postprocess.py`): threshold (1.0) → close → **open with r=15 px**, which erases thin strips
   along component edges. Each remaining component must then:
   - be **compact** (aspect ≤ 2.5, fill ≥ 0.5, 2k–30k px²);
   - be an **isolated anomaly**: its mean score is at least 0.45 above a ring around it;
   - **differ in substance**: the fraction of bare green board (hue 25–100, saturation ≥ 40, on the
     colour-normalised images) differs by at least 0.5 between the two images. A component is present in
     one image and absent in the other; parallax mixes the same component and board in both.

   All sizes are scaled by the query's view scale (from the homography) when it differs from 1 by more
   than 5%, so zoomed-out views keep their chips.
7. `has_change` = the strongest kept blob (area × ring contrast) is at least 3000.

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
| `has_change` accuracy | 0.875 | 0.854 | **0.750** |
| `has_change` precision / recall | 0.83 / 1.00 | 0.87 / 0.90 | 0.75 / 0.90 |
| pixel micro F1 | 0.332 | 0.355 | **0.355** |
| pixel macro F1 (changed pairs) | 0.386 | 0.423 | **0.414** |

Validation and test agree closely at pixel level, so these numbers reflect what to expect on similar
unseen pictures. Development F1 is a little lower than when thresholds were fitted to those 16 pairs
alone (0.375), because they are now chosen over 64 pairs.

How the score evolved on the development set: naive pixel difference gave F1 0.03 → ZNCC with shift
search 0.03 → plus appearance terms 0.15 → plus ring contrast 0.29 → plus board-substance check 0.34 →
plus parallax-constrained search 0.375.

The second round of improvements was chosen on development plus validation (64 pairs, thresholds
re-tuned for each variant):

| step | pixel F1 (micro / macro) | `has_change` |
|---|---|---|
| parallax pipeline (start of round 2) | 0.278 / 0.324 | 0.719 |
| + colour matching (histogram + gradient) | 0.343 / 0.372 | 0.797 |
| + robust alignment (retry, plausibility check) | 0.356 / 0.372 | 0.812 |
| + scale-aware blob sizes | 0.359 / 0.396 | 0.828 |
| + reference white balance, widened board range | 0.349 / 0.413 | 0.844 |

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

The test set has been scored twice: once with the round-1 pipeline, which revealed design overfitting,
and once with the final pipeline after round 2. Round 2 was developed only on development plus
validation.

| test set (32 unseen pairs) | round 1 | **final** |
|---|---|---|
| `has_change` accuracy | 24/32 = 0.75 | **24/32 = 0.75** (95% CI ≈ 0.58–0.87) |
| `has_change` precision / recall | 0.77 / 0.85 | 0.75 / 0.90 |
| pixel micro F1 | 0.269 | **0.355** (+32%) |
| pixel macro F1 (changed pairs) | 0.296 | **0.414** (+40%) |
| valid-mask IoU | 0.966 | 0.968 |

| test category (final) | n | `has_change` acc | micro F1 |
|---|---|---|---|
| physical_change | 8 | 1.00 | 0.42 |
| apparent_change | 8 | 0.62 | n/a |
| limited_visibility | 8 | 0.62 | 0.35 |
| physical_and_apparent | 8 | 0.75 | 0.43 |

**Reading it:** round 2 made change localisation much better on unseen pictures (pixel F1 +32–40%,
matching the validation gains), but not the yes/no answer. Three pairs were fixed (018, 025, 029) and
three new false alarms appeared (019, 023, 031). Six of the eight remaining `has_change` errors are
**false alarms on no-change pairs** with strong colour casts or blur, mostly blobs at shadows of tall
parts. The others are 010 (the chips are found, F1 0.66, but the image score stays under the threshold)
and 028 (the extreme zoomed-out view).

Caveats: the generator approximates the organizers' perturbations, so the real jury set may be easier
or harder. Only two modification layouts exist in MPI-PCB, so the hold-out tests new photos and
perturbations, not new kinds of change. The test pairs must not be used for tuning, or they stop
measuring generalisation. A further round of changes should be checked on a freshly generated test set
(only 7 unused modified photos remain, so some would be reused with new perturbations).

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

- **False alarms on no-change pairs** dominate the remaining `has_change` errors. Typical causes are deep
  shadows of tall parts (heatsink, capacitors, connectors) cast by the hard light in many MPI-PCB photos,
  and strongly cast or blurred queries. Shadowed board looks like a dark component to every check.
- **Self-occlusion of very tall parts:** one camera sees a capacitor's side, the other only its top, so
  no shift explains it.
- **References shot much closer to the board:** parallax of about 55 px, about the size of a DIP-8 chip,
  lets a missing chip be "explained" by a neighbouring IC within the band.
- **Extreme zoomed-out views** (scale about 0.65) are still missed, even with scale-aware sizes.
- `has_change` uses the strongest blob, so changes made of several small blobs can stay under the
  threshold even when they are localised correctly.
- The wire change is thin, so the strip-removing opening deliberately drops it.
- The generated validation and test sets approximate the organizers' perturbations. The jury set may be
  easier or harder.

## Layout

```
roi/        config, io, align, photometric, parallax, validity, diff, postprocess, pipeline, metrics,
            evaluation, debug
predict.py  evaluate.py  tune.py
tools/      remote_zip, fetch, identify_sources, make_holdout (validation/test generation), pools/
tests/      synthetic alignment/occlusion/shape tests, colour matching and white balance, epipole fitting
            and band geometry, square-vs-band search equivalence, generator consistency, metrics, I/O
```

Data: MPI-PCB Dataset, de Oliveira, Nassu, Wehrmeister (2023), CC BY 4.0. See `REalityOrIlusion/SOURCE.txt`.
