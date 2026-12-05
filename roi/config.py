"""All tunable thresholds for the change-detection pipeline, in one place."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- alignment ---
    match_max_side: int = 1024          # images are downscaled to this for feature matching
    sift_features: int = 8000
    lowe_ratio: float = 0.75
    ransac_reproj_px: float = 3.0
    min_inliers: int = 15
    sift_contrast: float = 0.04         # OpenCV's default SIFT contrast threshold
    align_retry_below: int = 40         # retry with more/weaker features when fewer inliers than this
    retry_sift_features: int = 20000
    retry_sift_contrast: float = 0.02
    max_corner_shift_frac: float = 0.4  # reject homographies moving a corner by > this x image diagonal
    ecc_refine: bool = True
    ecc_max_side: int = 1024
    ecc_iterations: int = 60
    ecc_eps: float = 1e-5

    # --- validity (occlusion / glare / borders) ---
    black_level: int = 12               # query pixels darker than this (all channels) are fill
    flat_std_window: int = 15
    flat_std_thresh: float = 2.0        # local std of a synthetic grey box is ~0
    flat_min_rectangularity: float = 0.85  # occluders are axis-aligned rectangles
    flat_min_area_frac: float = 0.005
    glare_level: int = 250
    glare_dilate_px: int = 7
    glare_min_area: int = 400
    border_erode_px: int = 6
    board_hue_min: int = 25             # OpenCV hue (0-180): green..teal PCB substrate
    board_hue_max: int = 100
    board_sat_min: int = 40

    # --- photometric matching of the query to the reference ---
    colour_match: str = "histogram+gradient"          # "none", "histogram" or "histogram+gradient"
    colour_match_sigma: float = 120.0   # full-res px, scale of the gradient gain map
    colour_match_score: bool = False    # also feed the colour-matched query to the change score
    white_balance_ref: bool = True      # white-balance the reference before colour checks

    # --- extra references retrieved from a pool of unmodified photos ---
    ref_pool_index: str = "data_cache/ref_pool.npz"  # built by tools/build_ref_pool.py; missing/"" = disabled
    ref_pool_k: int = 3                 # number of extra references per query (0 = disabled)
    ref_pool_max_similarity: float = 0.90  # skip near-duplicates of the query's own source photo
    ref_pool_exclude: str = ""          # file listing pool photos that must not be used

    # --- difference (ZNCC patch matching) ---
    diff_scale: float = 0.5             # matching runs at half resolution
    ncc_window: int = 15                # patch size at diff_scale
    search_radius: int = 8              # +/- square search at diff_scale when no parallax model fits
    ncc_reg: float = 0.5                # makes flat-vs-flat patches count as similar
    illum_sigma: float = 60.0           # full-res px; scale of lighting variation removed
    weight_lum: float = 0.25            # weight of patch-mean luminance difference
    weight_chroma: float = 1.0         # weight of patch-mean chroma difference
    score_blur_sigma: float = 2.0
    direction_combine: str = "max"      # "min" or "max" of forward/reverse best-match dissimilarity

    # --- parallax-constrained search (plane + parallax) ---
    use_parallax: bool = True
    parallax_ratio: float = 0.75            # Lowe ratio for off-plane matches (mutual check on top)
    parallax_min_residual_px: float = 4.0   # full res; smaller residuals are on the plane
    parallax_max_residual_px: float = 120.0
    parallax_angle_tol_deg: float = 6.0     # residual must point along the epipolar line
    parallax_ransac_iters: int = 1000
    parallax_min_inliers: int = 20
    parallax_min_inlier_ratio: float = 0.4
    parallax_range_percentile: float = 3.0  # gamma range = [p, 100-p] percentiles over inlier matches
    parallax_margin_px: float = 6.0         # full res, added on both ends of each pixel's shift range
    parallax_max_px: float = 80.0           # full res, cap on any pixel's shift
    parallax_extrapolation: float = 1.25    # pixel's shift range <= this x the range observed on matches
    parallax_perp_tol: float = 1.5          # diff_scale px, band half-width at t = 0
    parallax_angle_slack: float = 0.07      # band widening per px along it (~4 degrees)
    parallax_iso_radius: float = 3.0        # diff_scale px, direction-free tolerance
    parallax_tile: int = 128                # diff_scale px, tile size for the constrained search

    # --- post-processing ---
    score_thresh: float = 0.8
    close_px: int = 5
    open_px: int = 15                   # erases strips thinner than ~2*open_px (parallax edges)
    min_component_area: int = 2000      # pixels at full resolution (2048x1408)
    max_component_area: int = 30000     # a single component; larger blobs are structural
    max_aspect: float = 2.5
    min_fill: float = 0.5
    ring_gap_px: int = 10
    ring_px: int = 40                   # ring between ring_gap_px and ring_px around each blob
    min_ring_contrast: float = 0.45     # blob mean score minus ring mean score
    min_board_diff: float = 0.5         # |board fraction in query - in reference| inside the blob
    board_core_erode_px: int = 0        # measure the board difference on the blob eroded by this much
    final_dilate_px: int = 8
    scale_aware_sizes: bool = True      # scale blob sizes by the query's view scale (zoomed views)
    scale_aware_min_change: float = 0.05  # ...only when the scale differs from 1 by more than this
    has_change_min_score: float = 2000.0  # threshold on the image score (see has_change_rule)
    has_change_rule: str = "max"        # image score = "max" or "sum" of kept blobs' area x ring contrast
