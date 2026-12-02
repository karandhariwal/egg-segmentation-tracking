"""Classical OpenCV egg segmentation pipeline (Phase 3 / Task 2).

Uses purely classical image processing (color-space conversion, smoothing,
thresholding, morphological filtering, optional watershed splitting, and contour
geometry scoring) with zero learned segmentation models.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps
from scipy import ndimage

logger = logging.getLogger(__name__)

VALID_BLUR_METHODS: frozenset[str] = frozenset({"none", "gaussian", "median", "bilateral"})
VALID_CHANNELS: frozenset[str] = frozenset(
    {
        "gray",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "hsv_v_low_sat",
        "lab_l",
        "lab_a",
        "lab_b",
        "lab_l_low_chroma",
        "ycrcb_y",
        "ycrcb_cr",
        "ycrcb_cb",
        "bgr_b",
        "bgr_g",
        "bgr_r",
    }
)
VALID_THRESHOLD_METHODS: frozenset[str] = frozenset(
    {"otsu", "triangle", "adaptive_gaussian", "adaptive_mean"}
)
VALID_POLARITIES: frozenset[str] = frozenset({"bright", "dark", "auto_border"})


class ClassicalConfigError(ValueError):
    """Raised when a classical segmentation YAML configuration is invalid."""


@dataclass(frozen=True)
class PreprocessConfig:
    """Smoothing and optional CLAHE contrast-enhancement settings."""

    blur_method: str = "gaussian"
    blur_ksize: int = 5
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8


@dataclass(frozen=True)
class ThresholdConfig:
    """Color-channel extraction and thresholding configuration."""

    channel: str = "gray"
    method: str = "otsu"
    polarity: str = "auto_border"
    adaptive_block_size: int = 51
    adaptive_c: float = 2.0


@dataclass(frozen=True)
class MorphologyConfig:
    """Morphological cleanup and hole-filling parameters."""

    open_ksize: int = 5
    open_iterations: int = 1
    close_ksize: int = 7
    close_iterations: int = 1
    fill_holes: bool = True


@dataclass(frozen=True)
class WatershedConfig:
    """Optional distance-transform watershed splitting for touching eggs."""

    enabled: bool = False
    dist_ratio_thresh: float = 0.45
    min_peak_distance: int = 25


@dataclass(frozen=True)
class CandidateScoringWeights:
    """Relative weights for ranking admissible classical egg candidates."""

    centrality: float = 0.35
    area_plausibility: float = 0.20
    solidity: float = 0.20
    ellipse_likeness: float = 0.25


@dataclass(frozen=True)
class CandidateFilterConfig:
    """Geometric admissibility bounds and ideal target ranges."""

    min_area_fraction: float = 0.015
    max_area_fraction: float = 0.65
    ideal_area_min: float = 0.04
    ideal_area_max: float = 0.38
    min_solidity: float = 0.75
    min_aspect_ratio: float = 1.00
    max_aspect_ratio: float = 2.60
    ideal_aspect_min: float = 1.10
    ideal_aspect_max: float = 1.75
    min_ellipse_iou: float = 0.65
    max_border_touch_fraction: float = 0.40
    min_total_score: float = 0.35
    weights: CandidateScoringWeights = field(default_factory=CandidateScoringWeights)


@dataclass(frozen=True)
class ClassicalPipelineConfig:
    """Complete config-driven classical OpenCV segmentation specification."""

    name: str = "baseline_gray_otsu"
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    watershed: WatershedConfig = field(default_factory=WatershedConfig)
    candidates: CandidateFilterConfig = field(default_factory=CandidateFilterConfig)


@dataclass(frozen=True)
class ClassicalInstance:
    """One extracted region candidate with geometry metrics and suitability score."""

    candidate_index: int
    mask: np.ndarray
    area_px: int
    area_fraction: float
    bbox_xyxy: tuple[int, int, int, int]
    centroid_xy: tuple[float, float]
    normalized_center_distance: float
    solidity: float
    aspect_ratio: float
    ellipse_iou: float
    border_touch_fraction: float
    centrality_score: float
    area_score: float
    solidity_score: float
    ellipse_score: float
    total_score: float
    valid: bool
    rejection_reasons: tuple[str, ...]
    appearance_features: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class ClassicalSegmentationResult:
    """Output of running the classical pipeline on a single RGB/BGR image."""

    selected_mask: np.ndarray
    selected_instance: ClassicalInstance | None
    admissible_instances: tuple[ClassicalInstance, ...]
    all_candidates: tuple[ClassicalInstance, ...]
    binary_foreground: np.ndarray
    chosen_polarity: str
    failure_reason: str | None


@dataclass(frozen=True)
class MultiInstanceExtractionResult:
    """Output of tracking-mode multi-instance extraction on a single video frame."""

    instances: tuple[ClassicalInstance, ...]
    all_candidates: tuple[ClassicalInstance, ...]
    binary_foreground: np.ndarray
    chosen_polarity: str


def validate_classical_config(cfg: ClassicalPipelineConfig) -> ClassicalPipelineConfig:
    """Validate classical segmentation config values and raise `ClassicalConfigError`."""
    if not cfg.name.strip():
        raise ClassicalConfigError("Pipeline config 'name' must be non-empty.")

    if cfg.preprocess.blur_method not in VALID_BLUR_METHODS:
        raise ClassicalConfigError(
            f"Unsupported blur_method {cfg.preprocess.blur_method!r}; "
            f"expected one of {sorted(VALID_BLUR_METHODS)}."
        )
    if cfg.preprocess.blur_method != "none" and (
        cfg.preprocess.blur_ksize < 3 or cfg.preprocess.blur_ksize % 2 == 0
    ):
        raise ClassicalConfigError(
            f"blur_ksize must be an odd integer >= 3; got {cfg.preprocess.blur_ksize}."
        )
    if cfg.preprocess.clahe_clip_limit <= 0:
        raise ClassicalConfigError("clahe_clip_limit must be > 0.")
    if cfg.preprocess.clahe_grid_size < 2:
        raise ClassicalConfigError("clahe_grid_size must be >= 2.")

    if cfg.threshold.channel not in VALID_CHANNELS:
        raise ClassicalConfigError(
            f"Unsupported channel {cfg.threshold.channel!r}; "
            f"expected one of {sorted(VALID_CHANNELS)}."
        )
    if cfg.threshold.method not in VALID_THRESHOLD_METHODS:
        raise ClassicalConfigError(
            f"Unsupported threshold method {cfg.threshold.method!r}; "
            f"expected one of {sorted(VALID_THRESHOLD_METHODS)}."
        )
    if cfg.threshold.polarity not in VALID_POLARITIES:
        raise ClassicalConfigError(
            f"Unsupported polarity {cfg.threshold.polarity!r}; "
            f"expected one of {sorted(VALID_POLARITIES)}."
        )
    if cfg.threshold.adaptive_block_size < 3 or cfg.threshold.adaptive_block_size % 2 == 0:
        raise ClassicalConfigError("adaptive_block_size must be an odd integer >= 3.")

    if cfg.morphology.open_ksize < 0 or cfg.morphology.close_ksize < 0:
        raise ClassicalConfigError("Morphology kernel sizes must be >= 0.")
    if cfg.morphology.open_iterations < 0 or cfg.morphology.close_iterations < 0:
        raise ClassicalConfigError("Morphology iterations must be >= 0.")

    if not 0.0 < cfg.watershed.dist_ratio_thresh < 1.0:
        raise ClassicalConfigError("watershed.dist_ratio_thresh must be in (0, 1).")
    if cfg.watershed.min_peak_distance < 1:
        raise ClassicalConfigError("watershed.min_peak_distance must be >= 1.")

    cand = cfg.candidates
    if not 0.0 < cand.min_area_fraction < cand.max_area_fraction <= 1.0:
        raise ClassicalConfigError("Invalid min/max area_fraction bounds.")
    if not 0.0 <= cand.min_solidity <= 1.0:
        raise ClassicalConfigError("min_solidity must be in [0, 1].")
    if cand.min_aspect_ratio < 1.0 or cand.max_aspect_ratio < cand.min_aspect_ratio:
        raise ClassicalConfigError("Invalid min/max aspect_ratio bounds.")
    if not 0.0 <= cand.min_ellipse_iou <= 1.0:
        raise ClassicalConfigError("min_ellipse_iou must be in [0, 1].")
    if not 0.0 <= cand.max_border_touch_fraction <= 1.0:
        raise ClassicalConfigError("max_border_touch_fraction must be in [0, 1].")

    w = cand.weights
    weight_vals = [w.centrality, w.area_plausibility, w.solidity, w.ellipse_likeness]
    if any(val < 0.0 for val in weight_vals) or sum(weight_vals) <= 0.0:
        raise ClassicalConfigError("Candidate scoring weights must be >= 0 and sum to > 0.")

    return cfg


def classical_config_from_dict(raw: dict[str, Any]) -> ClassicalPipelineConfig:
    """Build and validate a `ClassicalPipelineConfig` from a raw mapping."""
    if not isinstance(raw, dict):
        raise ClassicalConfigError("Classical config must be a YAML mapping.")

    pre_raw = raw.get("preprocess", {}) or {}
    thr_raw = raw.get("threshold", {}) or {}
    morph_raw = raw.get("morphology", {}) or {}
    ws_raw = raw.get("watershed", {}) or {}
    cand_raw = raw.get("candidates", {}) or {}
    weights_raw = cand_raw.get("weights", {}) or {}

    cfg = ClassicalPipelineConfig(
        name=str(raw.get("name", "baseline_gray_otsu")),
        preprocess=PreprocessConfig(
            blur_method=str(pre_raw.get("blur_method", "gaussian")),
            blur_ksize=int(pre_raw.get("blur_ksize", 5)),
            clahe_enabled=bool(pre_raw.get("clahe_enabled", False)),
            clahe_clip_limit=float(pre_raw.get("clahe_clip_limit", 2.0)),
            clahe_grid_size=int(pre_raw.get("clahe_grid_size", 8)),
        ),
        threshold=ThresholdConfig(
            channel=str(thr_raw.get("channel", "gray")),
            method=str(thr_raw.get("method", "otsu")),
            polarity=str(thr_raw.get("polarity", "auto_border")),
            adaptive_block_size=int(thr_raw.get("adaptive_block_size", 51)),
            adaptive_c=float(thr_raw.get("adaptive_c", 2.0)),
        ),
        morphology=MorphologyConfig(
            open_ksize=int(morph_raw.get("open_ksize", 5)),
            open_iterations=int(morph_raw.get("open_iterations", 1)),
            close_ksize=int(morph_raw.get("close_ksize", 7)),
            close_iterations=int(morph_raw.get("close_iterations", 1)),
            fill_holes=bool(morph_raw.get("fill_holes", True)),
        ),
        watershed=WatershedConfig(
            enabled=bool(ws_raw.get("enabled", False)),
            dist_ratio_thresh=float(ws_raw.get("dist_ratio_thresh", 0.45)),
            min_peak_distance=int(ws_raw.get("min_peak_distance", 25)),
        ),
        candidates=CandidateFilterConfig(
            min_area_fraction=float(cand_raw.get("min_area_fraction", 0.015)),
            max_area_fraction=float(cand_raw.get("max_area_fraction", 0.65)),
            ideal_area_min=float(cand_raw.get("ideal_area_min", 0.04)),
            ideal_area_max=float(cand_raw.get("ideal_area_max", 0.38)),
            min_solidity=float(cand_raw.get("min_solidity", 0.75)),
            min_aspect_ratio=float(cand_raw.get("min_aspect_ratio", 1.00)),
            max_aspect_ratio=float(cand_raw.get("max_aspect_ratio", 2.60)),
            ideal_aspect_min=float(cand_raw.get("ideal_aspect_min", 1.10)),
            ideal_aspect_max=float(cand_raw.get("ideal_aspect_max", 1.75)),
            min_ellipse_iou=float(cand_raw.get("min_ellipse_iou", 0.65)),
            max_border_touch_fraction=float(cand_raw.get("max_border_touch_fraction", 0.40)),
            min_total_score=float(cand_raw.get("min_total_score", 0.35)),
            weights=CandidateScoringWeights(
                centrality=float(weights_raw.get("centrality", 0.35)),
                area_plausibility=float(weights_raw.get("area_plausibility", 0.20)),
                solidity=float(weights_raw.get("solidity", 0.20)),
                ellipse_likeness=float(weights_raw.get("ellipse_likeness", 0.25)),
            ),
        ),
    )
    return validate_classical_config(cfg)


def load_classical_config(config_path: Path) -> ClassicalPipelineConfig:
    """Load and validate a `ClassicalPipelineConfig` from a YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Classical config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return classical_config_from_dict(raw)


def classical_config_to_dict(cfg: ClassicalPipelineConfig) -> dict[str, Any]:
    """Convert a `ClassicalPipelineConfig` into a plain JSON/YAML-safe dictionary."""
    return asdict(cfg)


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Load an image with EXIF orientation applied and return a uint8 BGR array."""
    with Image.open(image_path) as img:
        transposed = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.asarray(transposed, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def extract_feature_channel(image_bgr: np.ndarray, channel_name: str) -> np.ndarray:
    """Extract a single uint8 2D channel from a BGR image according to `channel_name`."""
    if channel_name == "gray":
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if channel_name == "hsv_v_low_sat":
        # Bright achromatic score: preserves high-Value, low-Saturation light eggs
        # while attenuating similarly bright chromatic/skin/colored backgrounds.
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        val = hsv[:, :, 2]
        sat = hsv[:, :, 1]
        score = val * np.clip(1.0 - 2.0 * sat / 255.0, 0.0, 1.0)
        return np.clip(score, 0.0, 255.0).astype(np.uint8)
    if channel_name == "lab_l_low_chroma":
        # Perceptual lightness penalized by Lab chroma magnitude from neutral (128, 128).
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
        score = lab[:, :, 0] * np.clip(1.0 - chroma / 40.0, 0.0, 1.0)
        return np.clip(score, 0.0, 255.0).astype(np.uint8)
    if channel_name.startswith("hsv_"):
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        idx = {"hsv_h": 0, "hsv_s": 1, "hsv_v": 2}[channel_name]
        return hsv[:, :, idx]
    if channel_name.startswith("lab_"):
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        idx = {"lab_l": 0, "lab_a": 1, "lab_b": 2}[channel_name]
        return lab[:, :, idx]
    if channel_name.startswith("ycrcb_"):
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        idx = {"ycrcb_y": 0, "ycrcb_cr": 1, "ycrcb_cb": 2}[channel_name]
        return ycrcb[:, :, idx]
    if channel_name.startswith("bgr_"):
        idx = {"bgr_b": 0, "bgr_g": 1, "bgr_r": 2}[channel_name]
        return image_bgr[:, :, idx]
    raise ClassicalConfigError(f"Unsupported channel {channel_name!r}")


def _preprocess_channel(channel: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Apply optional CLAHE and spatial smoothing to a 2D uint8 channel."""
    out = channel
    if cfg.clahe_enabled:
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit,
            tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size),
        )
        out = clahe.apply(out)

    if cfg.blur_method == "gaussian":
        out = cv2.GaussianBlur(out, (cfg.blur_ksize, cfg.blur_ksize), 0)
    elif cfg.blur_method == "median":
        out = cv2.medianBlur(out, cfg.blur_ksize)
    elif cfg.blur_method == "bilateral":
        out = cv2.bilateralFilter(out, d=cfg.blur_ksize, sigmaColor=50, sigmaSpace=50)
    return out


def _border_occupancy_fraction(mask: np.ndarray) -> float:
    """Compute fraction of image perimeter pixels marked True."""
    top = mask[0, :]
    bottom = mask[-1, :]
    left = mask[1:-1, 0]
    right = mask[1:-1, -1]
    border_pixels = np.concatenate([top, bottom, left, right])
    return float(border_pixels.mean()) if border_pixels.size > 0 else 0.0


def _threshold_channel(channel: np.ndarray, cfg: ThresholdConfig) -> tuple[np.ndarray, str]:
    """Binarize a 2D uint8 channel and resolve foreground polarity."""
    if cfg.method == "otsu":
        _, binary = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif cfg.method == "triangle":
        _, binary = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    elif cfg.method == "adaptive_gaussian":
        binary = cv2.adaptiveThreshold(
            channel,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            cfg.adaptive_block_size,
            cfg.adaptive_c,
        )
    else:
        binary = cv2.adaptiveThreshold(
            channel,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            cfg.adaptive_block_size,
            cfg.adaptive_c,
        )

    bright_mask = binary > 0
    if cfg.polarity == "bright":
        return bright_mask, "bright"
    if cfg.polarity == "dark":
        return np.logical_not(bright_mask), "dark"

    # auto_border: foreground object should occupy less of the image frame border than background.
    bright_border = _border_occupancy_fraction(bright_mask)
    dark_mask = np.logical_not(bright_mask)
    dark_border = _border_occupancy_fraction(dark_mask)
    if bright_border <= dark_border:
        return bright_mask, "bright"
    return dark_mask, "dark"


def _apply_morphology(mask: np.ndarray, cfg: MorphologyConfig) -> np.ndarray:
    """Apply morphological opening, closing, and interior hole filling."""
    work = mask.astype(np.uint8) * 255

    if cfg.open_ksize >= 3 and cfg.open_iterations > 0:
        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize)
        )
        work = cv2.morphologyEx(work, cv2.MORPH_OPEN, k_open, iterations=cfg.open_iterations)

    if cfg.close_ksize >= 3 and cfg.close_iterations > 0:
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.close_ksize, cfg.close_ksize)
        )
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, k_close, iterations=cfg.close_iterations)

    result = work > 0
    if cfg.fill_holes and result.any():
        result = ndimage.binary_fill_holes(result)
    return result


def _watershed_split_component(
    image_bgr: np.ndarray,
    component_mask: np.ndarray,
    watershed_cfg: WatershedConfig,
) -> list[np.ndarray]:
    """Run distance-transform watershed on a single foreground mask."""
    fg_u8 = component_mask.astype(np.uint8)
    dist = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist <= 0.0:
        return []

    # Local maxima suppression for sure-foreground seeds.
    size = max(3, int(watershed_cfg.min_peak_distance) | 1)
    local_max = dist == ndimage.maximum_filter(dist, size=size)
    sure_fg = np.logical_and(local_max, dist >= watershed_cfg.dist_ratio_thresh * max_dist)
    if not sure_fg.any():
        sure_fg = dist >= watershed_cfg.dist_ratio_thresh * max_dist

    _, markers = cv2.connectedComponents(sure_fg.astype(np.uint8))
    markers = markers + 1  # Background = 1
    unknown = np.logical_and(component_mask, np.logical_not(sure_fg))
    markers[unknown] = 0

    ws_markers = cv2.watershed(image_bgr.copy(), markers.astype(np.int32))
    unique_ids = [int(v) for v in np.unique(ws_markers) if v > 1]
    return [ws_markers == label_id for label_id in unique_ids]


def _extract_region_masks(
    image_bgr: np.ndarray,
    foreground: np.ndarray,
    watershed_cfg: WatershedConfig,
    *,
    per_component_watershed: bool = False,
) -> list[np.ndarray]:
    """Extract candidate binary region masks via connected components or watershed."""
    if not foreground.any():
        return []

    if not watershed_cfg.enabled:
        num_labels, labels = cv2.connectedComponents(foreground.astype(np.uint8), connectivity=8)
        return [labels == label_id for label_id in range(1, num_labels)]

    if not per_component_watershed:
        return _watershed_split_component(image_bgr, foreground, watershed_cfg)

    num_labels, labels = cv2.connectedComponents(foreground.astype(np.uint8), connectivity=8)
    regions: list[np.ndarray] = []
    for label_id in range(1, num_labels):
        comp = labels == label_id
        regions.extend(_watershed_split_component(image_bgr, comp, watershed_cfg))
    return regions


def _band_score(
    value: float,
    ideal_low: float,
    ideal_high: float,
    min_val: float,
    max_val: float,
) -> float:
    """Piecewise-linear score: 1.0 inside [ideal_low, ideal_high], falling to 0 at bounds."""
    if ideal_low <= value <= ideal_high:
        return 1.0
    if value < ideal_low:
        denom = max(ideal_low - min_val, 1e-6)
        return float(np.clip((value - min_val) / denom, 0.0, 1.0))
    denom = max(max_val - ideal_high, 1e-6)
    return float(np.clip((max_val - value) / denom, 0.0, 1.0))


def _evaluate_region(
    mask: np.ndarray,
    candidate_index: int,
    image_shape: tuple[int, int],
    cfg: CandidateFilterConfig,
) -> ClassicalInstance:
    """Compute geometric descriptors, admissibility, and score for one region mask."""
    h, w = image_shape
    total_px = h * w
    mask_u8 = mask.astype(np.uint8)
    area_px = int(mask_u8.sum())
    area_fraction = area_px / float(total_px)

    ys, xs = np.nonzero(mask_u8)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    cx = float(xs.mean())
    cy = float(ys.mean())

    max_dist = math.hypot(w * 0.5, h * 0.5)
    norm_center_dist = math.hypot(cx - w * 0.5, cy - h * 0.5) / max(max_dist, 1e-6)
    centrality_score = float(np.clip(1.0 - norm_center_dist, 0.0, 1.0))

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = 0.0
    aspect_ratio = 1.0
    ellipse_iou = 0.0

    if contours:
        main_cnt = max(contours, key=cv2.contourArea)
        cnt_area = float(cv2.contourArea(main_cnt))
        hull = cv2.convexHull(main_cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area > 0.0:
            solidity = float(np.clip(cnt_area / hull_area, 0.0, 1.0))

        rect = cv2.minAreaRect(main_cnt)
        rw, rh = rect[1]
        short_side = min(rw, rh)
        long_side = max(rw, rh)
        if short_side > 1e-3:
            aspect_ratio = float(long_side / short_side)
        else:
            aspect_ratio = 999.0

        if len(main_cnt) >= 5:
            ellipse = cv2.fitEllipse(main_cnt)
            ew, eh = ellipse[1]
            if ew >= 1.0 and eh >= 1.0 and np.isfinite(ew) and np.isfinite(eh):
                ell_canvas = np.zeros((h, w), dtype=np.uint8)
                cv2.ellipse(ell_canvas, ellipse, color=1, thickness=-1)
                inter = float(np.logical_and(mask_u8 > 0, ell_canvas > 0).sum())
                union = float(np.logical_or(mask_u8 > 0, ell_canvas > 0).sum())
                if union > 0.0:
                    ellipse_iou = float(inter / union)

    border_px = (
        int(mask_u8[0, :].sum())
        + int(mask_u8[-1, :].sum())
        + int(mask_u8[1:-1, 0].sum())
        + int(mask_u8[1:-1, -1].sum())
    )
    perimeter_total = 2 * h + 2 * max(w - 2, 0)
    border_touch_fraction = border_px / float(max(perimeter_total, 1))

    area_score = _band_score(
        area_fraction,
        cfg.ideal_area_min,
        cfg.ideal_area_max,
        cfg.min_area_fraction,
        cfg.max_area_fraction,
    )
    aspect_score = _band_score(
        aspect_ratio,
        cfg.ideal_aspect_min,
        cfg.ideal_aspect_max,
        cfg.min_aspect_ratio,
        cfg.max_aspect_ratio,
    )
    ellipse_score = float(np.clip(0.75 * ellipse_iou + 0.25 * aspect_score, 0.0, 1.0))
    solidity_score = float(np.clip(solidity, 0.0, 1.0))

    w_cfg = cfg.weights
    w_sum = (
        w_cfg.centrality + w_cfg.area_plausibility + w_cfg.solidity + w_cfg.ellipse_likeness
    )
    total_score = (
        w_cfg.centrality * centrality_score
        + w_cfg.area_plausibility * area_score
        + w_cfg.solidity * solidity_score
        + w_cfg.ellipse_likeness * ellipse_score
    ) / w_sum

    reasons: list[str] = []
    if area_fraction < cfg.min_area_fraction:
        reasons.append("area_too_small")
    if area_fraction > cfg.max_area_fraction:
        reasons.append("area_too_large")
    if solidity < cfg.min_solidity:
        reasons.append("low_solidity")
    if aspect_ratio < cfg.min_aspect_ratio or aspect_ratio > cfg.max_aspect_ratio:
        reasons.append("aspect_ratio_out_of_range")
    if ellipse_iou < cfg.min_ellipse_iou:
        reasons.append("low_ellipse_iou")
    if border_touch_fraction > cfg.max_border_touch_fraction:
        reasons.append("excessive_border_contact")
    if total_score < cfg.min_total_score:
        reasons.append("low_total_score")

    return ClassicalInstance(
        candidate_index=candidate_index,
        mask=mask > 0,
        area_px=area_px,
        area_fraction=round(area_fraction, 6),
        bbox_xyxy=(x_min, y_min, x_max, y_max),
        centroid_xy=(round(cx, 2), round(cy, 2)),
        normalized_center_distance=round(norm_center_dist, 6),
        solidity=round(solidity, 6),
        aspect_ratio=round(aspect_ratio, 6),
        ellipse_iou=round(ellipse_iou, 6),
        border_touch_fraction=round(border_touch_fraction, 6),
        centrality_score=round(centrality_score, 6),
        area_score=round(area_score, 6),
        solidity_score=round(solidity_score, 6),
        ellipse_score=round(ellipse_score, 6),
        total_score=round(float(total_score), 6),
        valid=len(reasons) == 0,
        rejection_reasons=tuple(reasons),
    )


def preprocess_foreground(
    image_bgr: np.ndarray,
    config: ClassicalPipelineConfig,
) -> tuple[np.ndarray, str]:
    """Run classical channel extraction, smoothing, thresholding, and morphology."""
    validate_classical_config(config)
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image; got shape {image_bgr.shape}.")

    feature = extract_feature_channel(image_bgr, config.threshold.channel)
    smoothed = _preprocess_channel(feature, config.preprocess)
    raw_fg, chosen_polarity = _threshold_channel(smoothed, config.threshold)
    clean_fg = _apply_morphology(raw_fg, config.morphology)
    return clean_fg, chosen_polarity


def segment_image(
    image_bgr: np.ndarray,
    config: ClassicalPipelineConfig,
) -> ClassicalSegmentationResult:
    """Segment an image using the configured classical OpenCV pipeline."""
    clean_fg, chosen_polarity = preprocess_foreground(image_bgr, config)
    h, w = image_bgr.shape[:2]

    region_masks = _extract_region_masks(image_bgr, clean_fg, config.watershed)
    evaluations = [
        _evaluate_region(mask, idx, (h, w), config.candidates)
        for idx, mask in enumerate(region_masks)
    ]

    admissible = sorted(
        [ev for ev in evaluations if ev.valid],
        key=lambda ev: (ev.total_score, ev.ellipse_iou, ev.solidity),
        reverse=True,
    )

    if admissible:
        best = admissible[0]
        return ClassicalSegmentationResult(
            selected_mask=best.mask,
            selected_instance=best,
            admissible_instances=tuple(admissible),
            all_candidates=tuple(evaluations),
            binary_foreground=clean_fg,
            chosen_polarity=chosen_polarity,
            failure_reason=None,
        )

    if not evaluations:
        failure_reason = "no_foreground_regions"
    else:
        reason_counts = Counter(r for ev in evaluations for r in ev.rejection_reasons)
        summary = ", ".join(f"{k}:{v}" for k, v in reason_counts.most_common())
        failure_reason = f"all_{len(evaluations)}_candidates_rejected ({summary})"

    return ClassicalSegmentationResult(
        selected_mask=np.zeros((h, w), dtype=bool),
        selected_instance=None,
        admissible_instances=(),
        all_candidates=tuple(evaluations),
        binary_foreground=clean_fg,
        chosen_polarity=chosen_polarity,
        failure_reason=failure_reason,
    )


def extract_tracking_instances(
    image_bgr: np.ndarray,
    config: ClassicalPipelineConfig,
    *,
    candidate_overrides: CandidateFilterConfig | None = None,
    watershed_override: WatershedConfig | None = None,
    per_component_watershed: bool = True,
    min_area_px: int = 0,
    min_feature_mean: float = 0.0,
    max_instances: int | None = None,
) -> MultiInstanceExtractionResult:
    """Extract multiple plausible egg instances per frame for video tracking.

    Reuses the locked classical preprocessing, thresholding, and morphology from
    `config`, while allowing tracking-specific candidate/watershed parameters
    and returning all admissible instances rather than a single winner.
    """
    effective_ws = watershed_override if watershed_override is not None else config.watershed
    effective_cand = (
        candidate_overrides if candidate_overrides is not None else config.candidates
    )
    effective_cfg = ClassicalPipelineConfig(
        name=config.name,
        preprocess=config.preprocess,
        threshold=config.threshold,
        morphology=config.morphology,
        watershed=effective_ws,
        candidates=effective_cand,
    )
    clean_fg, chosen_polarity = preprocess_foreground(image_bgr, effective_cfg)
    h, w = image_bgr.shape[:2]

    region_masks = _extract_region_masks(
        image_bgr,
        clean_fg,
        effective_ws,
        per_component_watershed=per_component_watershed,
    )
    evaluations = [
        _evaluate_region(mask, idx, (h, w), effective_cand)
        for idx, mask in enumerate(region_masks)
    ]

    admissible = [
        ev for ev in evaluations if ev.valid and ev.area_px >= max(0, int(min_area_px))
    ]
    feature: np.ndarray | None = None
    if admissible:
        feature = extract_feature_channel(image_bgr, effective_cfg.threshold.channel)
        if min_feature_mean > 0.0:
            admissible = [
                ev
                for ev in admissible
                if float(feature[ev.mask].mean()) >= float(min_feature_mean)
            ]
    # Deterministic spatial ordering (top-to-bottom, left-to-right, then larger area).
    admissible.sort(key=lambda ev: (ev.centroid_xy[1], ev.centroid_xy[0], -ev.area_px))
    if max_instances is not None and max_instances > 0 and len(admissible) > max_instances:
        admissible = sorted(
            admissible,
            key=lambda ev: (ev.total_score, ev.ellipse_iou, ev.area_px),
            reverse=True,
        )[:max_instances]
        admissible.sort(key=lambda ev: (ev.centroid_xy[1], ev.centroid_xy[0], -ev.area_px))

    if feature is not None and admissible:
        enriched: list[ClassicalInstance] = []
        for ev in admissible:
            bgr_mean = image_bgr[ev.mask].mean(axis=0)
            feat_mean = float(feature[ev.mask].mean())
            app = (
                round(float(bgr_mean[0]), 2),
                round(float(bgr_mean[1]), 2),
                round(float(bgr_mean[2]), 2),
                round(feat_mean, 2),
            )
            enriched.append(
                ClassicalInstance(
                    candidate_index=ev.candidate_index,
                    mask=ev.mask,
                    area_px=ev.area_px,
                    area_fraction=ev.area_fraction,
                    bbox_xyxy=ev.bbox_xyxy,
                    centroid_xy=ev.centroid_xy,
                    normalized_center_distance=ev.normalized_center_distance,
                    solidity=ev.solidity,
                    aspect_ratio=ev.aspect_ratio,
                    ellipse_iou=ev.ellipse_iou,
                    border_touch_fraction=ev.border_touch_fraction,
                    centrality_score=ev.centrality_score,
                    area_score=ev.area_score,
                    solidity_score=ev.solidity_score,
                    ellipse_score=ev.ellipse_score,
                    total_score=ev.total_score,
                    valid=ev.valid,
                    rejection_reasons=ev.rejection_reasons,
                    appearance_features=app,
                )
            )
        admissible = enriched

    return MultiInstanceExtractionResult(
        instances=tuple(admissible),
        all_candidates=tuple(evaluations),
        binary_foreground=clean_fg,
        chosen_polarity=chosen_polarity,
    )


def render_classical_overlay(
    image_bgr: np.ndarray,
    pred_mask: np.ndarray,
    ref_mask: np.ndarray | None = None,
    title: str = "",
    alpha: float = 0.40,
) -> np.ndarray:
    """Render predicted mask (green) and optional reference contour (blue) on BGR image."""
    canvas = image_bgr.copy()
    if pred_mask.any():
        overlay = canvas.copy()
        overlay[pred_mask] = (40, 210, 40)
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0)
        contours, _ = cv2.findContours(
            pred_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (0, 255, 0), 2)

    if ref_mask is not None and ref_mask.any():
        ref_contours, _ = cv2.findContours(
            ref_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, ref_contours, -1, (255, 160, 0), 2)

    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            title,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for running classical segmentation on an image or directory."""
    parser = argparse.ArgumentParser(
        description="Run the config-driven classical OpenCV egg segmentation pipeline."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to pipeline YAML config.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input image file or directory of JPEG/PNG images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/classical_preview"),
        help="Directory to write binary masks, overlays, and metadata JSON.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m egg_tracker.classical`."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    cfg = load_classical_config(args.config)
    if not args.input.exists():
        raise FileNotFoundError(f"Input path not found: {args.input}")

    if args.input.is_file():
        image_paths = [args.input]
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_paths = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in exts)

    masks_dir = args.output_dir / "masks"
    overlays_dir = args.output_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, Any]] = []
    for img_path in image_paths:
        bgr = load_image_bgr(img_path)
        res = segment_image(bgr, cfg)
        mask_out = masks_dir / f"{img_path.stem}.png"
        overlay_out = overlays_dir / f"{img_path.stem}_overlay.png"

        Image.fromarray(res.selected_mask.astype(np.uint8) * 255).save(mask_out)
        overlay = render_classical_overlay(
            bgr,
            res.selected_mask,
            title=f"{img_path.name} | detected={res.selected_instance is not None}",
        )
        cv2.imwrite(str(overlay_out), overlay)

        summary.append(
            {
                "image": img_path.as_posix(),
                "detected": res.selected_instance is not None,
                "chosen_polarity": res.chosen_polarity,
                "area_fraction": (
                    res.selected_instance.area_fraction if res.selected_instance else 0.0
                ),
                "total_score": res.selected_instance.total_score if res.selected_instance else None,
                "failure_reason": res.failure_reason,
                "mask_path": mask_out.as_posix(),
            }
        )

    (args.output_dir / "summary.json").write_text(
        json.dumps({"pipeline": cfg.name, "images": summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Processed %d image(s) with '%s' -> %s",
        len(image_paths),
        cfg.name,
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
