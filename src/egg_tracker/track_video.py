"""Phase 5 / Task 4 multi-egg video segmentation and persistent tracking CLI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from egg_tracker.classical import (
    CandidateFilterConfig,
    CandidateScoringWeights,
    ClassicalPipelineConfig,
    WatershedConfig,
    extract_tracking_instances,
    load_classical_config,
    validate_classical_config,
)
from egg_tracker.tracker import (
    FrameTrackRecord,
    MultiObjectTracker,
    TrackerConfig,
    detection_from_classical_instance,
    validate_tracker_config,
)

logger = logging.getLogger(__name__)

# Distinct, high-contrast BGR colors for stable per-ID rendering.
PER_ID_BGR_PALETTE: tuple[tuple[int, int, int], ...] = (
    (60, 210, 60),    # Emerald green
    (255, 165, 30),   # Sky blue
    (0, 195, 255),    # Amber / gold
    (210, 75, 235),   # Magenta
    (90, 90, 255),    # Coral red
    (210, 220, 40),   # Cyan-teal
    (255, 110, 150),  # Periwinkle
    (40, 140, 255),   # Orange
    (160, 240, 120),  # Mint
    (180, 90, 180),   # Plum
    (120, 255, 230),  # Warm cyan
    (90, 200, 255),   # Apricot
)

TRACK_CSV_COLUMNS: tuple[str, ...] = (
    "frame_index",
    "timestamp_sec",
    "track_id",
    "detection_status",
    "confirmed",
    "centroid_x",
    "centroid_y",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "area_px",
    "matching_cost",
    "iou",
    "centroid_distance_px",
    "missed_frames",
    "track_age",
    "hit_count",
)

VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".m4v"})


class TrackingConfigError(ValueError):
    """Raised when a video-tracking YAML configuration is invalid."""


@dataclass(frozen=True)
class TrackingExtractionConfig:
    """Tracking-mode multi-instance extraction overrides over the classical config."""

    watershed_enabled: bool = False
    watershed_dist_ratio_thresh: float = 0.45
    watershed_min_peak_distance: int = 25
    per_component_watershed: bool = True
    min_area_px: int = 100
    min_feature_mean: float = 0.0
    min_area_fraction: float = 0.003
    max_area_fraction: float = 0.45
    ideal_area_min: float = 0.01
    ideal_area_max: float = 0.25
    min_solidity: float = 0.55
    min_aspect_ratio: float = 1.0
    max_aspect_ratio: float = 2.6
    ideal_aspect_min: float = 1.1
    ideal_aspect_max: float = 1.75
    min_ellipse_iou: float = 0.40
    max_border_touch_fraction: float = 0.55
    min_total_score: float = 0.45
    max_instances_per_frame: int | None = 50
    weights: CandidateScoringWeights = field(
        default_factory=lambda: CandidateScoringWeights(
            centrality=0.0,
            area_plausibility=0.30,
            solidity=0.35,
            ellipse_likeness=0.35,
        )
    )

    def to_candidate_filter_config(self) -> CandidateFilterConfig:
        """Convert extraction bounds and weights into a `CandidateFilterConfig`."""
        return CandidateFilterConfig(
            min_area_fraction=self.min_area_fraction,
            max_area_fraction=self.max_area_fraction,
            ideal_area_min=self.ideal_area_min,
            ideal_area_max=self.ideal_area_max,
            min_solidity=self.min_solidity,
            min_aspect_ratio=self.min_aspect_ratio,
            max_aspect_ratio=self.max_aspect_ratio,
            ideal_aspect_min=self.ideal_aspect_min,
            ideal_aspect_max=self.ideal_aspect_max,
            min_ellipse_iou=self.min_ellipse_iou,
            max_border_touch_fraction=self.max_border_touch_fraction,
            min_total_score=self.min_total_score,
            weights=self.weights,
        )

    def to_watershed_config(self) -> WatershedConfig:
        """Convert extraction watershed settings into a `WatershedConfig`."""
        return WatershedConfig(
            enabled=self.watershed_enabled,
            dist_ratio_thresh=self.watershed_dist_ratio_thresh,
            min_peak_distance=self.watershed_min_peak_distance,
        )


@dataclass(frozen=True)
class RenderConfig:
    """Visual annotation settings for the rendered tracking MP4."""

    mask_alpha: float = 0.35
    contour_thickness: int = 2
    bbox_thickness: int = 2
    centroid_radius: int = 4
    font_scale: float = 0.55
    show_occluded: bool = True
    codec: str = "mp4v"


@dataclass(frozen=True)
class TrackingPipelineConfig:
    """Complete configuration for Phase 5 multi-egg video tracking."""

    classical_config_path: Path
    classical: ClassicalPipelineConfig
    extraction: TrackingExtractionConfig = field(default_factory=TrackingExtractionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    render: RenderConfig = field(default_factory=RenderConfig)


@dataclass(frozen=True)
class TrackingOutputPaths:
    """Resolved output artifact paths for one video-tracking run."""

    video_path: Path
    csv_path: Path
    json_path: Path
    summary_path: Path


@dataclass(frozen=True)
class VideoTrackingSummary:
    """Structured summary returned after running `track_video`."""

    input_video: Path
    output_paths: TrackingOutputPaths
    fps: float
    frame_count_processed: int
    source_frame_count: int
    frame_width: int
    frame_height: int
    total_detections: int
    total_unique_tracks: int
    expired_tracks: int
    max_concurrent_tracks: int
    reactivation_count: int = 0


def _resolve_classical_config_path(raw_path: str | Path, tracking_cfg_path: Path) -> Path:
    """Resolve `classical_config_path` relative to CWD or the tracking config directory."""
    candidate = Path(raw_path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    rel_to_cfg = tracking_cfg_path.parent / candidate
    if rel_to_cfg.exists():
        return rel_to_cfg
    return candidate


def validate_tracking_config(cfg: TrackingPipelineConfig) -> TrackingPipelineConfig:
    """Validate tracking extraction, tracker, and rendering settings."""
    validate_classical_config(
        ClassicalPipelineConfig(
            name=cfg.classical.name,
            preprocess=cfg.classical.preprocess,
            threshold=cfg.classical.threshold,
            morphology=cfg.classical.morphology,
            watershed=cfg.extraction.to_watershed_config(),
            candidates=cfg.extraction.to_candidate_filter_config(),
        )
    )
    if cfg.extraction.min_area_px < 0:
        raise TrackingConfigError("extraction.min_area_px must be >= 0.")
    if cfg.extraction.min_feature_mean < 0.0:
        raise TrackingConfigError("extraction.min_feature_mean must be >= 0.")
    if (
        cfg.extraction.max_instances_per_frame is not None
        and cfg.extraction.max_instances_per_frame < 1
    ):
        raise TrackingConfigError("extraction.max_instances_per_frame must be >= 1 or null.")
    validate_tracker_config(cfg.tracker)

    if not 0.0 <= cfg.render.mask_alpha <= 1.0:
        raise TrackingConfigError("render.mask_alpha must be in [0, 1].")
    if cfg.render.contour_thickness < 1 or cfg.render.bbox_thickness < 1:
        raise TrackingConfigError("render line thicknesses must be >= 1.")
    if cfg.render.centroid_radius < 1:
        raise TrackingConfigError("render.centroid_radius must be >= 1.")
    if cfg.render.font_scale <= 0.0:
        raise TrackingConfigError("render.font_scale must be > 0.")
    if len(cfg.render.codec) != 4:
        raise TrackingConfigError("render.codec must be a 4-character FourCC string (e.g. 'mp4v').")
    return cfg


def load_tracking_config(config_path: Path) -> TrackingPipelineConfig:
    """Load and validate `TrackingPipelineConfig` from a YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Tracking config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TrackingConfigError("Tracking config must be a YAML mapping.")

    classical_rel = raw.get("classical_config_path", "configs/final_classical.yaml")
    classical_path = _resolve_classical_config_path(classical_rel, config_path)
    classical_cfg = load_classical_config(classical_path)

    ext_raw = raw.get("extraction", {}) or {}
    weights_raw = ext_raw.get("weights", {}) or {}
    max_inst_raw = ext_raw.get("max_instances_per_frame", 50)
    extraction_cfg = TrackingExtractionConfig(
        watershed_enabled=bool(ext_raw.get("watershed_enabled", False)),
        watershed_dist_ratio_thresh=float(ext_raw.get("watershed_dist_ratio_thresh", 0.45)),
        watershed_min_peak_distance=int(ext_raw.get("watershed_min_peak_distance", 25)),
        per_component_watershed=bool(ext_raw.get("per_component_watershed", True)),
        min_area_px=int(ext_raw.get("min_area_px", 100)),
        min_feature_mean=float(ext_raw.get("min_feature_mean", 0.0)),
        min_area_fraction=float(ext_raw.get("min_area_fraction", 0.003)),
        max_area_fraction=float(ext_raw.get("max_area_fraction", 0.45)),
        ideal_area_min=float(ext_raw.get("ideal_area_min", 0.01)),
        ideal_area_max=float(ext_raw.get("ideal_area_max", 0.25)),
        min_solidity=float(ext_raw.get("min_solidity", 0.55)),
        min_aspect_ratio=float(ext_raw.get("min_aspect_ratio", 1.0)),
        max_aspect_ratio=float(ext_raw.get("max_aspect_ratio", 2.6)),
        ideal_aspect_min=float(ext_raw.get("ideal_aspect_min", 1.1)),
        ideal_aspect_max=float(ext_raw.get("ideal_aspect_max", 1.75)),
        min_ellipse_iou=float(ext_raw.get("min_ellipse_iou", 0.40)),
        max_border_touch_fraction=float(ext_raw.get("max_border_touch_fraction", 0.55)),
        min_total_score=float(ext_raw.get("min_total_score", 0.45)),
        max_instances_per_frame=None if max_inst_raw is None else int(max_inst_raw),
        weights=CandidateScoringWeights(
            centrality=float(weights_raw.get("centrality", 0.0)),
            area_plausibility=float(weights_raw.get("area_plausibility", 0.30)),
            solidity=float(weights_raw.get("solidity", 0.35)),
            ellipse_likeness=float(weights_raw.get("ellipse_likeness", 0.35)),
        ),
    )

    trk_raw = raw.get("tracker", {}) or {}
    tracker_cfg = TrackerConfig(
        max_centroid_distance_px=float(trk_raw.get("max_centroid_distance_px", 85.0)),
        use_mask_iou=bool(trk_raw.get("use_mask_iou", True)),
        distance_weight=float(trk_raw.get("distance_weight", 0.70)),
        iou_weight=float(trk_raw.get("iou_weight", 0.30)),
        min_iou_gate=float(trk_raw.get("min_iou_gate", 0.0)),
        max_missed_frames=int(trk_raw.get("max_missed_frames", 5)),
        min_hits_to_confirm=int(trk_raw.get("min_hits_to_confirm", 1)),
        use_velocity_prediction=bool(trk_raw.get("use_velocity_prediction", True)),
        velocity_ema_alpha=float(trk_raw.get("velocity_ema_alpha", 0.70)),
        velocity_damping=float(trk_raw.get("velocity_damping", 0.85)),
        reid_enabled=bool(trk_raw.get("reid_enabled", False)),
        reid_max_dormant_frames=int(trk_raw.get("reid_max_dormant_frames", 45)),
        reid_max_distance_px=float(trk_raw.get("reid_max_distance_px", 120.0)),
        reid_min_area_ratio=float(trk_raw.get("reid_min_area_ratio", 0.65)),
        reid_min_confidence=float(trk_raw.get("reid_min_confidence", 0.70)),
        reid_min_hits_to_retain=int(trk_raw.get("reid_min_hits_to_retain", 2)),
        reid_weight_position=float(trk_raw.get("reid_weight_position", 0.35)),
        reid_weight_time=float(trk_raw.get("reid_weight_time", 0.15)),
        reid_weight_size=float(trk_raw.get("reid_weight_size", 0.25)),
        reid_weight_appearance=float(trk_raw.get("reid_weight_appearance", 0.15)),
        reid_weight_iou=float(trk_raw.get("reid_weight_iou", 0.10)),
    )

    rnd_raw = raw.get("render", {}) or {}
    render_cfg = RenderConfig(
        mask_alpha=float(rnd_raw.get("mask_alpha", 0.35)),
        contour_thickness=int(rnd_raw.get("contour_thickness", 2)),
        bbox_thickness=int(rnd_raw.get("bbox_thickness", 2)),
        centroid_radius=int(rnd_raw.get("centroid_radius", 4)),
        font_scale=float(rnd_raw.get("font_scale", 0.55)),
        show_occluded=bool(rnd_raw.get("show_occluded", True)),
        codec=str(rnd_raw.get("codec", "mp4v")),
    )

    cfg = TrackingPipelineConfig(
        classical_config_path=classical_path,
        classical=classical_cfg,
        extraction=extraction_cfg,
        tracker=tracker_cfg,
        render=render_cfg,
    )
    return validate_tracking_config(cfg)


def validate_input_video_path(input_path: str | Path) -> Path:
    """Validate that `input_path` is an existing local video file, never a network URL."""
    raw_str = str(input_path).strip()
    lowered = raw_str.lower()
    if lowered.startswith(("http://", "https://", "rtsp://", "ftp://")) or (
        "youtube.com" in lowered or "youtu.be" in lowered
    ):
        raise ValueError(
            f"Network or YouTube URLs are not permitted ({raw_str!r}); "
            "this pipeline never performs network downloads. "
            "Supply a local MP4 file path via --input <path/to/video.mp4>."
        )

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Input video file not found: {path}\n"
            "No network download will be attempted. Place a local MP4 file on disk and run:\n"
            "  python -m egg_tracker.track_video "
            f"--input {path.as_posix()} "
            "--output results/tracking/tracked_eggs.mp4 "
            "--config configs/tracking.yaml"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Input video path is not a file: {path}")
    return path


def resolve_output_paths(output: Path) -> TrackingOutputPaths:
    """Resolve annotated MP4, CSV, JSON, and summary paths from `--output`."""
    if output.suffix.lower() in VIDEO_SUFFIXES:
        video_path = output
        out_dir = output.parent if str(output.parent) else Path(".")
        stem = output.stem
    else:
        out_dir = output
        video_path = out_dir / "tracked_eggs.mp4"
        stem = "tracked_eggs"

    return TrackingOutputPaths(
        video_path=video_path,
        csv_path=out_dir / f"{stem}_tracks.csv",
        json_path=out_dir / f"{stem}_tracks.json",
        summary_path=out_dir / f"{stem}_summary.json",
    )


def color_for_track_id(track_id: int) -> tuple[int, int, int]:
    """Return a deterministic BGR color for `track_id` (1-indexed)."""
    if track_id <= 0:
        return (200, 200, 200)
    if track_id <= len(PER_ID_BGR_PALETTE):
        return PER_ID_BGR_PALETTE[track_id - 1]
    # Golden-angle hue stepping in OpenCV HSV space (H in [0, 179]) for IDs > palette.
    hue = int(((track_id - 1) * 111) % 180)
    hsv_pixel = np.uint8([[[hue, 220, 245]]])
    bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _draw_dashed_rect(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 8,
) -> None:
    """Draw a dashed rectangle to visually distinguish occluded coasting tracks."""
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for (sx, sy), (ex, ey) in edges:
        length = float(np.hypot(ex - sx, ey - sy))
        if length <= 0:
            continue
        steps = max(1, int(length // dash_length))
        for idx in range(0, steps, 2):
            t0 = idx / steps
            t1 = min(1.0, (idx + 1) / steps)
            p0 = (int(round(sx + (ex - sx) * t0)), int(round(sy + (ey - sy) * t0)))
            p1 = (int(round(sx + (ex - sx) * t1)), int(round(sy + (ey - sy) * t1)))
            cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)


def _draw_label_badge(
    canvas: np.ndarray,
    text: str,
    anchor_xy: tuple[int, int],
    bg_color: tuple[int, int, int],
    font_scale: float,
    *,
    top_margin: int = 0,
) -> None:
    """Draw a readable text badge clamped inside the frame boundaries."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    box_w = tw + 2 * pad
    box_h = th + baseline + 2 * pad

    min_y = min(max(0, top_margin), max(0, h - box_h))
    x1 = max(0, min(anchor_xy[0], max(0, w - box_w)))
    y1 = anchor_xy[1] - box_h - 2
    if y1 < min_y:
        y1 = min(max(min_y, anchor_xy[1] + 2), max(min_y, h - box_h))
    x2 = min(w - 1, x1 + box_w)
    y2 = min(h - 1, y1 + box_h)

    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 20, 20), 1)
    luminance = 0.114 * bg_color[0] + 0.587 * bg_color[1] + 0.299 * bg_color[2]
    text_color = (15, 15, 15) if luminance > 155 else (255, 255, 255)
    cv2.putText(
        canvas,
        text,
        (x1 + pad, y2 - baseline - pad),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def render_tracking_frame(
    frame_bgr: np.ndarray,
    records: Sequence[FrameTrackRecord],
    frame_index: int,
    timestamp_sec: float,
    render_cfg: RenderConfig,
    *,
    total_frames: int | None = None,
) -> np.ndarray:
    """Render semi-transparent masks, contours, bboxes, centroids, IDs, and HUD."""
    canvas = frame_bgr.copy()
    mask_layer = canvas.copy()
    has_any_mask = False

    detected_count = 0
    for rec in records:
        if rec.detection_status == "detected" and rec.mask is not None and rec.mask.any():
            has_any_mask = True
            detected_count += 1
            mask_layer[rec.mask] = color_for_track_id(rec.track_id)

    if has_any_mask and render_cfg.mask_alpha > 0.0:
        canvas = cv2.addWeighted(
            mask_layer,
            render_cfg.mask_alpha,
            canvas,
            1.0 - render_cfg.mask_alpha,
            0.0,
        )

    for rec in records:
        color = color_for_track_id(rec.track_id)
        x1, y1, x2, y2 = rec.bbox_xyxy
        cx, cy = int(round(rec.centroid_xy[0])), int(round(rec.centroid_xy[1]))

        if rec.detection_status == "detected":
            if rec.mask is not None and rec.mask.any():
                contours, _ = cv2.findContours(
                    rec.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(canvas, contours, -1, color, render_cfg.contour_thickness)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, render_cfg.bbox_thickness)
            cv2.circle(canvas, (cx, cy), render_cfg.centroid_radius + 2, (20, 20, 20), -1)
            cv2.circle(canvas, (cx, cy), render_cfg.centroid_radius, color, -1)
            _draw_label_badge(
                canvas, f"ID {rec.track_id}", (x1, y1), color, render_cfg.font_scale, top_margin=30
            )
        elif render_cfg.show_occluded:
            _draw_dashed_rect(canvas, (x1, y1), (x2, y2), color, thickness=1, dash_length=8)
            cv2.drawMarker(
                canvas,
                (cx, cy),
                color,
                markerType=cv2.MARKER_CROSS,
                markerSize=render_cfg.centroid_radius * 2 + 2,
                thickness=1,
                line_type=cv2.LINE_AA,
            )
            _draw_label_badge(
                canvas,
                f"ID {rec.track_id} (missed {rec.missed_frames})",
                (x1, y1),
                (70, 70, 70),
                max(0.42, render_cfg.font_scale * 0.85),
                top_margin=30,
            )

    frame_label = (
        f"Frame {frame_index}/{max(total_frames - 1, 0)}"
        if total_frames and total_frames > 0
        else f"Frame {frame_index}"
    )
    hud_text = (
        f"{frame_label} | t={timestamp_sec:.2f}s | "
        f"Active IDs: {len(records)} | Detected: {detected_count}"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (18, 18, 18), -1)
    cv2.putText(
        canvas,
        hud_text,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _record_to_flat_dict(rec: FrameTrackRecord) -> dict[str, Any]:
    """Convert a `FrameTrackRecord` to a flat CSV/JSON-serializable row."""
    x1, y1, x2, y2 = rec.bbox_xyxy
    return {
        "frame_index": rec.frame_index,
        "timestamp_sec": rec.timestamp_sec,
        "track_id": rec.track_id,
        "detection_status": rec.detection_status,
        "confirmed": rec.confirmed,
        "centroid_x": rec.centroid_xy[0],
        "centroid_y": rec.centroid_xy[1],
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_x2": x2,
        "bbox_y2": y2,
        "area_px": rec.area_px,
        "matching_cost": rec.matching_cost,
        "iou": rec.iou,
        "centroid_distance_px": rec.centroid_distance_px,
        "missed_frames": rec.missed_frames,
        "track_age": rec.track_age,
        "hit_count": rec.hit_count,
    }


def _record_to_json_dict(rec: FrameTrackRecord) -> dict[str, Any]:
    """Convert a `FrameTrackRecord` to a structured JSON object."""
    return {
        "frame_index": rec.frame_index,
        "timestamp_sec": rec.timestamp_sec,
        "track_id": rec.track_id,
        "detection_status": rec.detection_status,
        "confirmed": rec.confirmed,
        "centroid_xy": [rec.centroid_xy[0], rec.centroid_xy[1]],
        "bbox_xyxy": list(rec.bbox_xyxy),
        "area_px": rec.area_px,
        "matching_cost": rec.matching_cost,
        "iou": rec.iou,
        "centroid_distance_px": rec.centroid_distance_px,
        "missed_frames": rec.missed_frames,
        "track_age": rec.track_age,
        "hit_count": rec.hit_count,
    }


def track_video(
    input_video: str | Path,
    output: Path,
    config: TrackingPipelineConfig,
    *,
    max_frames: int | None = None,
    default_fps: float = 30.0,
) -> VideoTrackingSummary:
    """Run classical multi-egg extraction and persistent tracking over a local video."""
    validate_tracking_config(config)
    input_path = validate_input_video_path(input_video)
    out_paths = resolve_output_paths(output)
    out_paths.video_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise OSError(f"OpenCV failed to open input video: {input_path}")

    writer: cv2.VideoWriter | None = None
    try:
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS))
        fps = fps_raw if np.isfinite(fps_raw) and fps_raw > 0.0 else float(default_fps)
        if fps != fps_raw:
            logger.warning("Video FPS metadata missing/invalid (%s); using %.2f FPS.", fps_raw, fps)

        source_frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        cand_cfg = config.extraction.to_candidate_filter_config()
        ws_cfg = config.extraction.to_watershed_config()
        tracker = MultiObjectTracker(config.tracker)

        flat_rows: list[dict[str, Any]] = []
        json_records: list[dict[str, Any]] = []
        total_detections = 0
        max_concurrent_tracks = 0
        frame_index = 0

        while True:
            if max_frames is not None and frame_index >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if writer is None:
                h, w = frame_bgr.shape[:2]
                width, height = w, h
                fourcc = cv2.VideoWriter_fourcc(*config.render.codec)
                writer = cv2.VideoWriter(str(out_paths.video_path), fourcc, fps, (w, h))
                if not writer.isOpened():
                    raise OSError(
                        f"OpenCV VideoWriter failed to open {out_paths.video_path} "
                        f"with codec {config.render.codec!r}."
                    )

            extraction = extract_tracking_instances(
                frame_bgr,
                config.classical,
                candidate_overrides=cand_cfg,
                watershed_override=ws_cfg,
                per_component_watershed=config.extraction.per_component_watershed,
                min_area_px=config.extraction.min_area_px,
                min_feature_mean=config.extraction.min_feature_mean,
                max_instances=config.extraction.max_instances_per_frame,
            )
            detections = [detection_from_classical_instance(inst) for inst in extraction.instances]
            total_detections += len(detections)

            timestamp_sec = frame_index / fps
            records = tracker.update(
                detections, frame_index=frame_index, timestamp_sec=timestamp_sec
            )
            max_concurrent_tracks = max(max_concurrent_tracks, len(records))

            for rec in records:
                flat_rows.append(_record_to_flat_dict(rec))
                json_records.append(_record_to_json_dict(rec))

            annotated = render_tracking_frame(
                frame_bgr,
                records,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                render_cfg=config.render,
                total_frames=source_frame_count if source_frame_count > 0 else None,
            )
            writer.write(annotated)
            frame_index += 1

        if frame_index == 0:
            raise ValueError(f"Input video contained zero readable frames: {input_path}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    df = pd.DataFrame(flat_rows, columns=list(TRACK_CSV_COLUMNS))
    df.to_csv(out_paths.csv_path, index=False)

    config_snapshot = {
        "classical_config_path": config.classical_config_path.as_posix(),
        "classical_pipeline_name": config.classical.name,
        "extraction": asdict(config.extraction),
        "tracker": asdict(config.tracker),
        "render": asdict(config.render),
    }

    tracks_payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_video": input_path.as_posix(),
            "output_video": out_paths.video_path.as_posix(),
            "fps": round(fps, 6),
            "frame_count_processed": frame_index,
            "frame_width": width,
            "frame_height": height,
            "total_unique_tracks": tracker.total_tracks_created,
            "reactivation_count": tracker.reactivation_count,
            "config": config_snapshot,
        },
        "records": json_records,
    }
    out_paths.json_path.write_text(json.dumps(tracks_payload, indent=2) + "\n", encoding="utf-8")

    summary = VideoTrackingSummary(
        input_video=input_path,
        output_paths=out_paths,
        fps=fps,
        frame_count_processed=frame_index,
        source_frame_count=source_frame_count,
        frame_width=width,
        frame_height=height,
        total_detections=total_detections,
        total_unique_tracks=tracker.total_tracks_created,
        expired_tracks=tracker.expired_track_count,
        max_concurrent_tracks=max_concurrent_tracks,
        reactivation_count=tracker.reactivation_count,
    )
    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_video": input_path.as_posix(),
        "output_video": out_paths.video_path.as_posix(),
        "tracks_csv": out_paths.csv_path.as_posix(),
        "tracks_json": out_paths.json_path.as_posix(),
        "fps": round(fps, 6),
        "frame_count_processed": frame_index,
        "source_frame_count": source_frame_count,
        "frame_width": width,
        "frame_height": height,
        "total_detections": total_detections,
        "total_unique_tracks": tracker.total_tracks_created,
        "expired_tracks": tracker.expired_track_count,
        "max_concurrent_tracks": max_concurrent_tracks,
        "reactivation_count": tracker.reactivation_count,
        "config": config_snapshot,
    }
    out_paths.summary_path.write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `python -m egg_tracker.track_video`."""
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-egg classical segmentation and persistent Hungarian tracking "
            "on a local input MP4 video."
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/video/input.mp4",
        help="Path to a local input video file (default: data/video/input.mp4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tracking/tracked_eggs.mp4"),
        help=(
            "Output annotated MP4 path (or directory); CSV/JSON tracking exports "
            "are written alongside it."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tracking.yaml"),
        help="Path to tracking YAML configuration (default: configs/tracking.yaml).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame cap for quick preview runs.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m egg_tracker.track_video`."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    try:
        cfg = load_tracking_config(args.config)
        summary = track_video(
            input_video=args.input,
            output=args.output,
            config=cfg,
            max_frames=args.max_frames,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    logger.info(
        "Tracked %d frames (%d detections, %d unique track IDs) -> %s",
        summary.frame_count_processed,
        summary.total_detections,
        summary.total_unique_tracks,
        summary.output_paths.video_path,
    )
    logger.info("Per-frame CSV: %s", summary.output_paths.csv_path)
    logger.info("Per-frame JSON: %s", summary.output_paths.json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
