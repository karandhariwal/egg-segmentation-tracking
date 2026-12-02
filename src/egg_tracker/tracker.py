"""Multi-object egg tracker using Hungarian assignment, distance gating, and mask IoU."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from egg_tracker.classical import ClassicalInstance

INFEASIBLE_ASSIGNMENT_COST = 1e6


class TrackerConfigError(ValueError):
    """Raised when a multi-object tracker configuration is invalid."""


@dataclass(frozen=True)
class TrackerConfig:
    """Configuration for Hungarian multi-egg tracking across video frames."""

    max_centroid_distance_px: float = 85.0
    use_mask_iou: bool = True
    distance_weight: float = 0.70
    iou_weight: float = 0.30
    min_iou_gate: float = 0.0
    max_missed_frames: int = 5
    min_hits_to_confirm: int = 1
    use_velocity_prediction: bool = True
    velocity_ema_alpha: float = 0.70
    velocity_damping: float = 0.85
    # Long-term dormant re-identification (separate from short-term max_missed_frames).
    reid_enabled: bool = False
    reid_max_dormant_frames: int = 45
    reid_max_distance_px: float = 120.0
    reid_min_area_ratio: float = 0.65
    reid_min_confidence: float = 0.70
    reid_min_hits_to_retain: int = 2
    reid_weight_position: float = 0.35
    reid_weight_time: float = 0.15
    reid_weight_size: float = 0.25
    reid_weight_appearance: float = 0.15
    reid_weight_iou: float = 0.10


def validate_tracker_config(cfg: TrackerConfig) -> TrackerConfig:
    """Validate tracker configuration bounds and raise `TrackerConfigError` on error."""
    if cfg.max_centroid_distance_px <= 0.0:
        raise TrackerConfigError("max_centroid_distance_px must be > 0.")
    if cfg.distance_weight < 0.0 or cfg.iou_weight < 0.0:
        raise TrackerConfigError("distance_weight and iou_weight must be >= 0.")
    active_weight_sum = cfg.distance_weight + (cfg.iou_weight if cfg.use_mask_iou else 0.0)
    if active_weight_sum <= 0.0:
        raise TrackerConfigError("Active association weights must sum to > 0.")
    if not 0.0 <= cfg.min_iou_gate <= 1.0:
        raise TrackerConfigError("min_iou_gate must be in [0, 1].")
    if cfg.max_missed_frames < 0:
        raise TrackerConfigError("max_missed_frames must be >= 0.")
    if cfg.min_hits_to_confirm < 1:
        raise TrackerConfigError("min_hits_to_confirm must be >= 1.")
    if not 0.0 < cfg.velocity_ema_alpha <= 1.0:
        raise TrackerConfigError("velocity_ema_alpha must be in (0, 1].")
    if not 0.0 <= cfg.velocity_damping <= 1.0:
        raise TrackerConfigError("velocity_damping must be in [0, 1].")
    if cfg.reid_max_dormant_frames < 1:
        raise TrackerConfigError("reid_max_dormant_frames must be >= 1.")
    if cfg.reid_max_distance_px <= 0.0:
        raise TrackerConfigError("reid_max_distance_px must be > 0.")
    if not 0.0 < cfg.reid_min_area_ratio <= 1.0:
        raise TrackerConfigError("reid_min_area_ratio must be in (0, 1].")
    if not 0.0 <= cfg.reid_min_confidence <= 1.0:
        raise TrackerConfigError("reid_min_confidence must be in [0, 1].")
    if cfg.reid_min_hits_to_retain < 1:
        raise TrackerConfigError("reid_min_hits_to_retain must be >= 1.")
    reid_weights = (
        cfg.reid_weight_position,
        cfg.reid_weight_time,
        cfg.reid_weight_size,
        cfg.reid_weight_appearance,
        cfg.reid_weight_iou,
    )
    if any(w < 0.0 for w in reid_weights):
        raise TrackerConfigError("Re-ID cue weights must be >= 0.")
    if cfg.reid_enabled and (
        cfg.reid_weight_position + cfg.reid_weight_time + cfg.reid_weight_size + cfg.reid_weight_iou
    ) <= 0.0:
        raise TrackerConfigError("Non-appearance Re-ID weights must sum to > 0.")
    return cfg


@dataclass(frozen=True)
class TrackedDetection:
    """Single-frame object detection consumed by `MultiObjectTracker`."""

    mask: np.ndarray
    centroid_xy: tuple[float, float]
    bbox_xyxy: tuple[int, int, int, int]
    area_px: int
    score: float = 1.0
    appearance_features: tuple[float, float, float, float] | None = None


def detection_from_classical_instance(instance: ClassicalInstance) -> TrackedDetection:
    """Convert a `ClassicalInstance` into a `TrackedDetection`."""
    return TrackedDetection(
        mask=instance.mask,
        centroid_xy=instance.centroid_xy,
        bbox_xyxy=instance.bbox_xyxy,
        area_px=instance.area_px,
        score=instance.total_score,
        appearance_features=instance.appearance_features,
    )


def detection_from_mask(mask: np.ndarray, score: float = 1.0) -> TrackedDetection:
    """Build a `TrackedDetection` directly from a non-empty 2D boolean mask."""
    mask_bool = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask_bool)
    if ys.size == 0:
        raise ValueError("Cannot build TrackedDetection from an empty mask.")
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    cx = round(float(xs.mean()), 2)
    cy = round(float(ys.mean()), 2)
    return TrackedDetection(
        mask=mask_bool,
        centroid_xy=(cx, cy),
        bbox_xyxy=(x1, y1, x2, y2),
        area_px=int(ys.size),
        score=float(score),
    )


def compute_bbox_gated_mask_iou(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    bbox_a: tuple[int, int, int, int],
    bbox_b: tuple[int, int, int, int],
) -> float:
    """Compute exact binary mask IoU using bounding-box fast rejection."""
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b
    if ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = int(
        np.logical_and(
            mask_a[iy1 : iy2 + 1, ix1 : ix2 + 1],
            mask_b[iy1 : iy2 + 1, ix1 : ix2 + 1],
        ).sum()
    )
    if inter == 0:
        return 0.0

    area_a = int(mask_a[ay1 : ay2 + 1, ax1 : ax2 + 1].sum())
    area_b = int(mask_b[by1 : by2 + 1, bx1 : bx2 + 1].sum())
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass(frozen=True)
class FrameTrackRecord:
    """Per-frame state snapshot for an active track."""

    frame_index: int
    timestamp_sec: float
    track_id: int
    detection_status: str
    confirmed: bool
    centroid_xy: tuple[float, float]
    bbox_xyxy: tuple[int, int, int, int]
    area_px: int
    mask: np.ndarray | None
    matching_cost: float | None
    iou: float | None
    centroid_distance_px: float | None
    missed_frames: int
    track_age: int
    hit_count: int
    reactivated: bool = False


@dataclass
class _TrackState:
    """Internal mutable state for an active tracked egg."""

    track_id: int
    last_mask: np.ndarray
    last_bbox_xyxy: tuple[int, int, int, int]
    last_area_px: int
    last_detected_centroid_xy: tuple[float, float]
    last_detected_frame: int
    estimated_centroid_xy: tuple[float, float]
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    age: int = 1
    hits: int = 1
    missed_frames: int = 0
    last_matching_cost: float | None = None
    last_iou: float | None = None
    last_distance_px: float | None = None
    appearance_features: tuple[float, float, float, float] | None = None

    def predict_next_centroid(self, use_velocity: bool) -> tuple[float, float]:
        """Predict next centroid position for matching on the upcoming frame."""
        if not use_velocity or self.hits < 2:
            return self.estimated_centroid_xy
        return (
            self.estimated_centroid_xy[0] + self.velocity_xy[0],
            self.estimated_centroid_xy[1] + self.velocity_xy[1],
        )


@dataclass
class _DormantTrack:
    """Expired track retained in a dormant pool for conservative re-identification."""

    track: _TrackState
    expired_frame: int


class MultiObjectTracker:
    """Persistent multi-egg tracker using Hungarian assignment and occlusion tolerance."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = validate_tracker_config(config or TrackerConfig())
        self._tracks: list[_TrackState] = []
        self._dormant_tracks: list[_DormantTrack] = []
        self._next_track_id: int = 1
        self._expired_track_count: int = 0
        self._reactivation_count: int = 0

    @property
    def active_tracks(self) -> tuple[int, ...]:
        """Return active track IDs sorted ascending."""
        return tuple(sorted(track.track_id for track in self._tracks))

    @property
    def dormant_tracks(self) -> tuple[int, ...]:
        """Return dormant track IDs currently retained for re-identification."""
        return tuple(sorted(d.track.track_id for d in self._dormant_tracks))

    @property
    def total_tracks_created(self) -> int:
        """Total number of unique track IDs issued so far."""
        return self._next_track_id - 1

    @property
    def expired_track_count(self) -> int:
        """Total number of track expiration events after exceeding `max_missed_frames`."""
        return self._expired_track_count

    @property
    def reactivation_count(self) -> int:
        """Total number of dormant track reactivations."""
        return self._reactivation_count

    def _compute_cost_and_feasibility(
        self,
        tracks: list[_TrackState],
        detections: list[TrackedDetection],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build cost, feasibility, distance, and IoU matrices for `(tracks, detections)`."""
        num_t = len(tracks)
        num_d = len(detections)
        cost_matrix = np.full((num_t, num_d), INFEASIBLE_ASSIGNMENT_COST, dtype=np.float64)
        feasible = np.zeros((num_t, num_d), dtype=bool)
        dist_matrix = np.zeros((num_t, num_d), dtype=np.float64)
        iou_matrix = np.zeros((num_t, num_d), dtype=np.float64)

        cfg = self.config
        weight_sum = cfg.distance_weight + (cfg.iou_weight if cfg.use_mask_iou else 0.0)

        for r, track in enumerate(tracks):
            pred_x, pred_y = track.predict_next_centroid(cfg.use_velocity_prediction)
            for c, det in enumerate(detections):
                dist = math.hypot(det.centroid_xy[0] - pred_x, det.centroid_xy[1] - pred_y)
                dist_matrix[r, c] = dist

                iou = 0.0
                if cfg.use_mask_iou:
                    iou = compute_bbox_gated_mask_iou(
                        track.last_mask,
                        det.mask,
                        track.last_bbox_xyxy,
                        det.bbox_xyxy,
                    )
                    iou_matrix[r, c] = iou

                if dist > cfg.max_centroid_distance_px:
                    continue
                if cfg.use_mask_iou and track.missed_frames == 0 and iou < cfg.min_iou_gate:
                    continue

                norm_dist = dist / max(cfg.max_centroid_distance_px, 1e-6)
                if cfg.use_mask_iou:
                    cost = (
                        cfg.distance_weight * norm_dist + cfg.iou_weight * (1.0 - iou)
                    ) / weight_sum
                else:
                    cost = norm_dist

                cost_matrix[r, c] = cost
                feasible[r, c] = True

        return cost_matrix, feasible, dist_matrix, iou_matrix

    def _compute_dormant_reid_match(
        self,
        dormant: _DormantTrack,
        det: TrackedDetection,
        frame_index: int,
    ) -> tuple[float, float, float] | None:
        """Score `(dormant, det)` compatibility; return `(confidence, dist, iou)` or `None`."""
        cfg = self.config
        elapsed_dormant = frame_index - dormant.expired_frame
        if elapsed_dormant < 1 or elapsed_dormant > cfg.reid_max_dormant_frames:
            return None

        track = dormant.track
        dist = math.hypot(
            det.centroid_xy[0] - track.last_detected_centroid_xy[0],
            det.centroid_xy[1] - track.last_detected_centroid_xy[1],
        )
        if dist > cfg.reid_max_distance_px:
            return None

        max_area = max(det.area_px, track.last_area_px, 1)
        area_ratio = min(det.area_px, track.last_area_px) / float(max_area)
        if area_ratio < cfg.reid_min_area_ratio:
            return None

        dx1, dy1, dx2, dy2 = det.bbox_xyxy
        tx1, ty1, tx2, ty2 = track.last_bbox_xyxy
        dw, dh = max(1, dx2 - dx1 + 1), max(1, dy2 - dy1 + 1)
        tw, th = max(1, tx2 - tx1 + 1), max(1, ty2 - ty1 + 1)
        w_ratio = min(dw, tw) / float(max(dw, tw))
        h_ratio = min(dh, th) / float(max(dh, th))
        bbox_sim = 0.5 * (w_ratio + h_ratio)
        if bbox_sim < cfg.reid_min_area_ratio:
            return None

        pos_score = max(0.0, 1.0 - dist / max(cfg.reid_max_distance_px, 1e-6))
        time_score = max(0.0, 1.0 - elapsed_dormant / float(cfg.reid_max_dormant_frames + 1))
        size_score = 0.5 * area_ratio + 0.5 * bbox_sim
        iou = compute_bbox_gated_mask_iou(
            track.last_mask, det.mask, track.last_bbox_xyxy, det.bbox_xyxy
        )

        weighted_sum = (
            cfg.reid_weight_position * pos_score
            + cfg.reid_weight_time * time_score
            + cfg.reid_weight_size * size_score
            + cfg.reid_weight_iou * iou
        )
        weight_total = (
            cfg.reid_weight_position
            + cfg.reid_weight_time
            + cfg.reid_weight_size
            + cfg.reid_weight_iou
        )
        if (
            cfg.reid_weight_appearance > 0.0
            and det.appearance_features is not None
            and track.appearance_features is not None
        ):
            mean_diff = sum(
                abs(a - b)
                for a, b in zip(det.appearance_features, track.appearance_features, strict=True)
            ) / float(len(det.appearance_features))
            app_score = max(0.0, 1.0 - mean_diff / 60.0)
            weighted_sum += cfg.reid_weight_appearance * app_score
            weight_total += cfg.reid_weight_appearance

        confidence = weighted_sum / max(weight_total, 1e-6)
        if confidence < cfg.reid_min_confidence:
            return None
        return confidence, dist, iou

    def update(
        self,
        detections: Sequence[TrackedDetection],
        frame_index: int,
        timestamp_sec: float = 0.0,
    ) -> list[FrameTrackRecord]:
        """Associate `detections` to active tracks and return active frame records."""
        cfg = self.config
        if cfg.reid_enabled and self._dormant_tracks:
            self._dormant_tracks = [
                d
                for d in self._dormant_tracks
                if (frame_index - d.expired_frame) <= cfg.reid_max_dormant_frames
            ]

        ordered_dets = sorted(
            detections,
            key=lambda d: (round(d.centroid_xy[1], 2), round(d.centroid_xy[0], 2), -d.area_px),
        )
        ordered_tracks = sorted(self._tracks, key=lambda t: t.track_id)

        matched_track_indices: set[int] = set()
        matched_det_indices: set[int] = set()

        if ordered_tracks and ordered_dets:
            cost_matrix, feasible, dist_matrix, iou_matrix = self._compute_cost_and_feasibility(
                ordered_tracks, ordered_dets
            )
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            for r, c in zip(row_ind, col_ind, strict=True):
                if not feasible[r, c]:
                    continue
                track = ordered_tracks[r]
                det = ordered_dets[c]
                matched_track_indices.add(r)
                matched_det_indices.add(c)

                dt = max(1, frame_index - track.last_detected_frame)
                inst_vx = (det.centroid_xy[0] - track.last_detected_centroid_xy[0]) / dt
                inst_vy = (det.centroid_xy[1] - track.last_detected_centroid_xy[1]) / dt

                track.hits += 1
                if track.hits == 2:
                    track.velocity_xy = (inst_vx, inst_vy)
                else:
                    alpha = cfg.velocity_ema_alpha
                    track.velocity_xy = (
                        alpha * inst_vx + (1.0 - alpha) * track.velocity_xy[0],
                        alpha * inst_vy + (1.0 - alpha) * track.velocity_xy[1],
                    )

                track.age += 1
                track.missed_frames = 0
                track.last_mask = det.mask
                track.last_bbox_xyxy = det.bbox_xyxy
                track.last_area_px = det.area_px
                track.last_detected_centroid_xy = det.centroid_xy
                track.last_detected_frame = frame_index
                track.estimated_centroid_xy = det.centroid_xy
                track.last_matching_cost = round(float(cost_matrix[r, c]), 6)
                track.last_iou = round(float(iou_matrix[r, c]), 6) if cfg.use_mask_iou else None
                track.last_distance_px = round(float(dist_matrix[r, c]), 3)
                if det.appearance_features is not None:
                    track.appearance_features = det.appearance_features

        surviving_tracks: list[_TrackState] = []
        records: list[FrameTrackRecord] = []

        for idx, track in enumerate(ordered_tracks):
            if idx in matched_track_indices:
                surviving_tracks.append(track)
                records.append(
                    FrameTrackRecord(
                        frame_index=frame_index,
                        timestamp_sec=round(float(timestamp_sec), 6),
                        track_id=track.track_id,
                        detection_status="detected",
                        confirmed=track.hits >= cfg.min_hits_to_confirm,
                        centroid_xy=track.last_detected_centroid_xy,
                        bbox_xyxy=track.last_bbox_xyxy,
                        area_px=track.last_area_px,
                        mask=track.last_mask,
                        matching_cost=track.last_matching_cost,
                        iou=track.last_iou,
                        centroid_distance_px=track.last_distance_px,
                        missed_frames=0,
                        track_age=track.age,
                        hit_count=track.hits,
                    )
                )
                continue

            track.age += 1
            track.missed_frames += 1
            if track.missed_frames > cfg.max_missed_frames:
                self._expired_track_count += 1
                if cfg.reid_enabled and track.hits >= cfg.reid_min_hits_to_retain:
                    self._dormant_tracks.append(
                        _DormantTrack(track=track, expired_frame=frame_index)
                    )
                continue

            if cfg.use_velocity_prediction and track.hits >= 2:
                damped_vx = track.velocity_xy[0] * cfg.velocity_damping
                damped_vy = track.velocity_xy[1] * cfg.velocity_damping
                track.velocity_xy = (damped_vx, damped_vy)
                track.estimated_centroid_xy = (
                    round(track.estimated_centroid_xy[0] + damped_vx, 2),
                    round(track.estimated_centroid_xy[1] + damped_vy, 2),
                )

            dx_pred = int(
                round(track.estimated_centroid_xy[0] - track.last_detected_centroid_xy[0])
            )
            dy_pred = int(
                round(track.estimated_centroid_xy[1] - track.last_detected_centroid_xy[1])
            )
            lx1, ly1, lx2, ly2 = track.last_bbox_xyxy
            pred_bbox = (lx1 + dx_pred, ly1 + dy_pred, lx2 + dx_pred, ly2 + dy_pred)

            track.last_matching_cost = None
            track.last_iou = None
            track.last_distance_px = None
            surviving_tracks.append(track)

            records.append(
                FrameTrackRecord(
                    frame_index=frame_index,
                    timestamp_sec=round(float(timestamp_sec), 6),
                    track_id=track.track_id,
                    detection_status="missed",
                    confirmed=track.hits >= cfg.min_hits_to_confirm,
                    centroid_xy=track.estimated_centroid_xy,
                    bbox_xyxy=pred_bbox,
                    area_px=track.last_area_px,
                    mask=None,
                    matching_cost=None,
                    iou=None,
                    centroid_distance_px=None,
                    missed_frames=track.missed_frames,
                    track_age=track.age,
                    hit_count=track.hits,
                )
            )

        unmatched_det_indices = [
            det_idx for det_idx in range(len(ordered_dets)) if det_idx not in matched_det_indices
        ]
        reactivated_det_indices: set[int] = set()

        if cfg.reid_enabled and self._dormant_tracks and unmatched_det_indices:
            ordered_dormant = sorted(self._dormant_tracks, key=lambda d: d.track.track_id)
            num_dormant = len(ordered_dormant)
            num_unmatched = len(unmatched_det_indices)
            reid_cost = np.full(
                (num_dormant, num_unmatched), INFEASIBLE_ASSIGNMENT_COST, dtype=np.float64
            )
            reid_matches: dict[tuple[int, int], tuple[float, float, float]] = {}

            for r, dormant in enumerate(ordered_dormant):
                for c, det_idx in enumerate(unmatched_det_indices):
                    res = self._compute_dormant_reid_match(
                        dormant, ordered_dets[det_idx], frame_index
                    )
                    if res is not None:
                        conf, dist, iou = res
                        reid_cost[r, c] = 1.0 - conf
                        reid_matches[(r, c)] = (conf, dist, iou)

            matched_dormant_rows: set[int] = set()
            if reid_matches:
                row_ind, col_ind = linear_sum_assignment(reid_cost)
                for r, c in zip(row_ind, col_ind, strict=True):
                    if (r, c) not in reid_matches:
                        continue
                    conf, dist, iou = reid_matches[(r, c)]
                    det_idx = unmatched_det_indices[c]
                    det = ordered_dets[det_idx]
                    track = ordered_dormant[r].track
                    matched_dormant_rows.add(r)
                    reactivated_det_indices.add(det_idx)
                    self._reactivation_count += 1

                    track.hits += 1
                    track.age += 1
                    track.missed_frames = 0
                    track.velocity_xy = (0.0, 0.0)
                    track.last_mask = det.mask
                    track.last_bbox_xyxy = det.bbox_xyxy
                    track.last_area_px = det.area_px
                    track.last_detected_centroid_xy = det.centroid_xy
                    track.last_detected_frame = frame_index
                    track.estimated_centroid_xy = det.centroid_xy
                    track.last_matching_cost = round(float(1.0 - conf), 6)
                    track.last_iou = round(float(iou), 6)
                    track.last_distance_px = round(float(dist), 3)
                    if det.appearance_features is not None:
                        track.appearance_features = det.appearance_features

                    surviving_tracks.append(track)
                    records.append(
                        FrameTrackRecord(
                            frame_index=frame_index,
                            timestamp_sec=round(float(timestamp_sec), 6),
                            track_id=track.track_id,
                            detection_status="detected",
                            confirmed=track.hits >= cfg.min_hits_to_confirm,
                            centroid_xy=track.last_detected_centroid_xy,
                            bbox_xyxy=track.last_bbox_xyxy,
                            area_px=track.last_area_px,
                            mask=track.last_mask,
                            matching_cost=track.last_matching_cost,
                            iou=track.last_iou,
                            centroid_distance_px=track.last_distance_px,
                            missed_frames=0,
                            track_age=track.age,
                            hit_count=track.hits,
                            reactivated=True,
                        )
                    )

            self._dormant_tracks = [
                d for r, d in enumerate(ordered_dormant) if r not in matched_dormant_rows
            ]

        for det_idx in unmatched_det_indices:
            if det_idx in reactivated_det_indices:
                continue
            det = ordered_dets[det_idx]
            new_track = _TrackState(
                track_id=self._next_track_id,
                last_mask=det.mask,
                last_bbox_xyxy=det.bbox_xyxy,
                last_area_px=det.area_px,
                last_detected_centroid_xy=det.centroid_xy,
                last_detected_frame=frame_index,
                estimated_centroid_xy=det.centroid_xy,
                appearance_features=det.appearance_features,
            )
            self._next_track_id += 1
            surviving_tracks.append(new_track)
            records.append(
                FrameTrackRecord(
                    frame_index=frame_index,
                    timestamp_sec=round(float(timestamp_sec), 6),
                    track_id=new_track.track_id,
                    detection_status="detected",
                    confirmed=new_track.hits >= cfg.min_hits_to_confirm,
                    centroid_xy=new_track.last_detected_centroid_xy,
                    bbox_xyxy=new_track.last_bbox_xyxy,
                    area_px=new_track.last_area_px,
                    mask=new_track.last_mask,
                    matching_cost=None,
                    iou=None,
                    centroid_distance_px=None,
                    missed_frames=0,
                    track_age=1,
                    hit_count=1,
                )
            )

        self._tracks = surviving_tracks
        records.sort(key=lambda r: r.track_id)
        return records
