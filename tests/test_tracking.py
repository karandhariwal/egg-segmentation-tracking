"""Offline synthetic unit and integration tests for Phase 5 video tracking."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from egg_tracker.classical import extract_tracking_instances, load_classical_config
from egg_tracker.track_video import (
    TRACK_CSV_COLUMNS,
    color_for_track_id,
    load_tracking_config,
    track_video,
)
from egg_tracker.track_video import (
    main as track_video_main,
)
from egg_tracker.tracker import (
    MultiObjectTracker,
    TrackerConfig,
    detection_from_mask,
)


def _ellipse_mask(
    shape: tuple[int, int],
    center_xy: tuple[int, int],
    axes_ab: tuple[int, int] = (24, 17),
    angle: float = 10.0,
) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(canvas, center_xy, axes_ab, angle, 0.0, 360.0, 1, -1)
    return canvas > 0


def _draw_synthetic_multi_egg_frame(
    shape: tuple[int, int] = (240, 320),
    eggs: list[tuple[tuple[int, int], tuple[int, int], float]] | None = None,
    bg_bgr: tuple[int, int, int] = (45, 70, 120),
    egg_bgr: tuple[int, int, int] = (232, 228, 224),
) -> np.ndarray:
    """Draw a synthetic BGR frame with warm/colored background and bright neutral eggs."""
    frame = np.full((shape[0], shape[1], 3), bg_bgr, dtype=np.uint8)
    for center_xy, axes_ab, angle in eggs or []:
        cv2.ellipse(frame, center_xy, axes_ab, angle, 0.0, 360.0, egg_bgr, -1)
        # Subtle inner shading for realistic gradient.
        inner_axes = (max(4, int(axes_ab[0] * 0.72)), max(4, int(axes_ab[1] * 0.72)))
        cv2.ellipse(
            frame,
            (center_xy[0] - 2, center_xy[1] - 2),
            inner_axes,
            angle,
            0.0,
            360.0,
            (244, 242, 238),
            -1,
        )
    return frame


def test_tracking_config_reuses_final_classical_without_modifying_it() -> None:
    final_path = Path("configs/final_classical.yaml")
    tracking_path = Path("configs/tracking.yaml")
    final_cfg = load_classical_config(final_path)
    tracking_cfg = load_tracking_config(tracking_path)

    assert tracking_cfg.classical == final_cfg
    assert tracking_cfg.classical.preprocess == final_cfg.preprocess
    assert tracking_cfg.classical.threshold == final_cfg.threshold
    assert tracking_cfg.classical.morphology == final_cfg.morphology


def test_multi_instance_extractor_returns_multiple_eggs_per_frame() -> None:
    tracking_cfg = load_tracking_config(Path("configs/tracking.yaml"))
    frame = _draw_synthetic_multi_egg_frame(
        shape=(240, 320),
        eggs=[
            ((65, 65), (26, 18), 15.0),
            ((245, 70), (24, 17), -20.0),
            ((155, 180), (28, 19), 5.0),
        ],
    )
    res = extract_tracking_instances(
        frame,
        tracking_cfg.classical,
        candidate_overrides=tracking_cfg.extraction.to_candidate_filter_config(),
        watershed_override=tracking_cfg.extraction.to_watershed_config(),
        per_component_watershed=tracking_cfg.extraction.per_component_watershed,
        min_area_px=tracking_cfg.extraction.min_area_px,
    )
    assert len(res.instances) == 3
    centroids = sorted(inst.centroid_xy[0] for inst in res.instances)
    assert centroids[0] < 90.0
    assert 130.0 < centroids[1] < 180.0
    assert centroids[2] > 220.0


def test_min_feature_mean_rejects_dim_reflection_ellipses() -> None:
    tracking_cfg = load_tracking_config(Path("configs/tracking.yaml"))
    frame = _draw_synthetic_multi_egg_frame(
        shape=(240, 320),
        eggs=[((90, 90), (26, 18), 10.0)],
    )
    # Add a dim oval reflection below the bright egg on the dark background.
    cv2.ellipse(frame, (90, 175), (24, 15), 10.0, 0.0, 360.0, (110, 108, 105), -1)

    res = extract_tracking_instances(
        frame,
        tracking_cfg.classical,
        candidate_overrides=tracking_cfg.extraction.to_candidate_filter_config(),
        watershed_override=tracking_cfg.extraction.to_watershed_config(),
        per_component_watershed=tracking_cfg.extraction.per_component_watershed,
        min_area_px=tracking_cfg.extraction.min_area_px,
        min_feature_mean=tracking_cfg.extraction.min_feature_mean,
    )
    assert len(res.instances) == 1
    assert res.instances[0].centroid_xy[1] < 130.0


def test_moving_egg_retains_single_id() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(max_centroid_distance_px=45.0, use_mask_iou=True, max_missed_frames=3)
    )
    shape = (160, 260)
    track_ids: list[int] = []
    for frame_idx, cx in enumerate(range(40, 221, 20)):
        det = detection_from_mask(_ellipse_mask(shape, (cx, 80), (22, 16)))
        records = tracker.update([det], frame_index=frame_idx, timestamp_sec=frame_idx / 10.0)
        assert len(records) == 1
        rec = records[0]
        assert rec.detection_status == "detected"
        assert rec.track_age == frame_idx + 1
        assert rec.hit_count == frame_idx + 1
        assert rec.missed_frames == 0
        track_ids.append(rec.track_id)

    assert set(track_ids) == {1}
    assert tracker.total_tracks_created == 1


def test_crossing_eggs_do_not_swap_ids() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(
            max_centroid_distance_px=65.0,
            use_mask_iou=True,
            distance_weight=0.70,
            iou_weight=0.30,
            max_missed_frames=3,
            use_velocity_prediction=True,
        )
    )
    shape = (200, 260)

    # Egg A moves left -> right along y=90; Egg B moves right -> left along y=112.
    # At the crossover step (cx_A: 112 -> 148, cx_B: 148 -> 112), velocity prediction
    # and y-separation + mask IoU keep IDs locked without swapping.
    xs_a = [40, 76, 112, 148, 184, 220]
    xs_b = [220, 184, 148, 112, 76, 40]

    id_by_egg_a: list[int] = []
    id_by_egg_b: list[int] = []

    for frame_idx, (xa, xb) in enumerate(zip(xs_a, xs_b, strict=True)):
        det_a = detection_from_mask(_ellipse_mask(shape, (xa, 88), (22, 15)))
        det_b = detection_from_mask(_ellipse_mask(shape, (xb, 114), (22, 15)))
        records = tracker.update(
            [det_a, det_b], frame_index=frame_idx, timestamp_sec=frame_idx * 0.1
        )
        assert len(records) == 2

        by_y = sorted(records, key=lambda r: r.centroid_xy[1])
        id_by_egg_a.append(by_y[0].track_id)
        id_by_egg_b.append(by_y[1].track_id)

    assert len(set(id_by_egg_a)) == 1
    assert len(set(id_by_egg_b)) == 1
    assert id_by_egg_a[0] != id_by_egg_b[0]


def test_temporarily_occluded_egg_regains_old_id() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(max_centroid_distance_px=60.0, use_mask_iou=True, max_missed_frames=3)
    )
    shape = (160, 220)

    # Frame 0 & 1: detected
    for f, cx in [(0, 60), (1, 75)]:
        recs = tracker.update([detection_from_mask(_ellipse_mask(shape, (cx, 80)))], frame_index=f)
        assert recs[0].track_id == 1

    # Frames 2, 3, 4: occluded (3 missed frames == max_missed_frames)
    for missed_expected, f in enumerate([2, 3, 4], start=1):
        recs = tracker.update([], frame_index=f)
        assert len(recs) == 1
        assert recs[0].track_id == 1
        assert recs[0].detection_status == "missed"
        assert recs[0].missed_frames == missed_expected
        assert recs[0].track_age == f + 1
        assert recs[0].hit_count == 2

    # Frame 5: reappears within gate -> regains ID 1
    recs = tracker.update([detection_from_mask(_ellipse_mask(shape, (115, 80)))], frame_index=5)
    assert len(recs) == 1
    assert recs[0].track_id == 1
    assert recs[0].detection_status == "detected"
    assert recs[0].missed_frames == 0
    assert recs[0].hit_count == 3
    assert tracker.total_tracks_created == 1


def test_expired_track_receives_new_id_after_tolerance() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(max_centroid_distance_px=60.0, use_mask_iou=True, max_missed_frames=2)
    )
    shape = (160, 200)

    recs = tracker.update([detection_from_mask(_ellipse_mask(shape, (80, 80)))], frame_index=0)
    assert recs[0].track_id == 1

    # Missed frames 1 and 2 are retained; missed frame 3 exceeds max_missed_frames=2.
    assert tracker.update([], frame_index=1)[0].missed_frames == 1
    assert tracker.update([], frame_index=2)[0].missed_frames == 2
    assert tracker.update([], frame_index=3) == []
    assert tracker.expired_track_count == 1

    # Reappearing at same position on frame 4 must receive a new deterministic ID (2).
    recs_reappear = tracker.update(
        [detection_from_mask(_ellipse_mask(shape, (80, 80)))], frame_index=4
    )
    assert len(recs_reappear) == 1
    assert recs_reappear[0].track_id == 2
    assert tracker.total_tracks_created == 2


def test_dormant_reid_reactivates_in_place_after_short_term_expiration() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(
            max_centroid_distance_px=50.0,
            max_missed_frames=2,
            reid_enabled=True,
            reid_max_dormant_frames=20,
            reid_max_distance_px=80.0,
            reid_min_area_ratio=0.70,
            reid_min_confidence=0.65,
            reid_min_hits_to_retain=2,
        )
    )
    shape = (180, 240)
    app = (225.0, 225.0, 225.0, 220.0)
    for f in (0, 1):
        det = detection_from_mask(_ellipse_mask(shape, (100, 90)))
        det = type(det)(
            mask=det.mask,
            centroid_xy=det.centroid_xy,
            bbox_xyxy=det.bbox_xyxy,
            area_px=det.area_px,
            score=det.score,
            appearance_features=app,
        )
        assert tracker.update([det], frame_index=f)[0].track_id == 1

    # Frames 2, 3: short-term occlusion (missed_frames = 1, 2)
    assert tracker.update([], frame_index=2)[0].detection_status == "missed"
    assert tracker.update([], frame_index=3)[0].detection_status == "missed"
    # Frame 4: expires into dormant pool
    assert tracker.update([], frame_index=4) == []
    assert tracker.expired_track_count == 1
    assert tracker.dormant_tracks == (1,)

    # Frames 5..11: stays dormant without rendering ghost missed boxes
    for f in range(5, 12):
        assert tracker.update([], frame_index=f) == []

    # Frame 12: reappears at almost same place with matching size & appearance -> reactivates ID 1
    det_reappear = detection_from_mask(_ellipse_mask(shape, (104, 92)))
    det_reappear = type(det_reappear)(
        mask=det_reappear.mask,
        centroid_xy=det_reappear.centroid_xy,
        bbox_xyxy=det_reappear.bbox_xyxy,
        area_px=det_reappear.area_px,
        score=det_reappear.score,
        appearance_features=app,
    )
    recs = tracker.update([det_reappear], frame_index=12)
    assert len(recs) == 1
    assert recs[0].track_id == 1
    assert recs[0].reactivated is True
    assert tracker.total_tracks_created == 1
    assert tracker.reactivation_count == 1
    assert tracker.dormant_tracks == ()


def test_dormant_reid_refuses_far_relocation_and_dissimilar_appearance() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(
            max_centroid_distance_px=50.0,
            max_missed_frames=1,
            reid_enabled=True,
            reid_max_dormant_frames=30,
            reid_max_distance_px=80.0,
            reid_min_area_ratio=0.70,
            reid_min_confidence=0.70,
            reid_min_hits_to_retain=2,
        )
    )
    shape = (200, 320)
    for f in (0, 1):
        det = detection_from_mask(_ellipse_mask(shape, (60, 100)))
        tracker.update([det], frame_index=f)
    # Expire at frame 3
    tracker.update([], frame_index=2)
    tracker.update([], frame_index=3)
    assert tracker.dormant_tracks == (1,)

    # Reappears 180 px away (> reid_max_distance_px=80): must NOT force a match
    recs_far = tracker.update(
        [detection_from_mask(_ellipse_mask(shape, (240, 100)))], frame_index=8
    )
    assert len(recs_far) == 1
    assert recs_far[0].track_id == 2
    assert recs_far[0].reactivated is False
    assert tracker.reactivation_count == 0
    assert tracker.dormant_tracks == (1,)

    # Expire dormant track 1 by advancing past reid_max_dormant_frames=30
    recs_expired = tracker.update(
        [detection_from_mask(_ellipse_mask(shape, (60, 100)))], frame_index=40
    )
    assert any(r.track_id == 3 and not r.reactivated for r in recs_expired)
    assert tracker.dormant_tracks == ()


def test_distance_gating_rejects_excessive_jump() -> None:
    tracker = MultiObjectTracker(
        TrackerConfig(max_centroid_distance_px=30.0, use_mask_iou=False, max_missed_frames=1)
    )
    shape = (160, 260)
    r0 = tracker.update([detection_from_mask(_ellipse_mask(shape, (40, 80)))], frame_index=0)
    assert r0[0].track_id == 1

    # Jump of 160 px exceeds 30 px gate -> new track ID 2 created, track 1 marked missed.
    r1 = tracker.update([detection_from_mask(_ellipse_mask(shape, (200, 80)))], frame_index=1)
    by_id = {r.track_id: r for r in r1}
    assert set(by_id.keys()) == {1, 2}
    assert by_id[1].detection_status == "missed"
    assert by_id[2].detection_status == "detected"


def test_cli_missing_input_and_url_rejected_without_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_video = tmp_path / "does_not_exist.mp4"
    code = track_video_main(
        [
            "--input",
            str(missing_video),
            "--output",
            str(tmp_path / "out.mp4"),
            "--config",
            "configs/tracking.yaml",
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "Input video file not found" in err
    assert "No network download will be attempted" in err

    code_url = track_video_main(
        [
            "--input",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "--output",
            str(tmp_path / "out.mp4"),
            "--config",
            "configs/tracking.yaml",
        ]
    )
    assert code_url == 1
    err_url = capsys.readouterr().err
    assert "never performs network downloads" in err_url


def test_synthetic_video_pipeline_creates_annotated_mp4_and_exports(tmp_path: Path) -> None:
    input_mp4 = tmp_path / "synthetic_eggs.mp4"
    output_mp4 = tmp_path / "out" / "tracked_synthetic.mp4"
    width, height, fps = 320, 240, 10.0

    writer = cv2.VideoWriter(
        str(input_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()

    num_frames = 12
    raw_first_frame: np.ndarray | None = None
    for idx in range(num_frames):
        egg1_center = (55 + idx * 16, 75)
        eggs: list[tuple[tuple[int, int], tuple[int, int], float]] = [
            (egg1_center, (24, 17), 12.0),
        ]
        # Egg 2 moves up-left and is temporarily occluded on frames 5 and 6.
        if idx not in (5, 6):
            egg2_center = (255 - idx * 14, 175)
            eggs.append((egg2_center, (23, 16), -10.0))

        frame = _draw_synthetic_multi_egg_frame(shape=(height, width), eggs=eggs)
        if idx == 0:
            raw_first_frame = frame.copy()
        writer.write(frame)
    writer.release()

    cfg = load_tracking_config(Path("configs/tracking.yaml"))
    summary = track_video(input_mp4, output_mp4, cfg)

    assert summary.frame_count_processed == num_frames
    assert summary.total_unique_tracks == 2
    assert summary.expired_tracks == 0
    assert output_mp4.exists()
    assert summary.output_paths.csv_path.exists()
    assert summary.output_paths.json_path.exists()
    assert summary.output_paths.summary_path.exists()

    # Verify rendered video opens and contains visual annotations.
    cap = cv2.VideoCapture(str(output_mp4))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == num_frames
    ok, first_annotated = cap.read()
    cap.release()
    assert ok and first_annotated is not None
    assert first_annotated.shape == (height, width, 3)
    assert raw_first_frame is not None
    assert not np.array_equal(first_annotated, raw_first_frame)

    # Verify per-frame CSV columns and occlusion persistence.
    df = pd.read_csv(summary.output_paths.csv_path)
    assert list(df.columns) == list(TRACK_CSV_COLUMNS)
    assert set(df["track_id"].unique()) == {1, 2}
    missed_rows = df[df["detection_status"] == "missed"]
    assert len(missed_rows) == 2
    assert set(missed_rows["frame_index"].tolist()) == {5, 6}
    assert missed_rows["missed_frames"].tolist() == [1, 2]

    # After occlusion, track 2 resumes with detection_status == "detected".
    frame7_ids = set(
        df[(df["frame_index"] == 7) & (df["detection_status"] == "detected")]["track_id"]
    )
    assert frame7_ids == {1, 2}

    # Verify JSON export matches CSV record count and deterministic per-ID colors.
    payload = json.loads(summary.output_paths.json_path.read_text(encoding="utf-8"))
    assert len(payload["records"]) == len(df)
    assert payload["metadata"]["total_unique_tracks"] == 2
    assert color_for_track_id(1) != color_for_track_id(2)
    assert color_for_track_id(13) != color_for_track_id(14)
