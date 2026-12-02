"""Offline unit tests for Phase 3 metrics, classical OpenCV pipeline, and experiments."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from egg_tracker.classical import (
    ClassicalConfigError,
    ClassicalPipelineConfig,
    PreprocessConfig,
    ThresholdConfig,
    WatershedConfig,
    load_classical_config,
    segment_image,
)
from egg_tracker.experiments import (
    ExperimentLeakageError,
    load_development_cohort,
    load_experiments_config,
    run_experiments_suite,
)
from egg_tracker.metrics import build_tiered_metric_reports, compute_mask_metrics


def _draw_synthetic_egg_bgr(
    shape: tuple[int, int] = (200, 200),
    bg_bgr: tuple[int, int, int] = (35, 35, 35),
    egg_bgr: tuple[int, int, int] = (225, 215, 205),
    center_xy: tuple[int, int] = (100, 100),
    axes_ab: tuple[int, int] = (48, 34),
) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((shape[0], shape[1], 3), bg_bgr, dtype=np.uint8)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(img, center_xy, axes_ab, 15.0, 0.0, 360.0, egg_bgr, -1)
    cv2.ellipse(mask, center_xy, axes_ab, 15.0, 0.0, 360.0, 1, -1)
    return img, mask > 0


def test_compute_mask_metrics_and_empty_conventions() -> None:
    a = np.zeros((20, 20), dtype=bool)
    b = np.zeros((20, 20), dtype=bool)
    both_empty = compute_mask_metrics(a, b)
    assert both_empty.iou == pytest.approx(1.0)
    assert both_empty.dice == pytest.approx(1.0)
    assert both_empty.detection_success is True

    b[5:15, 5:15] = True
    missed = compute_mask_metrics(a, b)
    assert missed.iou == pytest.approx(0.0)
    assert missed.precision == pytest.approx(0.0)
    assert missed.recall == pytest.approx(0.0)
    assert missed.detection_success is False

    a[5:15, 5:10] = True  # half of b -> TP=50, FP=0, FN=50 -> IoU=0.5, Dice=2/3, Prec=1.0, Rec=0.5
    half = compute_mask_metrics(a, b, iou_success_threshold=0.5)
    assert half.iou == pytest.approx(0.5)
    assert half.dice == pytest.approx(2.0 / 3.0)
    assert half.precision == pytest.approx(1.0)
    assert half.recall == pytest.approx(0.5)
    assert half.detection_success is True


def test_tiered_metric_reports_separates_primary_secondary_and_optional() -> None:
    df = pd.DataFrame(
        [
            {
                "primary_evaluation_eligible": True,
                "secondary_evaluation_eligible": True,
                "has_valid_mask": True,
                "has_prediction": True,
                "iou": 0.90,
                "dice": 0.95,
                "precision": 0.92,
                "recall": 0.98,
            },
            {
                "primary_evaluation_eligible": False,
                "secondary_evaluation_eligible": True,
                "has_valid_mask": True,
                "has_prediction": True,
                "iou": 0.70,
                "dice": 0.82,
                "precision": 0.80,
                "recall": 0.84,
            },
            {
                "primary_evaluation_eligible": False,
                "secondary_evaluation_eligible": False,
                "has_valid_mask": True,
                "has_prediction": False,
                "iou": 0.00,
                "dice": 0.00,
                "precision": 0.00,
                "recall": 0.00,
            },
        ]
    )
    tiered = build_tiered_metric_reports(df)
    assert tiered["primary"]["metrics"]["count"] == 1
    assert tiered["primary"]["metrics"]["iou"]["mean"] == pytest.approx(0.90)
    assert tiered["secondary"]["metrics"]["count"] == 2
    assert tiered["secondary"]["metrics"]["iou"]["mean"] == pytest.approx(0.80)
    assert tiered["optional_full"]["metrics"]["count"] == 3
    assert tiered["optional_full"]["metrics"]["iou"]["mean"] == pytest.approx(0.5333, abs=1e-4)


def test_classical_pipeline_segments_bright_and_dark_eggs_and_supports_watershed() -> None:
    cfg = ClassicalPipelineConfig()

    # Bright egg on dark background
    img_bright, ref_bright = _draw_synthetic_egg_bgr(
        bg_bgr=(30, 30, 30), egg_bgr=(230, 220, 210)
    )
    res_bright = segment_image(img_bright, cfg)
    assert res_bright.selected_instance is not None
    assert res_bright.chosen_polarity == "bright"
    assert compute_mask_metrics(res_bright.selected_mask, ref_bright).iou > 0.90

    # Dark/brown egg on bright background (auto_border flips polarity automatically)
    img_dark, ref_dark = _draw_synthetic_egg_bgr(
        bg_bgr=(240, 240, 240), egg_bgr=(95, 120, 155)
    )
    res_dark = segment_image(img_dark, cfg)
    assert res_dark.selected_instance is not None
    assert res_dark.chosen_polarity == "dark"
    assert compute_mask_metrics(res_dark.selected_mask, ref_dark).iou > 0.90

    # Touching eggs split via watershed
    ws_img = np.full((240, 240, 3), (30, 30, 30), dtype=np.uint8)
    cv2.ellipse(ws_img, (85, 120), (42, 32), 0.0, 0.0, 360.0, (230, 225, 220), -1)
    cv2.ellipse(ws_img, (152, 120), (42, 32), 0.0, 0.0, 360.0, (230, 225, 220), -1)
    ws_cfg = ClassicalPipelineConfig(watershed=WatershedConfig(enabled=True, min_peak_distance=30))
    ws_res = segment_image(ws_img, ws_cfg)
    assert len(ws_res.admissible_instances) >= 2


def test_classical_config_validation_rejects_invalid_values(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"threshold": {"channel": "invalid_space"}}),
        encoding="utf-8",
    )
    with pytest.raises(ClassicalConfigError, match="Unsupported channel"):
        load_classical_config(bad_yaml)

    with pytest.raises(ClassicalConfigError, match="blur_ksize"):
        segment_image(
            np.zeros((64, 64, 3), dtype=np.uint8),
            ClassicalPipelineConfig(
                preprocess=PreprocessConfig(blur_method="gaussian", blur_ksize=4)
            ),
        )
    with pytest.raises(ClassicalConfigError, match="Unsupported polarity"):
        segment_image(
            np.zeros((64, 64, 3), dtype=np.uint8),
            ClassicalPipelineConfig(threshold=ThresholdConfig(polarity="sideways")),
        )


def test_experiments_rejects_evaluation_split_and_runs_dev_only(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad_exp.yaml"
    bad_cfg.write_text(
        yaml.safe_dump(
            {
                "scope": {"split": "evaluation"},
                "experiments": [{"id": "e1", "hypothesis": "test", "pipeline": {}}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ExperimentLeakageError, match="restricted strictly to 'development'"):
        load_experiments_config(bad_cfg)

    # Synthetic repo with 1 primary dev, 1 secondary dev, 1 review_only dev, and 1 eval image
    (tmp_path / "train" / "egg").mkdir(parents=True)
    (tmp_path / "masks").mkdir(parents=True)

    img1, mask1 = _draw_synthetic_egg_bgr(bg_bgr=(30, 30, 30), egg_bgr=(230, 220, 210))
    img2, mask2 = _draw_synthetic_egg_bgr(bg_bgr=(235, 235, 235), egg_bgr=(90, 110, 140))
    img3, mask3 = _draw_synthetic_egg_bgr(bg_bgr=(30, 30, 30), egg_bgr=(210, 210, 210))
    img_ev, mask_ev = _draw_synthetic_egg_bgr(bg_bgr=(30, 30, 30), egg_bgr=(210, 210, 210))

    items = [
        (
            "train/egg/dev_primary.jpg",
            "development",
            "dev_primary",
            "primary_evaluation_eligible",
            True,
            True,
            False,
            False,
            True,
            img1,
            mask1,
        ),
        (
            "train/egg/dev_override.jpg",
            "development",
            "dev_override",
            "secondary_evaluation_eligible",
            False,
            True,
            False,
            False,
            True,
            img2,
            mask2,
        ),
        (
            "train/egg/dev_ambig.jpg",
            "development",
            "dev_ambig",
            "review_only",
            False,
            False,
            True,
            False,
            True,
            img3,
            mask3,
        ),
        (
            "train/egg/eval_should_skip.jpg",
            "evaluation",
            "eval_skip",
            "primary_evaluation_eligible",
            True,
            True,
            False,
            False,
            True,
            img_ev,
            mask_ev,
        ),
    ]
    manifest_rows = []
    for rel, sp, sid, cat, p_el, s_el, rev, exc, hvm, bgr, msk in items:
        cv2.imwrite(str(tmp_path / rel), bgr)
        m_rel = f"masks/{sid}.png"
        Image.fromarray(msk.astype(np.uint8) * 255).save(tmp_path / m_rel)
        manifest_rows.append(
            {
                "relative_path": rel,
                "split": sp,
                "source_id": sid,
                "eligibility_category": cat,
                "primary_evaluation_eligible": p_el,
                "secondary_evaluation_eligible": s_el,
                "review_only": rev,
                "excluded": exc,
                "has_valid_mask": hvm,
                "mask_path": m_rel,
            }
        )

    manifest_path = tmp_path / "benchmark_eligibility.csv"
    pd.DataFrame.from_records(manifest_rows).to_csv(manifest_path, index=False)

    dev_cohort = load_development_cohort(manifest_path)
    assert set(dev_cohort["split"]) == {"development"}
    assert len(dev_cohort) == 3

    exp_cfg_path = tmp_path / "experiments.yaml"
    exp_cfg_path.write_text(
        yaml.safe_dump(
            {
                "eligibility_manifest_path": str(manifest_path),
                "data_root": str(tmp_path),
                "output_dir": str(tmp_path / "results" / "experiments"),
                "scope": {
                    "split": "development",
                    "include_secondary": True,
                    "include_optional_full": True,
                    "iou_success_threshold": 0.50,
                },
                "experiments": [
                    {
                        "id": "exp01_synthetic",
                        "hypothesis": "Baseline synthetic test",
                        "pipeline": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    suite_cfg = load_experiments_config(exp_cfg_path)
    summaries = run_experiments_suite(suite_cfg)
    assert len(summaries) == 1
    s = summaries[0]
    assert s["split"] == "development"
    assert s["tiered_metrics"]["primary"]["metrics"]["count"] == 1
    assert s["tiered_metrics"]["secondary"]["metrics"]["count"] == 2
    assert s["tiered_metrics"]["optional_full"]["metrics"]["count"] == 3
    assert s["tiered_metrics"]["primary"]["metrics"]["iou"]["mean"] > 0.90

    exp_dir = tmp_path / "results" / "experiments" / "exp01_synthetic"
    assert (exp_dir / "config_used.yaml").exists()
    assert (exp_dir / "per_image_metrics.csv").exists()
    assert (exp_dir / "summary.json").exists()
    assert (exp_dir / "summary.md").exists()
    assert (exp_dir / "qualitative_grid.png").exists()

    log_csv = tmp_path / "results" / "experiments" / "experiment_log.csv"
    assert log_csv.exists()
    # Re-running updates idempotently without duplicating rows
    run_experiments_suite(suite_cfg)
    assert len(pd.read_csv(log_csv)) == 1
    summary_data = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["experiment_id"] == "exp01_synthetic"
    fail_cats = summary_data["primary_failure_categories"]
    assert fail_cats["primary_total"] == 1
    assert fail_cats["outcome_counts"]["success_iou_ge_threshold"] == 1


def test_hsv_v_low_sat_and_lab_l_low_chroma_separate_light_egg_from_bright_colored_bg() -> None:
    # Equal-luminance bright pink bg (BGR=(180, 140, 255)) vs white egg (BGR=(215, 215, 215))
    img, ref = _draw_synthetic_egg_bgr(bg_bgr=(180, 140, 255), egg_bgr=(215, 215, 215))

    res_hsv = segment_image(
        img,
        ClassicalPipelineConfig(
            threshold=ThresholdConfig(channel="hsv_v_low_sat", polarity="bright")
        ),
    )
    assert compute_mask_metrics(res_hsv.selected_mask, ref).iou > 0.90

    res_lab = segment_image(
        img,
        ClassicalPipelineConfig(
            threshold=ThresholdConfig(channel="lab_l_low_chroma", polarity="bright")
        ),
    )
    assert compute_mask_metrics(res_lab.selected_mask, ref).iou > 0.90
