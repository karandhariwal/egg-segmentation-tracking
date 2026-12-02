"""Offline unit tests for Phase 4 locked configuration and held-out evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from egg_tracker.classical import load_classical_config
from egg_tracker.evaluate import (
    EvaluationSplitError,
    compute_file_sha256,
    run_classical_inference_only,
    run_held_out_evaluation,
)
from egg_tracker.experiments import load_experiments_config


def _make_egg_image(
    shape: tuple[int, int] = (200, 200),
    bg_bgr: tuple[int, int, int] = (35, 35, 35),
    egg_bgr: tuple[int, int, int] = (225, 220, 215),
    center: tuple[int, int] = (100, 100),
    axes: tuple[int, int] = (46, 32),
) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((shape[0], shape[1], 3), bg_bgr, dtype=np.uint8)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(img, center, axes, 10.0, 0.0, 360.0, egg_bgr, -1)
    cv2.ellipse(mask, center, axes, 10.0, 0.0, 360.0, 1, -1)
    return img, mask > 0


def test_final_classical_yaml_matches_exp04_exactly() -> None:
    final_path = Path("configs/final_classical.yaml")
    exp_path = Path("configs/experiments.yaml")
    assert final_path.exists()
    assert exp_path.exists()

    final_cfg = load_classical_config(final_path)
    suite_cfg = load_experiments_config(exp_path)
    exp04_trials = [
        t for t in suite_cfg.experiments if t.experiment_id == "exp04_revised_candidate_filtering"
    ]
    assert len(exp04_trials) == 1
    assert final_cfg == exp04_trials[0].pipeline


def test_evaluate_rejects_non_evaluation_split(tmp_path: Path) -> None:
    cfg_path = tmp_path / "final.yaml"
    cfg_path.write_text(yaml.safe_dump({"name": "test_cfg"}), encoding="utf-8")

    with pytest.raises(EvaluationSplitError, match="strictly on 'evaluation'"):
        run_held_out_evaluation(
            config_path=cfg_path,
            split_name="development",
            output_dir=tmp_path / "out",
        )


def test_inference_stage_does_not_require_sam_masks(tmp_path: Path) -> None:
    img_dir = tmp_path / "valid" / "egg"
    img_dir.mkdir(parents=True)
    img, _ = _make_egg_image()
    rel = "valid/egg/sample_1.jpg"
    cv2.imwrite(str(tmp_path / rel), img)

    cfg = load_classical_config(Path("configs/final_classical.yaml"))
    preds = run_classical_inference_only(
        inference_rows=[{"relative_path": rel, "source_id": "sample_1"}],
        config=cfg,
        data_root=tmp_path,
        masks_dir=tmp_path / "pred_masks",
    )
    assert len(preds) == 1
    assert Path(preds[0]["pred_mask_path"]).exists()
    assert preds[0]["pred_mask"].shape == (200, 200)
    assert bool(preds[0]["pred_mask"].any()) is True


def test_run_held_out_evaluation_end_to_end_synthetic(tmp_path: Path) -> None:
    (tmp_path / "valid" / "egg").mkdir(parents=True)
    (tmp_path / "ref_masks").mkdir(parents=True)

    # 1 good primary eval, 1 low-contrast no-detection primary eval,
    # 1 bright-bg FP/wrong-region primary eval, 1 review_only eval, 1 dev image (must be skipped)
    img_good, mask_good = _make_egg_image(bg_bgr=(35, 35, 35), egg_bgr=(230, 225, 220))
    img_nodet, mask_nodet = _make_egg_image(bg_bgr=(220, 220, 220), egg_bgr=(220, 220, 220))
    img_fp, mask_fp = _make_egg_image(
        bg_bgr=(40, 40, 40), egg_bgr=(40, 40, 40), center=(40, 40), axes=(30, 20)
    )
    # Place a distracting white blob away from ref mask to induce FP + FN
    cv2.ellipse(img_fp, (110, 110), (35, 25), 0.0, 0.0, 360.0, (240, 240, 240), -1)
    img_rev, mask_rev = _make_egg_image(bg_bgr=(30, 30, 30), egg_bgr=(215, 215, 215))
    img_dev, mask_dev = _make_egg_image(bg_bgr=(30, 30, 30), egg_bgr=(220, 220, 220))

    specs = [
        ("valid/egg/ev_good.jpg", "evaluation", "ev_good", "primary_evaluation_eligible",
         True, True, False, False, True, img_good, mask_good),
        ("valid/egg/ev_nodet.jpg", "evaluation", "ev_nodet", "primary_evaluation_eligible",
         True, True, False, False, True, img_nodet, mask_nodet),
        ("valid/egg/ev_fp.jpg", "evaluation", "ev_fp", "primary_evaluation_eligible",
         True, True, False, False, True, img_fp, mask_fp),
        ("valid/egg/ev_rev.jpg", "evaluation", "ev_rev", "review_only",
         False, False, True, False, True, img_rev, mask_rev),
        ("valid/egg/dev_skip.jpg", "development", "dev_skip", "primary_evaluation_eligible",
         True, True, False, False, True, img_dev, mask_dev),
    ]

    manifest_rows = []
    split_rows = []
    for rel, sp, sid, cat, p_el, s_el, rev, exc, hvm, bgr, msk in specs:
        cv2.imwrite(str(tmp_path / rel), bgr)
        m_rel = f"ref_masks/{sid}.png"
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
        split_rows.append({"relative_path": rel, "split": sp, "source_id": sid})

    elig_path = tmp_path / "benchmark_eligibility.csv"
    split_path = tmp_path / "split.csv"
    pd.DataFrame.from_records(manifest_rows).to_csv(elig_path, index=False)
    pd.DataFrame.from_records(split_rows).to_csv(split_path, index=False)

    cfg_path = tmp_path / "final_classical.yaml"
    cfg_path.write_text(
        Path("configs/final_classical.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    exp_sum_path = tmp_path / "exp04_summary.json"
    exp_sum_path.write_text(
        json.dumps(
            {
                "experiment_id": "exp04_revised_candidate_filtering",
                "generated_at": "2026-12-02T01:56:05+00:00",
                "split": "development",
                "tiered_metrics": {
                    "primary": {
                        "metrics": {
                            "count": 63,
                            "detection_success_count": 42,
                            "detection_success_rate": 0.6667,
                            "iou": {"mean": 0.5275, "median": 0.6352, "std": 0.3501},
                            "dice": {"mean": 0.6063},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "results" / "evaluation"
    report_copy = tmp_path / "reports" / "phase4_evaluation_report.md"
    summary = run_held_out_evaluation(
        config_path=cfg_path,
        split_name="evaluation",
        eligibility_manifest_path=elig_path,
        split_manifest_path=split_path,
        data_root=tmp_path,
        output_dir=out_dir,
        exp_summary_path=exp_sum_path,
        exp_log_md_path=None,
        report_out_path=report_copy,
    )

    assert summary["split"] == "evaluation"
    assert summary["total_images"] == 4
    assert summary["primary_count"] == 3
    assert summary["secondary_count"] == 3
    assert summary["review_only_count"] == 1
    assert summary["secondary_identical_to_primary"] is True
    assert summary["metadata"]["config_sha256"] == compute_file_sha256(cfg_path)
    assert summary["metadata"]["source_experiment_id"] == "exp04_revised_candidate_filtering"

    per_df = pd.read_csv(out_dir / "per_image_metrics.csv")
    assert len(per_df) == 4
    assert set(per_df["split"]) == {"evaluation"}
    assert "dev_skip" not in set(per_df["source_id"])

    for key in [
        "final_run_metadata_json",
        "config_used_yaml",
        "per_image_metrics_csv",
        "evaluation_summary_json",
        "phase4_report_md",
        "metric_distributions_plot",
        "per_image_metrics_bar_plot",
        "best_median_worst_grid",
        "false_positive_grid",
        "false_negative_grid",
        "no_detection_grid",
    ]:
        assert Path(summary["outputs"][key]).exists(), f"Missing artifact: {key}"

    assert report_copy.exists()
    report_text = report_copy.read_text(encoding="utf-8")
    assert "identical to primary" in report_text.lower()
    assert summary["metadata"]["config_sha256"] in report_text
