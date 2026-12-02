"""Unit tests for Phase 2 benchmark-eligibility manifest and QA summary generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from egg_tracker.benchmark_eligibility import (
    EXCLUDED,
    PRIMARY_ELIGIBLE,
    REVIEW_ONLY,
    SECONDARY_ELIGIBLE,
    EligibilityManifestError,
    build_benchmark_eligibility_manifest,
    main,
    render_phase2_qa_summary_markdown,
    summarize_benchmark_eligibility,
)


def _write_synthetic_phase2_summary(tmp_path: Path) -> Path:
    masks_dir = tmp_path / "results" / "reference_masks_full" / "masks"
    masks_dir.mkdir(parents=True)

    for fname in ["clean_dev.png", "override_dev.png", "ambig_dev.png", "clean_eval.png"]:
        (masks_dir / fname).write_bytes(b"fake_png")

    rows = [
        {
            "relative_path": "train/egg/clean_dev.jpg",
            "split": "development",
            "source_id": "clean_dev",
            "status": "selected",
            "automatic_status": "selected",
            "override_applied": False,
            "requires_review": False,
            "mask_path": "results/reference_masks_full/masks/clean_dev.png",
            "overlay_path": "ov1.png",
            "metadata_path": "m1.json",
            "ambiguous_sheet_path": "",
            "total_score": 0.95,
            "score_margin": 0.25,
            "ambiguity_reasons": "",
            "failure_reason": "",
            "mask_type": "pretrained-model reference mask (not human ground truth)",
            "is_human_ground_truth": False,
        },
        {
            "relative_path": "train/egg/not_damaged_117.jpg",
            "split": "development",
            "source_id": "not_damaged_117",
            "status": "selected_with_override",
            "automatic_status": "ambiguous",
            "override_applied": True,
            "requires_review": False,
            "mask_path": "results/reference_masks_full/masks/override_dev.png",
            "overlay_path": "ov2.png",
            "metadata_path": "m2.json",
            "ambiguous_sheet_path": "rev2.png",
            "total_score": 0.68,
            "score_margin": 0.02,
            "ambiguity_reasons": "low_score_margin",
            "failure_reason": "",
            "mask_type": "pretrained-model reference mask with human prompt guidance",
            "is_human_ground_truth": False,
        },
        {
            "relative_path": "train/egg/ambig_dev.jpg",
            "split": "development",
            "source_id": "ambig_dev",
            "status": "ambiguous",
            "automatic_status": "ambiguous",
            "override_applied": False,
            "requires_review": True,
            "mask_path": "results/reference_masks_full/masks/ambig_dev.png",
            "overlay_path": "ov3.png",
            "metadata_path": "m3.json",
            "ambiguous_sheet_path": "rev3.png",
            "total_score": 0.85,
            "score_margin": 0.01,
            "ambiguity_reasons": "low_score_margin",
            "failure_reason": "",
            "mask_type": "pretrained-model reference mask (not human ground truth)",
            "is_human_ground_truth": False,
        },
        {
            "relative_path": "train/egg/failed_dev.jpg",
            "split": "development",
            "source_id": "failed_dev",
            "status": "failed",
            "automatic_status": "failed",
            "override_applied": False,
            "requires_review": False,
            "mask_path": "",
            "overlay_path": "ov4.png",
            "metadata_path": "m4.json",
            "ambiguous_sheet_path": "",
            "total_score": None,
            "score_margin": None,
            "ambiguity_reasons": "",
            "failure_reason": "all_candidates_rejected",
            "mask_type": "pretrained-model reference mask (not human ground truth)",
            "is_human_ground_truth": False,
        },
        {
            "relative_path": "valid/egg/clean_eval.jpg",
            "split": "evaluation",
            "source_id": "clean_eval",
            "status": "selected",
            "automatic_status": "selected",
            "override_applied": False,
            "requires_review": False,
            "mask_path": "results/reference_masks_full/masks/clean_eval.png",
            "overlay_path": "ov5.png",
            "metadata_path": "m5.json",
            "ambiguous_sheet_path": "",
            "total_score": 0.96,
            "score_margin": 0.30,
            "ambiguity_reasons": "",
            "failure_reason": "",
            "mask_type": "pretrained-model reference mask (not human ground truth)",
            "is_human_ground_truth": False,
        },
    ]
    summary_csv = tmp_path / "results" / "reference_masks_full" / "summary.csv"
    pd.DataFrame.from_records(rows).to_csv(summary_csv, index=False)
    return summary_csv


def test_build_eligibility_manifest_and_qa_summary(tmp_path: Path) -> None:
    summary_csv = _write_synthetic_phase2_summary(tmp_path)
    manifest_df = build_benchmark_eligibility_manifest(
        summary_csv_path=summary_csv,
        verify_mask_files=True,
        repo_root=tmp_path,
        generated_at="2026-12-02T00:00:00+00:00",
    )

    assert len(manifest_df) == 5
    by_src = manifest_df.set_index("source_id")

    assert by_src.loc["clean_dev", "eligibility_category"] == PRIMARY_ELIGIBLE
    assert bool(by_src.loc["clean_dev", "primary_evaluation_eligible"]) is True
    assert bool(by_src.loc["clean_dev", "secondary_evaluation_eligible"]) is True

    assert by_src.loc["not_damaged_117", "eligibility_category"] == SECONDARY_ELIGIBLE
    assert bool(by_src.loc["not_damaged_117", "primary_evaluation_eligible"]) is False
    assert bool(by_src.loc["not_damaged_117", "secondary_evaluation_eligible"]) is True

    assert by_src.loc["ambig_dev", "eligibility_category"] == REVIEW_ONLY
    assert bool(by_src.loc["ambig_dev", "review_only"]) is True
    assert bool(by_src.loc["ambig_dev", "has_valid_mask"]) is True
    assert bool(by_src.loc["ambig_dev", "secondary_evaluation_eligible"]) is False

    assert by_src.loc["failed_dev", "eligibility_category"] == EXCLUDED
    assert bool(by_src.loc["failed_dev", "excluded"]) is True
    assert bool(by_src.loc["failed_dev", "has_valid_mask"]) is False

    qa = summarize_benchmark_eligibility(manifest_df, source_summary_csv=summary_csv)
    assert qa["counts_by_split"]["development"]["primary_cohort_total"] == 1
    assert qa["counts_by_split"]["development"]["secondary_cohort_total"] == 2
    assert qa["counts_by_split"]["development"]["review_only"] == 1
    assert qa["counts_by_split"]["development"]["excluded"] == 1
    assert qa["counts_by_split"]["evaluation"]["primary_cohort_total"] == 1
    assert qa["totals"]["valid_masks_total"] == 4

    md = render_phase2_qa_summary_markdown(qa)
    assert "primary_evaluation_eligible" in md
    assert "secondary_evaluation_eligible" in md
    assert "review_only" in md
    assert "excluded" in md


def test_eligibility_manifest_rejects_inconsistent_rows(tmp_path: Path) -> None:
    summary_csv = _write_synthetic_phase2_summary(tmp_path)
    df = pd.read_csv(summary_csv)
    df.loc[df["source_id"] == "failed_dev", "mask_path"] = "unexpected_mask.png"
    df.to_csv(summary_csv, index=False)

    with pytest.raises(EligibilityManifestError, match="unexpectedly has mask_path"):
        build_benchmark_eligibility_manifest(summary_csv, verify_mask_files=False)


def test_benchmark_eligibility_cli_writes_outputs(tmp_path: Path) -> None:
    summary_csv = _write_synthetic_phase2_summary(tmp_path)
    out_csv = tmp_path / "manifests" / "benchmark_eligibility.csv"
    out_json = tmp_path / "manifests" / "benchmark_eligibility_summary.json"
    out_md = tmp_path / "docs" / "phase2_qa_summary.md"

    rc = main(
        [
            "--summary-csv",
            str(summary_csv),
            "--out-csv",
            str(out_csv),
            "--out-summary-json",
            str(out_json),
            "--out-summary-md",
            str(out_md),
            "--skip-file-check",
        ]
    )
    assert rc == 0
    assert out_csv.exists()
    assert out_json.exists()
    assert out_md.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total_images"] == 5
