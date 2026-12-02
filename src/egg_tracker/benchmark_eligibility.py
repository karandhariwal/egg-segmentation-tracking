"""Phase 2 benchmark-eligibility manifest and QA summary generator.

Derives benchmark-eligibility tiers from a Phase 2 SAM reference-mask summary
CSV without modifying masks, split manifests, SAM config, or prompt overrides.

IMPORTANT: Pretrained SAM reference masks (whether automatic or prompt-guided)
are NOT human pixel-level ground truth. Ambiguous and failed pretrained masks
cannot be treated as equally reliable reference masks.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

PRIMARY_ELIGIBLE = "primary_evaluation_eligible"
SECONDARY_ELIGIBLE = "secondary_evaluation_eligible"
REVIEW_ONLY = "review_only"
EXCLUDED = "excluded"

ELIGIBILITY_CATEGORIES: tuple[str, ...] = (
    PRIMARY_ELIGIBLE,
    SECONDARY_ELIGIBLE,
    REVIEW_ONLY,
    EXCLUDED,
)

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    PRIMARY_ELIGIBLE: "Clean automatic SAM masks only",
    SECONDARY_ELIGIBLE: "Documented prompt-guided SAM mask only (not_damaged_117)",
    REVIEW_ONLY: "Ambiguous automatic SAM masks (preserved; optional full analysis only)",
    EXCLUDED: "Failed SAM images with no valid mask output",
}


class EligibilityManifestError(ValueError):
    """Raised when Phase 2 summary inputs violate expected QA invariants."""


@dataclass(frozen=True)
class EligibilityClassification:
    """Eligibility category and boolean cohort flags for a single dataset image."""

    eligibility_category: str
    primary_evaluation_eligible: bool
    secondary_evaluation_eligible: bool
    review_only: bool
    excluded: bool
    has_valid_mask: bool
    eligibility_reason: str


def _parse_bool(value: Any) -> bool:
    """Parse CSV boolean-like values reliably."""
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", ""}:
        return False
    raise EligibilityManifestError(f"Unexpected boolean value in Phase 2 summary: {value!r}")


def _clean_optional_str(value: Any) -> str:
    """Return stripped string or empty string for NaN/None."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def classify_phase2_row(
    row: pd.Series | dict[str, Any],
    verify_mask_files: bool = False,
    repo_root: Path = Path("."),
) -> EligibilityClassification:
    """Classify one Phase 2 summary row into benchmark-eligibility categories."""
    rel_path = _clean_optional_str(row["relative_path"])
    status = _clean_optional_str(row["status"])
    auto_status = _clean_optional_str(row.get("automatic_status", status))
    override_applied = _parse_bool(row.get("override_applied", False))
    mask_path = _clean_optional_str(row.get("mask_path"))

    if status == "selected":
        if override_applied or auto_status != "selected":
            raise EligibilityManifestError(
                f"Inconsistent 'selected' row for {rel_path}: "
                f"automatic_status={auto_status!r}, override_applied={override_applied}"
            )
        if not mask_path:
            raise EligibilityManifestError(f"Missing mask_path for selected image {rel_path}")
        if verify_mask_files and not (repo_root / mask_path).exists():
            raise EligibilityManifestError(f"Mask file not found on disk: {repo_root / mask_path}")
        return EligibilityClassification(
            eligibility_category=PRIMARY_ELIGIBLE,
            primary_evaluation_eligible=True,
            secondary_evaluation_eligible=True,
            review_only=False,
            excluded=False,
            has_valid_mask=True,
            eligibility_reason="Clean automatic SAM reference mask passed all QA checks.",
        )

    if status == "selected_with_override":
        if not override_applied:
            raise EligibilityManifestError(
                f"Row {rel_path} has status='selected_with_override' but override_applied=False."
            )
        if not mask_path:
            raise EligibilityManifestError(
                f"Missing mask_path for prompt-guided image {rel_path}"
            )
        if verify_mask_files and not (repo_root / mask_path).exists():
            raise EligibilityManifestError(f"Mask file not found on disk: {repo_root / mask_path}")
        return EligibilityClassification(
            eligibility_category=SECONDARY_ELIGIBLE,
            primary_evaluation_eligible=False,
            secondary_evaluation_eligible=True,
            review_only=False,
            excluded=False,
            has_valid_mask=True,
            eligibility_reason=(
                "Documented human point-prompt guidance resolved automatic SAM ambiguity; "
                "included in secondary evaluation only."
            ),
        )

    if status == "ambiguous":
        if override_applied or auto_status != "ambiguous":
            raise EligibilityManifestError(
                f"Inconsistent 'ambiguous' row for {rel_path}: "
                f"automatic_status={auto_status!r}, override_applied={override_applied}"
            )
        if not mask_path:
            raise EligibilityManifestError(f"Missing preserved mask_path for ambiguous {rel_path}")
        if verify_mask_files and not (repo_root / mask_path).exists():
            raise EligibilityManifestError(f"Mask file not found on disk: {repo_root / mask_path}")
        return EligibilityClassification(
            eligibility_category=REVIEW_ONLY,
            primary_evaluation_eligible=False,
            secondary_evaluation_eligible=False,
            review_only=True,
            excluded=False,
            has_valid_mask=True,
            eligibility_reason=(
                "Ambiguous automatic SAM mask; preserved for review and optional full analysis "
                "only, excluded from primary and secondary benchmarks."
            ),
        )

    if status == "failed":
        if mask_path:
            raise EligibilityManifestError(
                f"Failed image {rel_path} unexpectedly has mask_path={mask_path!r}"
            )
        return EligibilityClassification(
            eligibility_category=EXCLUDED,
            primary_evaluation_eligible=False,
            secondary_evaluation_eligible=False,
            review_only=False,
            excluded=True,
            has_valid_mask=False,
            eligibility_reason=(
                "All SAM candidates failed admissibility thresholds; no valid mask output."
            ),
        )

    raise EligibilityManifestError(f"Unknown Phase 2 status {status!r} for {rel_path}")


def build_benchmark_eligibility_manifest(
    summary_csv_path: Path,
    verify_mask_files: bool = True,
    repo_root: Path = Path("."),
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Build the benchmark-eligibility DataFrame from a Phase 2 summary CSV."""
    if not summary_csv_path.exists():
        raise FileNotFoundError(f"Phase 2 summary CSV not found: {summary_csv_path}")

    summary_df = pd.read_csv(summary_csv_path)
    required_cols = {"relative_path", "split", "source_id", "status", "mask_path"}
    missing = required_cols - set(summary_df.columns)
    if missing:
        raise EligibilityManifestError(
            f"Phase 2 summary CSV missing required columns: {sorted(missing)}"
        )

    timestamp = generated_at or datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    for _, row in summary_df.iterrows():
        cls = classify_phase2_row(
            row=row,
            verify_mask_files=verify_mask_files,
            repo_root=repo_root,
        )
        records.append(
            {
                "relative_path": _clean_optional_str(row["relative_path"]),
                "split": _clean_optional_str(row["split"]),
                "source_id": _clean_optional_str(row["source_id"]),
                "phase2_status": _clean_optional_str(row["status"]),
                "automatic_status": _clean_optional_str(row.get("automatic_status", "")),
                "override_applied": _parse_bool(row.get("override_applied", False)),
                "requires_review": _parse_bool(row.get("requires_review", False)),
                "eligibility_category": cls.eligibility_category,
                "primary_evaluation_eligible": cls.primary_evaluation_eligible,
                "secondary_evaluation_eligible": cls.secondary_evaluation_eligible,
                "review_only": cls.review_only,
                "excluded": cls.excluded,
                "has_valid_mask": cls.has_valid_mask,
                "eligibility_reason": cls.eligibility_reason,
                "mask_path": _clean_optional_str(row.get("mask_path")),
                "overlay_path": _clean_optional_str(row.get("overlay_path")),
                "metadata_path": _clean_optional_str(row.get("metadata_path")),
                "ambiguous_sheet_path": _clean_optional_str(row.get("ambiguous_sheet_path")),
                "total_score": row.get("total_score"),
                "score_margin": row.get("score_margin"),
                "ambiguity_reasons": _clean_optional_str(row.get("ambiguity_reasons")),
                "failure_reason": _clean_optional_str(row.get("failure_reason")),
                "mask_type": _clean_optional_str(row.get("mask_type")),
                "is_human_ground_truth": _parse_bool(row.get("is_human_ground_truth", False)),
                "source_summary_csv": summary_csv_path.as_posix(),
                "generated_at": timestamp,
            }
        )

    manifest_df = pd.DataFrame.from_records(records)
    manifest_df = manifest_df.sort_values("relative_path").reset_index(drop=True)
    return manifest_df


def summarize_benchmark_eligibility(
    manifest_df: pd.DataFrame,
    source_summary_csv: Path | None = None,
) -> dict[str, Any]:
    """Compute QA counts by split, mutually exclusive category, and benchmark cohort."""
    splits = ("development", "evaluation")
    counts_by_split: dict[str, dict[str, int]] = {}
    for split_name in splits:
        sub = manifest_df.loc[manifest_df["split"] == split_name]
        counts_by_split[split_name] = {
            "primary_evaluation_eligible_only": int(
                (sub["eligibility_category"] == PRIMARY_ELIGIBLE).sum()
            ),
            "secondary_evaluation_eligible_delta": int(
                (sub["eligibility_category"] == SECONDARY_ELIGIBLE).sum()
            ),
            "review_only": int((sub["eligibility_category"] == REVIEW_ONLY).sum()),
            "excluded": int((sub["eligibility_category"] == EXCLUDED).sum()),
            "total": int(len(sub)),
            "primary_cohort_total": int(sub["primary_evaluation_eligible"].sum()),
            "secondary_cohort_total": int(sub["secondary_evaluation_eligible"].sum()),
            "valid_masks_total": int(sub["has_valid_mask"].sum()),
        }

    totals = {
        key: sum(counts_by_split[sp][key] for sp in splits)
        for key in counts_by_split["development"]
    }

    prompt_guided_rows = manifest_df.loc[
        manifest_df["eligibility_category"] == SECONDARY_ELIGIBLE,
        ["relative_path", "split", "source_id", "mask_path"],
    ].to_dict(orient="records")

    excluded_rows = manifest_df.loc[
        manifest_df["eligibility_category"] == EXCLUDED,
        ["relative_path", "split", "source_id", "failure_reason"],
    ].to_dict(orient="records")

    return {
        "policy_note": (
            "Pretrained SAM masks are model-generated reference masks, not human ground truth. "
            "Ambiguous and failed pretrained masks cannot be treated as equally reliable "
            "reference masks. All 106 generated masks (and 2 failure records) are preserved, "
            "while benchmark reporting separates primary (clean automatic), secondary "
            "(clean automatic + documented prompt-guided), and optional full analysis "
            "(including ambiguous masks)."
        ),
        "source_summary_csv": source_summary_csv.as_posix() if source_summary_csv else None,
        "generated_at": (
            str(manifest_df["generated_at"].iloc[0])
            if not manifest_df.empty
            else datetime.now(timezone.utc).isoformat()
        ),
        "total_images": int(len(manifest_df)),
        "counts_by_split": counts_by_split,
        "totals": totals,
        "prompt_guided_overrides": prompt_guided_rows,
        "excluded_images": excluded_rows,
    }


def render_phase2_qa_summary_markdown(summary: dict[str, Any]) -> str:
    """Render one clean Phase 2 QA summary Markdown table and policy notes."""
    dev = summary["counts_by_split"]["development"]
    evl = summary["counts_by_split"]["evaluation"]
    tot = summary["totals"]

    lines = [
        "# Phase 2 Quality Control & Benchmark-Eligibility Summary",
        "",
        "> **Reference-Mask Policy:** Pretrained SAM masks are *pretrained-model reference masks*, "
        "not human pixel-level ground truth. Ambiguous (`review_only`) and failed (`excluded`) "
        "pretrained masks cannot be treated as equally reliable reference masks. Masks for "
        "all 106 segmented images (plus 2 failure records across all 108 labeled images) are "
        "preserved, and downstream metric reporting separates primary, secondary, and optional "
        "full-cohort analyses.",
        "",
        "## Phase 2 QA Summary Table (Counts by Split and Eligibility Category)",
        "",
        (
            "| Eligibility Category / Benchmark Cohort | Definition | "
            "Development | Evaluation | Total |"
        ),
        "| :--- | :--- | ---: | ---: | ---: |",
        (
            "| `primary_evaluation_eligible` | Clean automatic SAM masks only "
            "(`status == selected`) | "
            f"{dev['primary_evaluation_eligible_only']} | "
            f"{evl['primary_evaluation_eligible_only']} | "
            f"{tot['primary_evaluation_eligible_only']} |"
        ),
        (
            "| `secondary_evaluation_eligible` (prompt-guided delta) | "
            "Documented prompt-guided mask (`not_damaged_117` only) | "
            f"{dev['secondary_evaluation_eligible_delta']} | "
            f"{evl['secondary_evaluation_eligible_delta']} | "
            f"{tot['secondary_evaluation_eligible_delta']} |"
        ),
        (
            "| `review_only` | Ambiguous automatic SAM masks (excluded from primary/secondary) | "
            f"{dev['review_only']} | {evl['review_only']} | {tot['review_only']} |"
        ),
        (
            "| `excluded` | Failed SAM images with no valid mask output | "
            f"{dev['excluded']} | {evl['excluded']} | {tot['excluded']} |"
        ),
        (
            f"| **All labeled images (partition sum)** | **Complete Phase 1 split manifest** | "
            f"**{dev['total']}** | **{evl['total']}** | **{tot['total']}** |"
        ),
        (
            "| **Cumulative `secondary_evaluation_eligible` cohort** | "
            "Clean automatic + documented prompt-guided mask | "
            f"**{dev['secondary_cohort_total']}** | **{evl['secondary_cohort_total']}** | "
            f"**{tot['secondary_cohort_total']}** |"
        ),
        (
            "| **Preserved valid masks (`has_valid_mask`)** | "
            "Primary + prompt-guided + `review_only` (optional full analysis) | "
            f"**{dev['valid_masks_total']}** | **{evl['valid_masks_total']}** | "
            f"**{tot['valid_masks_total']}** |"
        ),
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for generating the benchmark-eligibility manifest."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the Phase 2 benchmark-eligibility manifest and QA summary table "
            "from a completed Phase 2 reference-mask summary CSV."
        )
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/reference_masks_full/summary.csv"),
        help="Input Phase 2 summary CSV (default: results/reference_masks_full/summary.csv).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/manifests/benchmark_eligibility.csv"),
        help="Output benchmark-eligibility manifest CSV.",
    )
    parser.add_argument(
        "--out-summary-json",
        type=Path,
        default=Path("results/manifests/benchmark_eligibility_summary.json"),
        help="Output JSON QA summary path.",
    )
    parser.add_argument(
        "--out-summary-md",
        type=Path,
        default=Path("docs/phase2_qa_summary.md"),
        help="Output Markdown QA summary table path.",
    )
    parser.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Skip verifying that mask_path files exist on disk.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m egg_tracker.benchmark_eligibility`."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    manifest_df = build_benchmark_eligibility_manifest(
        summary_csv_path=args.summary_csv,
        verify_mask_files=not args.skip_file_check,
        repo_root=Path("."),
    )
    summary = summarize_benchmark_eligibility(manifest_df, source_summary_csv=args.summary_csv)
    summary_md = render_phase2_qa_summary_markdown(summary)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(args.out_csv, index=False)

    args.out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    args.out_summary_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary_md.write_text(summary_md, encoding="utf-8")

    logger.info(
        "Wrote benchmark-eligibility manifest (%d rows) -> %s",
        len(manifest_df),
        args.out_csv.as_posix(),
    )
    logger.info("Wrote Phase 2 QA summary -> %s", args.out_summary_md.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
