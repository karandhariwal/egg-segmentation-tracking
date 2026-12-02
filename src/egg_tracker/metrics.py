"""Binary segmentation metrics and tiered benchmark reporting utilities.

Empty-mask convention:
- When both predicted and reference masks are empty (`TP + FP + FN == 0`),
  `iou = 1.0`, `dice = 1.0`, `precision = 1.0`, `recall = 1.0`, and
  `detection_success = True`.
- When the predicted mask is empty while the reference mask is non-empty (missed
  egg), or the reference mask is empty while the predicted mask is non-empty
  (false positive), `iou = 0.0`, `dice = 0.0`, `precision = 0.0`, `recall = 0.0`,
  and `detection_success = False`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MaskMetrics:
    """Pixel-level overlap and detection metrics for one prediction/reference pair."""

    tp: int
    fp: int
    fn: int
    tn: int
    pred_area_px: int
    ref_area_px: int
    total_pixels: int
    pred_area_fraction: float
    ref_area_fraction: float
    iou: float
    dice: float
    precision: float
    recall: float
    has_prediction: bool
    has_reference: bool
    detection_success: bool


def _to_bool_mask(mask: np.ndarray, name: str) -> np.ndarray:
    """Validate and convert an array into a 2D boolean mask."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"{name} mask must be 2D; got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} mask must be non-empty.")
    return arr > 0


def compute_mask_metrics(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    iou_success_threshold: float = 0.50,
) -> MaskMetrics:
    """Compute IoU, Dice/F1, precision, recall, and detection success for binary masks."""
    if not 0.0 < iou_success_threshold <= 1.0:
        raise ValueError(
            f"iou_success_threshold must be in (0, 1]; got {iou_success_threshold}."
        )

    pred = _to_bool_mask(pred_mask, "Predicted")
    ref = _to_bool_mask(ref_mask, "Reference")
    if pred.shape != ref.shape:
        raise ValueError(
            f"Mask shapes must match; got pred={pred.shape} vs ref={ref.shape}."
        )

    tp = int(np.logical_and(pred, ref).sum())
    fp = int(np.logical_and(pred, np.logical_not(ref)).sum())
    fn = int(np.logical_and(np.logical_not(pred), ref).sum())
    tn = int(np.logical_and(np.logical_not(pred), np.logical_not(ref)).sum())

    pred_area = tp + fp
    ref_area = tp + fn
    total_px = pred.size

    if pred_area == 0 and ref_area == 0:
        iou = 1.0
        dice = 1.0
        precision = 1.0
        recall = 1.0
    elif pred_area == 0 or ref_area == 0:
        iou = 0.0
        dice = 0.0
        precision = 0.0
        recall = 0.0
    else:
        iou = tp / float(tp + fp + fn)
        dice = (2.0 * tp) / float(2 * tp + fp + fn)
        precision = tp / float(tp + fp)
        recall = tp / float(tp + fn)

    return MaskMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        pred_area_px=pred_area,
        ref_area_px=ref_area,
        total_pixels=total_px,
        pred_area_fraction=pred_area / float(total_px),
        ref_area_fraction=ref_area / float(total_px),
        iou=float(iou),
        dice=float(dice),
        precision=float(precision),
        recall=float(recall),
        has_prediction=pred_area > 0,
        has_reference=ref_area > 0,
        detection_success=bool(iou >= iou_success_threshold),
    )


def _metric_distribution(values: pd.Series) -> dict[str, float | None]:
    """Compute summary statistics for a single metric column."""
    if values.empty:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    arr = values.astype(float).to_numpy()
    return {
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def aggregate_mask_metrics(
    per_image_df: pd.DataFrame,
    iou_success_threshold: float = 0.50,
) -> dict[str, Any]:
    """Aggregate per-image binary segmentation metrics into summary statistics."""
    count = int(len(per_image_df))
    if count == 0:
        return {
            "count": 0,
            "detected_count": 0,
            "detection_rate": None,
            "detection_success_count": 0,
            "detection_success_rate": None,
            "iou_success_threshold": float(iou_success_threshold),
            "iou": _metric_distribution(pd.Series(dtype=float)),
            "dice": _metric_distribution(pd.Series(dtype=float)),
            "precision": _metric_distribution(pd.Series(dtype=float)),
            "recall": _metric_distribution(pd.Series(dtype=float)),
        }

    detected_count = int(per_image_df["has_prediction"].astype(bool).sum())
    success_count = int((per_image_df["iou"].astype(float) >= iou_success_threshold).sum())

    return {
        "count": count,
        "detected_count": detected_count,
        "detection_rate": round(detected_count / float(count), 4),
        "detection_success_count": success_count,
        "detection_success_rate": round(success_count / float(count), 4),
        "iou_success_threshold": float(iou_success_threshold),
        "iou": _metric_distribution(per_image_df["iou"]),
        "dice": _metric_distribution(per_image_df["dice"]),
        "precision": _metric_distribution(per_image_df["precision"]),
        "recall": _metric_distribution(per_image_df["recall"]),
    }


def build_tiered_metric_reports(
    per_image_df: pd.DataFrame,
    iou_success_threshold: float = 0.50,
) -> dict[str, Any]:
    """Build primary, secondary, and clearly labeled optional/full metric summaries.

    - `primary`: `primary_evaluation_eligible` only (clean automatic SAM masks).
    - `secondary`: `secondary_evaluation_eligible` (clean automatic + documented override).
    - `optional_full`: all evaluated rows with valid masks, including `review_only`
      ambiguous SAM masks (supplementary sensitivity analysis only).
    """
    primary_df = per_image_df.loc[
        per_image_df["primary_evaluation_eligible"].astype(bool)
    ]
    secondary_df = per_image_df.loc[
        per_image_df["secondary_evaluation_eligible"].astype(bool)
    ]
    full_df = per_image_df.loc[per_image_df["has_valid_mask"].astype(bool)]

    return {
        "primary": {
            "cohort": "primary_evaluation_eligible",
            "description": "Clean automatic SAM reference masks only",
            "metrics": aggregate_mask_metrics(primary_df, iou_success_threshold),
        },
        "secondary": {
            "cohort": "secondary_evaluation_eligible",
            "description": "Clean automatic SAM masks plus documented prompt-guided override",
            "metrics": aggregate_mask_metrics(secondary_df, iou_success_threshold),
        },
        "optional_full": {
            "cohort": "optional_full_with_ambiguous",
            "description": (
                "SUPPLEMENTARY ONLY: includes review_only ambiguous automatic SAM masks "
                "(not equally reliable as primary/secondary references)"
            ),
            "metrics": aggregate_mask_metrics(full_df, iou_success_threshold),
        },
    }


def _format_tier_row(label: str, tier_entry: dict[str, Any]) -> str:
    m = tier_entry["metrics"]
    if m["count"] == 0:
        return f"| {label} | 0 | - | - | - | - | - | - | - |"
    return (
        f"| {label} | {m['count']} | "
        f"{m['iou']['mean']:.4f} | {m['iou']['median']:.4f} | {m['iou']['std']:.4f} | "
        f"{m['dice']['mean']:.4f} | {m['precision']['mean']:.4f} | {m['recall']['mean']:.4f} | "
        f"{m['detection_success_rate']:.4f} |"
    )


def render_tiered_metrics_markdown(
    tiered_report: dict[str, Any],
    split_label: str,
) -> str:
    """Render separated Primary, Secondary, and Optional Full-Cohort Markdown tables."""
    header = (
        "| Tier / Cohort | N | Mean IoU | Median IoU | Std IoU | "
        "Mean Dice | Mean Precision | Mean Recall | Det. Success (IoU >= 0.5) |"
    )
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

    lines = [
        f"### Primary Metric Table ({split_label} — Clean Automatic References Only)",
        "",
        header,
        sep,
        _format_tier_row("Primary (`primary_evaluation_eligible`)", tiered_report["primary"]),
        "",
        f"### Secondary Metric Table ({split_label} — Clean Automatic + Documented Prompt-Guided)",
        "",
        header,
        sep,
        _format_tier_row("Secondary (`secondary_evaluation_eligible`)", tiered_report["secondary"]),
        "",
        (
            f"### Optional / Full-Cohort Supplementary Analysis ({split_label} — "
            "Includes `review_only` Ambiguous Masks)"
        ),
        "",
        (
            "> **Note:** Ambiguous pretrained SAM masks (`review_only`) are less reliable than "
            "`primary_evaluation_eligible` references; report this table strictly as supplementary "
            "context."
        ),
        "",
        header,
        sep,
        _format_tier_row(
            "Optional Full (`has_valid_mask`, includes `review_only`)",
            tiered_report["optional_full"],
        ),
        "",
    ]
    return "\n".join(lines)
