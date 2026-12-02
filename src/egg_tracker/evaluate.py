"""Phase 4 / Task 3 held-out evaluation for the locked classical pipeline.

Evaluates a locked classical OpenCV configuration (`configs/final_classical.yaml`)
on the held-out `evaluation` split. Strictly enforces two-stage execution:
  Stage 1: Run classical inference on raw evaluation images ONLY (SAM reference
           masks are never loaded or accessed during inference).
  Stage 2: Compute overlap metrics against existing pretrained SAM reference
           masks and generate tiered tables, distributions, plots, qualitative
           grids, final-run metadata, and a concise Markdown report.

IMPORTANT: Pretrained SAM masks are model-generated reference masks, NOT human
ground truth. Primary (17 clean automatic masks), secondary (identical to primary
because 0 prompt-guided masks exist in `evaluation`), and optional supplementary
full-cohort (22 valid masks including 5 less-reliable `review_only` masks)
results are always reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from egg_tracker.classical import (  # noqa: E402
    ClassicalPipelineConfig,
    classical_config_to_dict,
    load_classical_config,
    load_image_bgr,
    render_classical_overlay,
    segment_image,
)
from egg_tracker.metrics import (  # noqa: E402
    build_tiered_metric_reports,
    compute_mask_metrics,
)
from egg_tracker.split import EVALUATION_SPLIT  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_SELECTION_RULE: tuple[str, ...] = (
    "1. Maximize mean IoU on the primary development cohort (63 clean automatic reference masks).",
    "2. Break ties using detection-success rate at IoU >= 0.50.",
    "3. Then use median IoU.",
    "4. Prefer the simpler pipeline if results are effectively tied.",
    "5. Do not choose a method based only on a few attractive visual examples.",
)

TRACKED_DEPENDENCIES: tuple[str, ...] = (
    "egg-segmentation-tracking",
    "opencv-python",
    "numpy",
    "pandas",
    "matplotlib",
    "pillow",
    "pyyaml",
    "scikit-image",
    "scipy",
    "tqdm",
)


class EvaluationSplitError(ValueError):
    """Raised when Phase 4 evaluation is invoked on a non-evaluation split or invalid manifest."""


def compute_file_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest for `path`."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_dependency_versions() -> dict[str, str]:
    """Collect runtime Python, OS, and package versions for provenance metadata."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in TRACKED_DEPENDENCIES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _load_binary_mask_png(mask_path: Path) -> np.ndarray:
    """Load a binary PNG mask as a 2D boolean numpy array."""
    if not mask_path.exists():
        raise FileNotFoundError(f"Reference mask PNG not found: {mask_path}")
    with Image.open(mask_path) as img:
        arr = np.asarray(img.convert("L"))
    return arr > 0


def load_evaluation_cohort(
    eligibility_manifest_path: Path,
    split_manifest_path: Path | None = Path("results/manifests/split.csv"),
) -> pd.DataFrame:
    """Load held-out `evaluation` rows from the benchmark-eligibility manifest.

    Validates that no non-evaluation rows exist in the returned cohort and, when
    `split_manifest_path` exists, checks that `evaluation` image sets match.
    """
    if not eligibility_manifest_path.exists():
        raise FileNotFoundError(
            f"Benchmark-eligibility manifest not found: {eligibility_manifest_path}"
        )

    df = pd.read_csv(eligibility_manifest_path)
    required = {
        "relative_path",
        "split",
        "source_id",
        "eligibility_category",
        "primary_evaluation_eligible",
        "secondary_evaluation_eligible",
        "review_only",
        "excluded",
        "has_valid_mask",
        "mask_path",
    }
    missing = required - set(df.columns)
    if missing:
        raise EvaluationSplitError(
            f"Eligibility manifest missing required columns: {sorted(missing)}"
        )

    eval_df = df.loc[df["split"] == EVALUATION_SPLIT].copy()
    if eval_df.empty:
        raise EvaluationSplitError(
            f"No '{EVALUATION_SPLIT}' rows found in {eligibility_manifest_path}."
        )
    if (eval_df["split"] != EVALUATION_SPLIT).any():
        raise EvaluationSplitError("Non-evaluation row leaked into Phase 4 cohort.")

    if split_manifest_path is not None and split_manifest_path.exists():
        split_df = pd.read_csv(split_manifest_path)
        if {"relative_path", "split"}.issubset(split_df.columns):
            expected_eval = set(
                split_df.loc[split_df["split"] == EVALUATION_SPLIT, "relative_path"].astype(str)
            )
            actual_eval = set(eval_df["relative_path"].astype(str))
            if expected_eval and expected_eval != actual_eval:
                raise EvaluationSplitError(
                    "Evaluation cohort mismatch between split manifest and eligibility manifest."
                )

    return eval_df.sort_values("relative_path").reset_index(drop=True)


def run_classical_inference_only(
    inference_rows: Sequence[dict[str, str]],
    config: ClassicalPipelineConfig,
    data_root: Path,
    masks_dir: Path,
) -> list[dict[str, Any]]:
    """Stage 1: Run classical inference on raw evaluation images without SAM masks.

    Accepts only image paths and source IDs (`relative_path`, `source_id`) so
    SAM reference mask paths are structurally inaccessible during inference.
    """
    masks_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []

    for item in inference_rows:
        rel_path = str(item["relative_path"])
        img_path = data_root / rel_path
        if not img_path.exists():
            raise FileNotFoundError(f"Evaluation image not found: {img_path}")

        bgr = load_image_bgr(img_path)
        t0 = time.perf_counter()
        seg_res = segment_image(bgr, config)
        runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        safe_stem = rel_path.replace("/", "__").replace(".jpg", "")
        pred_mask_out = masks_dir / f"{safe_stem}.png"
        Image.fromarray(seg_res.selected_mask.astype(np.uint8) * 255).save(pred_mask_out)

        selected = seg_res.selected_instance
        predictions.append(
            {
                "relative_path": rel_path,
                "safe_stem": safe_stem,
                "pred_mask": seg_res.selected_mask,
                "pred_mask_path": pred_mask_out.as_posix(),
                "chosen_polarity": seg_res.chosen_polarity,
                "num_total_candidates": len(seg_res.all_candidates),
                "num_admissible_candidates": len(seg_res.admissible_instances),
                "selected_score": float(selected.total_score) if selected else None,
                "selected_solidity": float(selected.solidity) if selected else None,
                "selected_ellipse_iou": float(selected.ellipse_iou) if selected else None,
                "selected_aspect_ratio": float(selected.aspect_ratio) if selected else None,
                "selected_border_touch": (
                    float(selected.border_touch_fraction) if selected else None
                ),
                "failure_reason": seg_res.failure_reason or "",
                "runtime_ms": runtime_ms,
            }
        )

    return predictions


def render_tp_fp_fn_error_map(
    image_bgr: np.ndarray,
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    title: str = "",
    alpha: float = 0.55,
) -> np.ndarray:
    """Render pixel-level TP (green), FP (red), and FN (blue) overlay on BGR image."""
    tp_mask = np.logical_and(pred_mask, ref_mask)
    fp_mask = np.logical_and(pred_mask, np.logical_not(ref_mask))
    fn_mask = np.logical_and(np.logical_not(pred_mask), ref_mask)

    overlay = image_bgr.copy()
    overlay[tp_mask] = (40, 200, 40)
    overlay[fp_mask] = (40, 40, 235)
    overlay[fn_mask] = (235, 140, 40)

    blended = cv2.addWeighted(overlay, alpha, image_bgr, 1.0 - alpha, 0.0)
    mask_any = np.logical_or(pred_mask, ref_mask)
    canvas = np.where(mask_any[:, :, None], blended, image_bgr)

    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            title,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _compute_iou_histogram_bins(ious: pd.Series) -> dict[str, int]:
    """Count images falling into standard IoU intervals."""
    vals = ious.astype(float).to_numpy()
    return {
        "[0.00, 0.25)": int(np.sum((vals >= 0.0) & (vals < 0.25))),
        "[0.25, 0.50)": int(np.sum((vals >= 0.25) & (vals < 0.50))),
        "[0.50, 0.75)": int(np.sum((vals >= 0.50) & (vals < 0.75))),
        "[0.75, 1.00]": int(np.sum((vals >= 0.75) & (vals <= 1.00))),
    }


def _compute_cohort_failure_counts(
    df: pd.DataFrame,
    iou_success_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute mutually exclusive outcome/failure counts for any cohort DataFrame."""
    outcome_counts = {
        "success_iou_ge_threshold": 0,
        "background_merge_oversegmentation": 0,
        "wrong_region_or_fragment": 0,
        "all_candidates_rejected": 0,
        "no_foreground_regions": 0,
    }
    rejection_reasons: Counter[str] = Counter()

    for _, row in df.iterrows():
        has_pred = bool(row["has_prediction"])
        iou = float(row["iou"])
        precision = float(row["precision"])
        recall = float(row["recall"])
        reason = str(row.get("failure_reason", "") or "")

        if has_pred:
            if iou >= iou_success_threshold:
                outcome_counts["success_iou_ge_threshold"] += 1
            elif recall >= 0.50 and precision < 0.50:
                outcome_counts["background_merge_oversegmentation"] += 1
            else:
                outcome_counts["wrong_region_or_fragment"] += 1
        elif reason == "no_foreground_regions":
            outcome_counts["no_foreground_regions"] += 1
        else:
            outcome_counts["all_candidates_rejected"] += 1
            for token in reason.split("(")[-1].rstrip(")").split(","):
                part = token.strip()
                if ":" in part:
                    key, cnt_s = part.split(":", 1)
                    if cnt_s.isdigit():
                        rejection_reasons[key.strip()] += int(cnt_s)

    return {
        "total": int(len(df)),
        "iou_success_threshold": float(iou_success_threshold),
        "outcome_counts": outcome_counts,
        "rejected_candidate_reason_counts": dict(sorted(rejection_reasons.items())),
    }


def _plot_metric_distributions(
    per_image_df: pd.DataFrame,
    out_path: Path,
    iou_threshold: float,
) -> Path:
    """Save distribution histograms and boxplots for Primary vs Optional Full cohorts."""
    primary_df = per_image_df.loc[per_image_df["primary_evaluation_eligible"].astype(bool)]
    full_df = per_image_df.loc[per_image_df["has_valid_mask"].astype(bool)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)

    # Panel 1: IoU histogram
    bins = np.linspace(0.0, 1.0, 11)
    axes[0].hist(
        full_df["iou"].astype(float),
        bins=bins,
        alpha=0.45,
        color="#7b8ab8",
        edgecolor="#2b334d",
        label=f"Full valid (N={len(full_df)}, incl. review_only)",
    )
    axes[0].hist(
        primary_df["iou"].astype(float),
        bins=bins,
        alpha=0.75,
        color="#2a9d8f",
        edgecolor="#144d46",
        label=f"Primary clean (N={len(primary_df)})",
    )
    axes[0].axvline(
        iou_threshold,
        color="#d62828",
        linestyle="--",
        linewidth=1.6,
        label=f"Success thresh ({iou_threshold:.2f})",
    )
    axes[0].set_title("Held-Out Evaluation IoU Distribution")
    axes[0].set_xlabel("IoU")
    axes[0].set_ylabel("Image Count")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(alpha=0.25, linestyle=":")

    # Panel 2: Dice histogram
    axes[1].hist(
        full_df["dice"].astype(float),
        bins=bins,
        alpha=0.45,
        color="#e9c46a",
        edgecolor="#6d5721",
        label=f"Full valid (N={len(full_df)}, incl. review_only)",
    )
    axes[1].hist(
        primary_df["dice"].astype(float),
        bins=bins,
        alpha=0.75,
        color="#e76f51",
        edgecolor="#6e2e1e",
        label=f"Primary clean (N={len(primary_df)})",
    )
    axes[1].set_title("Held-Out Evaluation Dice/F1 Distribution")
    axes[1].set_xlabel("Dice / F1")
    axes[1].set_ylabel("Image Count")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(alpha=0.25, linestyle=":")

    # Panel 3: Boxplot + scatter for Primary metrics
    metric_cols = ["iou", "dice", "precision", "recall"]
    metric_labels = ["IoU", "Dice/F1", "Precision", "Recall"]
    data_prim = [primary_df[c].astype(float).to_numpy() for c in metric_cols]
    bp = axes[2].boxplot(
        data_prim,
        tick_labels=metric_labels,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#1d3557", "markeredgecolor": "white"},
    )
    colors = ["#2a9d8f", "#e76f51", "#457b9d", "#f4a261"]
    for patch, col in zip(bp["boxes"], colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data_prim, start=1):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        axes[2].scatter(np.full_like(vals, idx) + jitter, vals, s=20, color="#222222", alpha=0.65)
    axes[2].set_title(f"Primary Evaluation Metrics (N={len(primary_df)})")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].grid(axis="y", alpha=0.25, linestyle=":")

    fig.suptitle(
        "Phase 4 Evaluation Metric Distributions (SAM Reference Masks, NOT Human Ground Truth)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_per_image_bars(
    per_image_df: pd.DataFrame,
    out_path: Path,
    iou_threshold: float,
) -> Path:
    """Save horizontal bar chart of per-image IoU across all evaluation images."""
    sorted_df = per_image_df.sort_values("iou", ascending=True).reset_index(drop=True)
    labels = [
        f"{r['source_id']} ({'primary' if r['primary_evaluation_eligible'] else 'review_only'})"
        for _, r in sorted_df.iterrows()
    ]
    ious = sorted_df["iou"].astype(float).to_numpy()
    colors = [
        "#2a9d8f" if bool(r["primary_evaluation_eligible"]) else "#9b5de5"
        for _, r in sorted_df.iterrows()
    ]

    fig_h = max(5.5, 0.34 * len(sorted_df) + 1.5)
    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=150)
    bars = ax.barh(range(len(sorted_df)), ious, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.axvline(
        iou_threshold,
        color="#d62828",
        linestyle="--",
        linewidth=1.5,
        label=f"Detection success threshold (IoU >= {iou_threshold:.2f})",
    )
    ax.set_yticks(range(len(sorted_df)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("IoU vs. Pretrained SAM Reference Mask")
    ax.set_title(
        f"Per-Image Evaluation IoU (N={len(sorted_df)}: "
        f"{int(sorted_df['primary_evaluation_eligible'].sum())} primary, "
        f"{int(sorted_df['review_only'].sum())} review_only)"
    )
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.legend(loc="lower right", fontsize=8.5)

    for bar, (_, row) in zip(bars, sorted_df.iterrows(), strict=True):
        val = float(row["iou"])
        tag = "NO_DET" if not bool(row["has_prediction"]) else f"{val:.3f}"
        ax.text(
            min(val + 0.015, 1.02),
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            fontsize=8,
            color="#111111",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _build_best_median_worst_grid(
    per_image_df: pd.DataFrame,
    overlay_paths: dict[str, Path],
    out_path: Path,
    per_group: int = 3,
) -> Path | None:
    """Build a 3-row qualitative grid (BEST / MEDIAN / WORST) on primary evaluation images."""
    primary_df = per_image_df.loc[
        per_image_df["primary_evaluation_eligible"].astype(bool)
    ].copy()
    if primary_df.empty:
        return None

    sorted_df = primary_df.sort_values("iou", ascending=False).reset_index(drop=True)
    n = len(sorted_df)
    k = min(per_group, n)
    best_idx = list(range(k))
    mid_start = max(0, (n // 2) - (k // 2))
    mid_idx = list(range(mid_start, min(n, mid_start + k)))
    worst_idx = list(range(max(0, n - k), n))

    tile_w, tile_h = 380, 380
    rows_spec = [("BEST", best_idx), ("MEDIAN", mid_idx), ("WORST", worst_idx)]
    canvas = np.full((len(rows_spec) * tile_h, k * tile_w, 3), 24, dtype=np.uint8)

    for r_i, (tag, indices) in enumerate(rows_spec):
        for c_i, idx in enumerate(indices):
            row = sorted_df.iloc[idx]
            rel = str(row["relative_path"])
            ov_path = overlay_paths.get(rel)
            if ov_path is None or not ov_path.exists():
                continue
            bgr = cv2.imread(str(ov_path))
            if bgr is None:
                continue
            tile = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            footer = (
                f"{tag} | {row['source_id']} | IoU={float(row['iou']):.3f} "
                f"P={float(row['precision']):.2f} R={float(row['recall']):.2f}"
            )
            cv2.rectangle(tile, (0, tile_h - 26), (tile_w, tile_h), (15, 15, 15), -1)
            cv2.putText(
                tile,
                footer,
                (6, tile_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            canvas[r_i * tile_h : (r_i + 1) * tile_h, c_i * tile_w : (c_i + 1) * tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _build_pair_failure_grid(
    rows_df: pd.DataFrame,
    overlay_paths: dict[str, Path],
    error_map_paths: dict[str, Path],
    out_path: Path,
    banner_label: str,
    empty_message: str,
) -> Path:
    """Build a side-by-side [Overlay | TP/FP/FN Error Map] grid for failure cases."""
    tile_w, tile_h = 340, 340
    pair_w = tile_w * 2 + 6
    header_h = 34

    if rows_df.empty:
        canvas = np.full((180, pair_w, 3), 24, dtype=np.uint8)
        cv2.putText(
            canvas,
            f"{banner_label}: {empty_message}",
            (18, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), canvas)
        return out_path

    n = len(rows_df)
    canvas = np.full((header_h + n * tile_h, pair_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        canvas,
        f"{banner_label} | Left: Pred(Green) & Ref(Blue) | Right: TP(Green) FP(Red) FN(Blue)",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    for i, (_, row) in enumerate(rows_df.iterrows()):
        rel = str(row["relative_path"])
        ov = cv2.imread(str(overlay_paths[rel]))
        err = cv2.imread(str(error_map_paths[rel]))
        if ov is None or err is None:
            continue
        ov_r = cv2.resize(ov, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        err_r = cv2.resize(err, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        tier_tag = "primary" if bool(row["primary_evaluation_eligible"]) else "review_only"
        footer_left = (
            f"{row['source_id']} [{tier_tag}] | IoU={float(row['iou']):.3f} "
            f"Dice={float(row['dice']):.3f}"
        )
        footer_right = (
            f"P={float(row['precision']):.3f} R={float(row['recall']):.3f} | "
            f"FP={int(row['fp_px'])}px FN={int(row['fn_px'])}px"
        )
        for panel, text in [(ov_r, footer_left), (err_r, footer_right)]:
            cv2.rectangle(panel, (0, tile_h - 26), (tile_w, tile_h), (15, 15, 15), -1)
            cv2.putText(
                panel,
                text,
                (6, tile_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        y0 = header_h + i * tile_h
        canvas[y0 : y0 + tile_h, 0:tile_w] = ov_r
        canvas[y0 : y0 + tile_h, tile_w + 6 : tile_w * 2 + 6] = err_r

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _select_failure_case_subsets(
    per_image_df: pd.DataFrame,
    iou_threshold: float = 0.50,
    max_per_grid: int = 4,
) -> dict[str, pd.DataFrame]:
    """Select false-positive, false-negative, and no-detection subsets deterministically."""
    df = per_image_df.copy()
    df["fp_fraction"] = df["fp_px"].astype(float) / df["total_pixels"].astype(float).clip(lower=1.0)
    df["fn_fraction"] = df["fn_px"].astype(float) / df["total_pixels"].astype(float).clip(lower=1.0)

    # No-detection cases: empty predicted mask
    no_det_df = df.loc[~df["has_prediction"].astype(bool)].sort_values(
        ["primary_evaluation_eligible", "ref_area_px"], ascending=[False, False]
    )

    # False-positive cases: non-empty predictions containing substantial background FP pixels
    detected_df = df.loc[df["has_prediction"].astype(bool)].copy()
    fp_candidates = detected_df.loc[
        (detected_df["iou"].astype(float) < iou_threshold)
        | (detected_df["precision"].astype(float) < 0.85)
    ].sort_values(
        ["precision", "fp_fraction"], ascending=[True, False]
    )
    if fp_candidates.empty and not detected_df.empty:
        fp_candidates = detected_df.loc[detected_df["fp_px"].astype(int) > 0].sort_values(
            ["fp_fraction", "precision"], ascending=[False, True]
        )

    # False-negative cases: detected images with missed reference egg pixels (low recall / high FN)
    fn_candidates = detected_df.loc[
        (detected_df["iou"].astype(float) < iou_threshold)
        | (detected_df["recall"].astype(float) < 0.85)
    ].sort_values(
        ["recall", "fn_fraction"], ascending=[True, False]
    )
    if fn_candidates.empty:
        fn_candidates = df.loc[df["fn_px"].astype(int) > 0].sort_values(
            ["fn_fraction", "recall"], ascending=[False, True]
        )

    return {
        "false_positive": fp_candidates.head(max_per_grid).reset_index(drop=True),
        "false_negative": fn_candidates.head(max_per_grid).reset_index(drop=True),
        "no_detection": no_det_df.head(max_per_grid).reset_index(drop=True),
    }


def _load_development_reference_metadata(
    exp_summary_path: Path | None,
    exp_log_md_path: Path | None,
) -> dict[str, Any]:
    """Load source experiment metrics and locked selection rule from Phase 3 artifacts."""
    selection_rule = list(DEFAULT_SELECTION_RULE)
    if exp_log_md_path is not None and exp_log_md_path.exists():
        lines = exp_log_md_path.read_text(encoding="utf-8").splitlines()
        extracted = [
            ln.strip()
            for ln in lines
            if ln.strip().startswith(("1.", "2.", "3.", "4.", "5."))
        ]
        if len(extracted) >= 5:
            selection_rule = extracted[:5]

    dev_metrics: dict[str, Any] = {}
    if exp_summary_path is not None and exp_summary_path.exists():
        payload = json.loads(exp_summary_path.read_text(encoding="utf-8"))
        dev_metrics = {
            "source_experiment_id": payload.get("experiment_id"),
            "generated_at": payload.get("generated_at"),
            "split": payload.get("split"),
            "primary": payload.get("tiered_metrics", {}).get("primary", {}).get("metrics", {}),
            "comparison_vs_exp01_baseline": payload.get("comparison_vs_exp01_baseline"),
        }

    return {
        "selection_rule": selection_rule,
        "development_metrics": dev_metrics,
    }


def render_phase4_report_markdown(
    metadata: dict[str, Any],
    summary_payload: dict[str, Any],
    per_image_df: pd.DataFrame,
    failure_subsets: dict[str, pd.DataFrame],
) -> str:
    """Render concise Phase 4 evaluation Markdown report from computed results only."""
    tiered = summary_payload["tiered_metrics"]
    prim = tiered["primary"]["metrics"]
    sec = tiered["secondary"]["metrics"]
    full = tiered["optional_full"]["metrics"]
    dev_prim = metadata.get("development_metrics", {}).get("primary", {})

    def _row(label: str, m: dict[str, Any]) -> str:
        if not m or m.get("count", 0) == 0:
            return f"| {label} | 0 | - | - | - | - | - | - | - | - |"
        return (
            f"| {label} | {m['count']} | {m['detected_count']}/{m['count']} "
            f"({m['detection_rate']:.4f}) | {m['iou']['mean']:.4f} | "
            f"{m['iou']['median']:.4f} | {m['iou']['std']:.4f} | "
            f"{m['dice']['mean']:.4f} | {m['precision']['mean']:.4f} | "
            f"{m['recall']['mean']:.4f} | {m['detection_success_count']}/{m['count']} "
            f"({m['detection_success_rate']:.4f}) |"
        )

    lines: list[str] = [
        "# Phase 4 Held-Out Evaluation Report (`evaluation` Split)",
        "",
        "> **Reference-Mask Disclaimer:** Pretrained SAM masks are *model-generated reference "
        "masks*, **not human pixel-level ground truth**. All Phase 4 evaluation metrics compare "
        "the locked classical OpenCV pipeline (`exp04_revised_candidate_filtering`) against "
        "existing Phase 2 SAM reference masks without using any SAM masks during inference.",
        "",
        "## 1. Locked Configuration & Final-Run Metadata",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Locked Config Path | `{metadata['config_path']}` |",
        f"| Locked Config SHA-256 | `{metadata['config_sha256']}` |",
        f"| Source Experiment ID | `{metadata['source_experiment_id']}` |",
        f"| Config Created / Locked At | `{metadata['config_created_at']}` |",
        f"| Evaluation Executed At | `{metadata['evaluation_executed_at']}` |",
        f"| Held-Out Split | `{metadata['split']}` (`{summary_payload['total_images']}` images: "
        f"`{prim['count']}` primary, `{summary_payload['review_only_count']}` review_only, "
        f"`{summary_payload['excluded_count']}` excluded) |",
        f"| Inference Isolation | {metadata['inference_isolation']} |",
        f"| Reproducible Command | `{metadata['reproducible_command']}` |",
        "",
        "**Locked Model-Selection Rule (Phase 3):**",
        "",
    ]
    for rule_line in metadata.get("selection_rule", []):
        lines.append(f"- {rule_line}")
    lines.append("")

    if dev_prim:
        lines.extend(
            [
                "**Source Development Metrics (`exp04_revised_candidate_filtering`, Primary Dev N="
                f"{dev_prim.get('count', '-')}`):** Mean IoU `{dev_prim['iou']['mean']:.4f}`, "
                f"Median IoU `{dev_prim['iou']['median']:.4f}`, "
                f"Std IoU `{dev_prim['iou']['std']:.4f}`, "
                f"Mean Dice `{dev_prim['dice']['mean']:.4f}`, "
                f"Det. Success (`IoU >= 0.50`) `{dev_prim['detection_success_rate']:.4f}` "
                f"(`{dev_prim['detection_success_count']}/{dev_prim['count']}`).",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. Held-Out Evaluation Metric Tables",
            "",
            "### 2.1 Primary Evaluation (`primary_evaluation_eligible` — Clean Automatic "
            "References Only)",
            "",
            "| Cohort | N | Detected | Mean IoU | Median IoU | Std IoU | Mean Dice/F1 | "
            "Mean Precision | Mean Recall | Det. Success (IoU >= 0.50) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("Primary (`primary_evaluation_eligible`)", prim),
            "",
            "### 2.2 Secondary Evaluation (`secondary_evaluation_eligible`)",
            "",
            f"> **Explicit Equivalence Note:** {summary_payload['secondary_policy_note']}",
            "",
            "| Cohort | N | Detected | Mean IoU | Median IoU | Std IoU | Mean Dice/F1 | "
            "Mean Precision | Mean Recall | Det. Success (IoU >= 0.50) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("Secondary (`secondary_evaluation_eligible`, identical to Primary)", sec),
            "",
            "### 2.3 Optional Supplementary Full-Cohort Evaluation (All Valid References, "
            "Less Reliable)",
            "",
            "> **Reliability Warning:** Includes `5` `review_only` ambiguous automatic SAM masks. "
            "These ambiguous masks are less reliable than clean `primary_evaluation_eligible` "
            "references; report this tier strictly as supplementary context.",
            "",
            "| Cohort | N | Detected | Mean IoU | Median IoU | Std IoU | Mean Dice/F1 | "
            "Mean Precision | Mean Recall | Det. Success (IoU >= 0.50) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row("Optional Full (`has_valid_mask`, includes `review_only`)", full),
            "",
        ]
    )

    # Distribution table
    lines.extend(
        [
            "## 3. Metric Distributions & Primary Failure Breakdown",
            "",
            "| Cohort | Metric | Mean | Median | Std | P25 | P75 | P90 | Min | Max |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cohort_label, m in [
        (f"Primary (N={prim['count']})", prim),
        (f"Optional Full (N={full['count']})", full),
    ]:
        if m.get("count", 0) == 0:
            continue
        for metric_name, label in [
            ("iou", "IoU"),
            ("dice", "Dice/F1"),
            ("precision", "Precision"),
            ("recall", "Recall"),
        ]:
            d = m[metric_name]
            lines.append(
                f"| {cohort_label} | {label} | {d['mean']:.4f} | {d['median']:.4f} | "
                f"{d['std']:.4f} | {d['p25']:.4f} | {d['p75']:.4f} | {d['p90']:.4f} | "
                f"{d['min']:.4f} | {d['max']:.4f} |"
            )
    lines.append("")

    prim_bins = summary_payload["distributions"]["primary_iou_bins"]
    full_bins = summary_payload["distributions"]["optional_full_iou_bins"]
    lines.extend(
        [
            "**IoU Histogram Bins:**",
            "",
            f"| IoU Bin | Primary (N={prim['count']}) | Optional Full (N={full['count']}) |",
            "| :--- | ---: | ---: |",
        ]
    )
    for bin_name in prim_bins:
        lines.append(f"| `{bin_name}` | {prim_bins[bin_name]} | {full_bins[bin_name]} |")
    lines.append("")

    # Failure category table
    pf = summary_payload["failure_categories"]["primary"]["outcome_counts"]
    ff = summary_payload["failure_categories"]["optional_full"]["outcome_counts"]
    lines.extend(
        [
            "**Outcome / Failure Category Counts:**",
            "",
            "| Outcome Category | Primary Count | Full-Cohort Count | Definition |",
            "| :--- | ---: | ---: | :--- |",
            f"| Success | {pf['success_iou_ge_threshold']} | {ff['success_iou_ge_threshold']} | "
            "`IoU >= 0.50` |",
            f"| Background-merge over-segmentation | {pf['background_merge_oversegmentation']} | "
            f"{ff['background_merge_oversegmentation']} | "
            "`IoU < 0.50`, `recall >= 0.50`, `precision < 0.50` |",
            f"| Wrong region or fragment | {pf['wrong_region_or_fragment']} | "
            f"{ff['wrong_region_or_fragment']} | "
            "`IoU < 0.50`, `recall < 0.50`, `has_prediction = True` |",
            f"| All candidates rejected (no detection) | {pf['all_candidates_rejected']} | "
            f"{ff['all_candidates_rejected']} | `has_prediction = False`, regions rejected |",
            f"| No foreground regions (no detection) | {pf['no_foreground_regions']} | "
            f"{ff['no_foreground_regions']} | `has_prediction = False`, empty foreground |",
            "",
        ]
    )

    # Per-image table
    lines.extend(
        [
            "## 4. Per-Image Evaluation Results (`N = " + str(len(per_image_df)) + "`)",
            "",
            "| Source ID | Eligibility | Detected | IoU | Dice/F1 | Precision | Recall | "
            "Det. Success | Polarity / Failure Reason |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |",
        ]
    )
    for _, r in per_image_df.sort_values("iou", ascending=False).iterrows():
        det_str = "Yes" if bool(r["has_prediction"]) else "No"
        succ_str = "Yes" if bool(r["detection_success"]) else "No"
        note = str(r["failure_reason"] or r["chosen_polarity"])
        lines.append(
            f"| `{r['source_id']}` | `{r['eligibility_category']}` | {det_str} | "
            f"{float(r['iou']):.4f} | {float(r['dice']):.4f} | "
            f"{float(r['precision']):.4f} | {float(r['recall']):.4f} | {succ_str} | `{note}` |"
        )
    lines.append("")

    # Failure grid index
    lines.extend(
        [
            "## 5. Failure Case Index (For Visual Inspection)",
            "",
        ]
    )
    for key, label in [
        ("false_positive", "False-Positive / Background-Merge Cases"),
        ("false_negative", "False-Negative / Partial-Mask Cases"),
        ("no_detection", "No-Detection Cases"),
    ]:
        sub = failure_subsets[key]
        if sub.empty:
            lines.append(f"- **{label}:** None (`0` cases).")
        else:
            items = ", ".join(
                f"`{r['source_id']}` (`{r['eligibility_category']}`, IoU={float(r['iou']):.3f}, "
                f"P={float(r['precision']):.3f}, R={float(r['recall']):.3f})"
                for _, r in sub.iterrows()
            )
            lines.append(f"- **{label}:** {items}.")
    lines.append("")

    # Dependency versions & outputs
    lines.extend(
        [
            "## 6. Dependency Versions & Output Artifacts",
            "",
            "- **Dependencies:** "
            + ", ".join(f"`{k}=={v}`" for k, v in metadata["dependency_versions"].items()),
            "- **Artifacts:**",
        ]
    )
    for k, v in summary_payload["outputs"].items():
        if v:
            lines.append(f"  - `{k}`: `{v}`")
    lines.append("")
    return "\n".join(lines)


def run_held_out_evaluation(
    config_path: Path,
    split_name: str = EVALUATION_SPLIT,
    eligibility_manifest_path: Path = Path("results/manifests/benchmark_eligibility.csv"),
    split_manifest_path: Path | None = Path("results/manifests/split.csv"),
    data_root: Path = Path("."),
    output_dir: Path = Path("results/evaluation"),
    exp_summary_path: Path | None = Path(
        "results/experiments/exp04_revised_candidate_filtering/summary.json"
    ),
    exp_log_md_path: Path | None = Path("results/experiments/experiment_log.md"),
    report_out_path: Path | None = None,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Execute locked Phase 4 held-out evaluation once on `evaluation` split."""
    if split_name != EVALUATION_SPLIT:
        raise EvaluationSplitError(
            f"Phase 4 evaluation must run strictly on '{EVALUATION_SPLIT}'; got {split_name!r}."
        )
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1]; got {iou_threshold}.")

    config = load_classical_config(config_path)
    config_sha256 = compute_file_sha256(config_path)
    stat = config_path.stat()
    config_created_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    executed_at = datetime.now(timezone.utc).isoformat()

    eval_df = load_evaluation_cohort(
        eligibility_manifest_path=eligibility_manifest_path,
        split_manifest_path=split_manifest_path,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    config_copy_path = output_dir / "config_used.yaml"
    config_copy_path.write_text(
        yaml.safe_dump(classical_config_to_dict(config), sort_keys=False),
        encoding="utf-8",
    )

    # Stage 1: Classical inference ONLY — pass only image paths, never SAM mask paths.
    inference_inputs = [
        {"relative_path": str(row["relative_path"]), "source_id": str(row["source_id"])}
        for _, row in eval_df.iterrows()
    ]
    t_start = time.perf_counter()
    predictions = run_classical_inference_only(
        inference_rows=inference_inputs,
        config=config,
        data_root=data_root,
        masks_dir=output_dir / "masks",
    )
    inference_runtime_sec = round(time.perf_counter() - t_start, 3)

    # Stage 2: Load SAM reference masks and compute metrics, overlays, error maps, plots, grids.
    overlays_dir = output_dir / "overlays"
    error_maps_dir = output_dir / "error_maps"
    plots_dir = output_dir / "plots"
    grids_dir = output_dir / "grids"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    error_maps_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    overlay_paths: dict[str, Path] = {}
    error_map_paths: dict[str, Path] = {}

    for (_, row), pred in zip(eval_df.iterrows(), predictions, strict=True):
        rel_path = str(row["relative_path"])
        if rel_path != pred["relative_path"]:
            raise RuntimeError(f"Row alignment mismatch: {rel_path} vs {pred['relative_path']}")

        ref_mask_rel = str(row["mask_path"])
        ref_mask = _load_binary_mask_png(data_root / ref_mask_rel)
        pred_mask = pred["pred_mask"]

        m = compute_mask_metrics(
            pred_mask=pred_mask,
            ref_mask=ref_mask,
            iou_success_threshold=iou_threshold,
        )

        bgr = load_image_bgr(data_root / rel_path)
        safe_stem = str(pred["safe_stem"])
        ov_out = overlays_dir / f"{safe_stem}_overlay.png"
        ov_img = render_classical_overlay(
            bgr,
            pred_mask,
            ref_mask=ref_mask,
            title=f"{row['source_id']} | IoU={m.iou:.3f} | {row['eligibility_category']}",
        )
        cv2.imwrite(str(ov_out), ov_img)
        overlay_paths[rel_path] = ov_out

        err_out = error_maps_dir / f"{safe_stem}_error.png"
        err_img = render_tp_fp_fn_error_map(
            bgr,
            pred_mask,
            ref_mask,
            title=f"{row['source_id']} | TP=Green FP=Red FN=Blue",
        )
        cv2.imwrite(str(err_out), err_img)
        error_map_paths[rel_path] = err_out

        rows.append(
            {
                "relative_path": rel_path,
                "split": str(row["split"]),
                "source_id": str(row["source_id"]),
                "eligibility_category": str(row["eligibility_category"]),
                "primary_evaluation_eligible": bool(row["primary_evaluation_eligible"]),
                "secondary_evaluation_eligible": bool(row["secondary_evaluation_eligible"]),
                "review_only": bool(row["review_only"]),
                "excluded": bool(row["excluded"]),
                "has_valid_mask": bool(row["has_valid_mask"]),
                "chosen_polarity": pred["chosen_polarity"],
                "num_total_candidates": pred["num_total_candidates"],
                "num_admissible_candidates": pred["num_admissible_candidates"],
                "selected_score": pred["selected_score"],
                "selected_solidity": pred["selected_solidity"],
                "selected_ellipse_iou": pred["selected_ellipse_iou"],
                "selected_aspect_ratio": pred["selected_aspect_ratio"],
                "selected_border_touch": pred["selected_border_touch"],
                "failure_reason": pred["failure_reason"],
                "has_prediction": m.has_prediction,
                "has_reference": m.has_reference,
                "detection_success": m.detection_success,
                "iou": round(m.iou, 6),
                "dice": round(m.dice, 6),
                "precision": round(m.precision, 6),
                "recall": round(m.recall, 6),
                "tp_px": m.tp,
                "fp_px": m.fp,
                "fn_px": m.fn,
                "tn_px": m.tn,
                "pred_area_px": m.pred_area_px,
                "ref_area_px": m.ref_area_px,
                "total_pixels": m.total_pixels,
                "pred_area_fraction": round(m.pred_area_fraction, 6),
                "ref_area_fraction": round(m.ref_area_fraction, 6),
                "runtime_ms": pred["runtime_ms"],
                "pred_mask_path": pred["pred_mask_path"],
                "ref_mask_path": ref_mask_rel,
                "overlay_path": ov_out.as_posix(),
                "error_map_path": err_out.as_posix(),
            }
        )

    per_image_df = pd.DataFrame.from_records(rows)
    per_image_csv = output_dir / "per_image_metrics.csv"
    per_image_df.to_csv(per_image_csv, index=False)

    tiered = build_tiered_metric_reports(per_image_df, iou_success_threshold=iou_threshold)
    primary_df = per_image_df.loc[per_image_df["primary_evaluation_eligible"].astype(bool)]
    secondary_df = per_image_df.loc[per_image_df["secondary_evaluation_eligible"].astype(bool)]
    full_df = per_image_df.loc[per_image_df["has_valid_mask"].astype(bool)]

    secondary_identical = (
        len(primary_df) == len(secondary_df)
        and set(primary_df["relative_path"]) == set(secondary_df["relative_path"])
    )
    secondary_policy_note = (
        "Secondary evaluation is identical to primary evaluation on the held-out evaluation "
        "split because there are 0 prompt-guided evaluation masks (the single documented "
        "prompt-guided override `not_damaged_117` belongs to `development`)."
        if secondary_identical
        else "Secondary evaluation includes prompt-guided reference masks."
    )

    dist_plot = _plot_metric_distributions(
        per_image_df, plots_dir / "metric_distributions.png", iou_threshold=iou_threshold
    )
    bar_plot = _plot_per_image_bars(
        per_image_df, plots_dir / "per_image_metrics_bar.png", iou_threshold=iou_threshold
    )

    bmw_grid = _build_best_median_worst_grid(
        per_image_df, overlay_paths, grids_dir / "best_median_worst_grid.png"
    )
    failure_subsets = _select_failure_case_subsets(per_image_df, iou_threshold=iou_threshold)
    fp_grid = _build_pair_failure_grid(
        failure_subsets["false_positive"],
        overlay_paths,
        error_map_paths,
        grids_dir / "false_positive_grid.png",
        banner_label="False-Positive / Background-Merge Cases",
        empty_message="0 false-positive cases.",
    )
    fn_grid = _build_pair_failure_grid(
        failure_subsets["false_negative"],
        overlay_paths,
        error_map_paths,
        grids_dir / "false_negative_grid.png",
        banner_label="False-Negative / Partial-Mask Cases",
        empty_message="0 false-negative cases.",
    )
    nodet_grid = _build_pair_failure_grid(
        failure_subsets["no_detection"],
        overlay_paths,
        error_map_paths,
        grids_dir / "no_detection_grid.png",
        banner_label="No-Detection Cases (Empty Classical Prediction)",
        empty_message="0 no-detection cases.",
    )

    dev_ref = _load_development_reference_metadata(exp_summary_path, exp_log_md_path)
    dep_versions = collect_dependency_versions()
    repro_cmd = (
        f"python -m egg_tracker.evaluate --config {config_path.as_posix()} "
        f"--split {split_name}"
    )

    metadata_payload: dict[str, Any] = {
        "config_path": config_path.as_posix(),
        "config_sha256": config_sha256,
        "config_created_at": config_created_at,
        "evaluation_executed_at": executed_at,
        "source_experiment_id": config.name,
        "selection_rule": dev_ref["selection_rule"],
        "development_metrics": dev_ref["development_metrics"],
        "dependency_versions": dep_versions,
        "split": split_name,
        "inference_isolation": (
            "SAM reference masks were NOT loaded or accessed during Stage 1 classical "
            "inference; metrics were computed only in Stage 2 after all prediction PNGs "
            "were saved."
        ),
        "reproducible_command": repro_cmd,
        "locked_config": classical_config_to_dict(config),
    }
    metadata_json_path = output_dir / "final_run_metadata.json"
    metadata_json_path.write_text(
        json.dumps(metadata_payload, indent=2) + "\n", encoding="utf-8"
    )

    primary_failures = _compute_cohort_failure_counts(
        primary_df, iou_success_threshold=iou_threshold
    )
    full_failures = _compute_cohort_failure_counts(
        full_df, iou_success_threshold=iou_threshold
    )

    report_md_path = output_dir / "phase4_evaluation_report.md"
    summary_payload: dict[str, Any] = {
        "generated_at": executed_at,
        "split": split_name,
        "reference_disclaimer": (
            "Metrics compare locked classical predictions against existing Phase 2 SAM "
            "pretrained-model reference masks (NOT human ground truth). SAM masks were not "
            "used during inference."
        ),
        "total_images": int(len(per_image_df)),
        "primary_count": int(len(primary_df)),
        "secondary_count": int(len(secondary_df)),
        "review_only_count": int(per_image_df["review_only"].astype(bool).sum()),
        "excluded_count": int(per_image_df["excluded"].astype(bool).sum()),
        "secondary_identical_to_primary": secondary_identical,
        "secondary_policy_note": secondary_policy_note,
        "inference_runtime_sec": inference_runtime_sec,
        "metadata": metadata_payload,
        "tiered_metrics": tiered,
        "distributions": {
            "primary_iou_bins": _compute_iou_histogram_bins(primary_df["iou"]),
            "optional_full_iou_bins": _compute_iou_histogram_bins(full_df["iou"]),
        },
        "failure_categories": {
            "primary": primary_failures,
            "optional_full": full_failures,
        },
        "outputs": {
            "final_run_metadata_json": metadata_json_path.as_posix(),
            "config_used_yaml": config_copy_path.as_posix(),
            "per_image_metrics_csv": per_image_csv.as_posix(),
            "evaluation_summary_json": (output_dir / "evaluation_summary.json").as_posix(),
            "phase4_report_md": report_md_path.as_posix(),
            "metric_distributions_plot": dist_plot.as_posix(),
            "per_image_metrics_bar_plot": bar_plot.as_posix(),
            "best_median_worst_grid": bmw_grid.as_posix() if bmw_grid else None,
            "false_positive_grid": fp_grid.as_posix(),
            "false_negative_grid": fn_grid.as_posix(),
            "no_detection_grid": nodet_grid.as_posix(),
        },
    }

    summary_json_path = output_dir / "evaluation_summary.json"
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    report_md = render_phase4_report_markdown(
        metadata=metadata_payload,
        summary_payload=summary_payload,
        per_image_df=per_image_df,
        failure_subsets=failure_subsets,
    )
    report_md_path.write_text(report_md, encoding="utf-8")
    if report_out_path is not None:
        report_out_path.parent.mkdir(parents=True, exist_ok=True)
        report_out_path.write_text(report_md, encoding="utf-8")

    prim_m = tiered["primary"]["metrics"]
    full_m = tiered["optional_full"]["metrics"]
    logger.info(
        "Completed Phase 4 evaluation (%s): N=%d | Primary(N=%d) mean_iou=%.4f "
        "det_success=%.4f | Full(N=%d) mean_iou=%.4f det_success=%.4f",
        config.name,
        len(per_image_df),
        prim_m["count"],
        prim_m["iou"]["mean"] or 0.0,
        prim_m["detection_success_rate"] or 0.0,
        full_m["count"],
        full_m["iou"]["mean"] or 0.0,
        full_m["detection_success_rate"] or 0.0,
    )
    return summary_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Phase 4 held-out evaluation."""
    parser = argparse.ArgumentParser(
        description="Run locked Phase 4 classical evaluation on the held-out evaluation split."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/final_classical.yaml"),
        help="Path to locked classical pipeline YAML (default: configs/final_classical.yaml).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=EVALUATION_SPLIT,
        help="Target split (must be 'evaluation').",
    )
    parser.add_argument(
        "--eligibility-manifest",
        type=Path,
        default=Path("results/manifests/benchmark_eligibility.csv"),
        help="Path to Phase 2 benchmark-eligibility CSV.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("results/manifests/split.csv"),
        help="Path to Phase 1 split manifest CSV for leakage cross-check.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Repository root resolving relative image and reference-mask paths.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/evaluation"),
        help="Directory for Phase 4 evaluation artifacts.",
    )
    parser.add_argument(
        "--exp-summary",
        type=Path,
        default=Path("results/experiments/exp04_revised_candidate_filtering/summary.json"),
        help="Source Phase 3 experiment summary JSON for metadata provenance.",
    )
    parser.add_argument(
        "--exp-log-md",
        type=Path,
        default=Path("results/experiments/experiment_log.md"),
        help="Phase 3 experiment log Markdown for selection-rule provenance.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional additional path to write the Phase 4 Markdown report (e.g. reports/...).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.50,
        help="IoU detection-success threshold (default: 0.50).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m egg_tracker.evaluate`."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    run_held_out_evaluation(
        config_path=args.config,
        split_name=args.split,
        eligibility_manifest_path=args.eligibility_manifest,
        split_manifest_path=args.split_manifest,
        data_root=args.data_root,
        output_dir=args.output_dir,
        exp_summary_path=args.exp_summary,
        exp_log_md_path=args.exp_log_md,
        report_out_path=args.report_out,
        iou_threshold=args.iou_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
