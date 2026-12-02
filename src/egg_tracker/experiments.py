"""Phase 3 development-only classical segmentation experiment framework.

Strictly enforces tuning only on the `development` split using the Phase 2
benchmark-eligibility manifest (`results/manifests/benchmark_eligibility.csv`).
Never evaluates on `evaluation` images; never fabricates scores.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from egg_tracker.classical import (
    ClassicalConfigError,
    ClassicalPipelineConfig,
    classical_config_from_dict,
    classical_config_to_dict,
    load_image_bgr,
    render_classical_overlay,
    segment_image,
)
from egg_tracker.metrics import (
    build_tiered_metric_reports,
    compute_mask_metrics,
    render_tiered_metrics_markdown,
)
from egg_tracker.split import DEVELOPMENT_SPLIT

logger = logging.getLogger(__name__)


class ExperimentLeakageError(ValueError):
    """Raised if an experiment attempts to access non-development splits."""


@dataclass(frozen=True)
class ExperimentTrialSpec:
    """Configuration for one classical segmentation experiment trial."""

    experiment_id: str
    hypothesis: str
    pipeline: ClassicalPipelineConfig
    exact_change: str = ""
    qualitative_result: str = "Pending qualitative overlay inspection."
    decision: str = "baseline"
    reason: str = "Initial baseline reference run on primary-eligible development images."
    enabled: bool = True
    deliberately_not_run: bool = False


@dataclass(frozen=True)
class ExperimentsSuiteConfig:
    """Top-level Phase 3 experiment suite configuration."""

    eligibility_manifest_path: Path = Path("results/manifests/benchmark_eligibility.csv")
    data_root: Path = Path(".")
    output_dir: Path = Path("results/experiments")
    split: str = DEVELOPMENT_SPLIT
    include_secondary: bool = True
    include_optional_full: bool = True
    iou_success_threshold: float = 0.50
    save_overlays: bool = True
    qualitative_grid_count: int = 9
    experiments: tuple[ExperimentTrialSpec, ...] = field(default_factory=tuple)


def load_experiments_config(config_path: Path) -> ExperimentsSuiteConfig:
    """Load and validate a Phase 3 experiments suite YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Experiments config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ClassicalConfigError("Experiments config must be a YAML mapping.")

    scope = raw.get("scope", {}) or {}
    split_name = str(scope.get("split", DEVELOPMENT_SPLIT))
    if split_name != DEVELOPMENT_SPLIT:
        raise ExperimentLeakageError(
            f"Phase 3 experiments are restricted strictly to '{DEVELOPMENT_SPLIT}'; "
            f"got split={split_name!r}. Use Phase 4 `evaluate` for held-out evaluation."
        )

    iou_thresh = float(scope.get("iou_success_threshold", 0.50))
    if not 0.0 < iou_thresh <= 1.0:
        raise ClassicalConfigError(f"iou_success_threshold must be in (0, 1]; got {iou_thresh}.")

    raw_trials = raw.get("experiments", [])
    if not isinstance(raw_trials, list) or not raw_trials:
        raise ClassicalConfigError("Experiments config must define a non-empty 'experiments' list.")

    seen_ids: set[str] = set()
    trials: list[ExperimentTrialSpec] = []
    for idx, entry in enumerate(raw_trials):
        if not isinstance(entry, dict):
            raise ClassicalConfigError(f"Experiment entry #{idx} must be a mapping.")
        exp_id = str(entry.get("id", "")).strip()
        if not exp_id:
            raise ClassicalConfigError(f"Experiment entry #{idx} is missing a non-empty 'id'.")
        if exp_id in seen_ids:
            raise ClassicalConfigError(f"Duplicate experiment id detected: {exp_id!r}.")
        seen_ids.add(exp_id)

        hypothesis = str(entry.get("hypothesis", "")).strip()
        if not hypothesis:
            raise ClassicalConfigError(f"Experiment {exp_id!r} must include a 'hypothesis'.")

        pipe_raw = dict(entry.get("pipeline", {}) or {})
        pipe_raw.setdefault("name", exp_id)
        pipeline_cfg = classical_config_from_dict(pipe_raw)

        trials.append(
            ExperimentTrialSpec(
                experiment_id=exp_id,
                hypothesis=hypothesis,
                pipeline=pipeline_cfg,
                exact_change=str(entry.get("exact_change", "")).strip(),
                qualitative_result=str(
                    entry.get("qualitative_result", "Pending qualitative overlay inspection.")
                ).strip(),
                decision=str(entry.get("decision", "pending")).strip(),
                reason=str(entry.get("reason", "Derived from development metrics.")).strip(),
                enabled=bool(entry.get("enabled", True)),
                deliberately_not_run=bool(entry.get("deliberately_not_run", False)),
            )
        )

    return ExperimentsSuiteConfig(
        eligibility_manifest_path=Path(
            raw.get("eligibility_manifest_path", "results/manifests/benchmark_eligibility.csv")
        ),
        data_root=Path(raw.get("data_root", ".")),
        output_dir=Path(raw.get("output_dir", "results/experiments")),
        split=split_name,
        include_secondary=bool(scope.get("include_secondary", True)),
        include_optional_full=bool(scope.get("include_optional_full", True)),
        iou_success_threshold=iou_thresh,
        save_overlays=bool(raw.get("save_overlays", True)),
        qualitative_grid_count=int(raw.get("qualitative_grid_count", 9)),
        experiments=tuple(trials),
    )


def load_development_cohort(
    manifest_path: Path,
    include_secondary: bool = True,
    include_optional_full: bool = True,
) -> pd.DataFrame:
    """Load eligible development-only rows from the benchmark-eligibility manifest.

    Rows with `split != "development"` or `has_valid_mask == False` are never
    included in pixel-level metric computation.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Benchmark-eligibility manifest not found: {manifest_path}. "
            "Run `python -m egg_tracker.benchmark_eligibility` first."
        )

    df = pd.read_csv(manifest_path)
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
        raise ValueError(f"Eligibility manifest missing required columns: {sorted(missing)}")

    dev_df = df.loc[df["split"] == DEVELOPMENT_SPLIT].copy()
    if dev_df.empty:
        raise ValueError(f"No '{DEVELOPMENT_SPLIT}' rows found in {manifest_path}.")

    if (dev_df["split"] != DEVELOPMENT_SPLIT).any():
        raise ExperimentLeakageError("Non-development row leaked into Phase 3 cohort.")

    # Keep only rows with valid reference masks; optionally restrict to primary or secondary.
    masked_df = dev_df.loc[dev_df["has_valid_mask"].astype(bool)].copy()
    if not include_optional_full:
        if include_secondary:
            masked_df = masked_df.loc[
                masked_df["secondary_evaluation_eligible"].astype(bool)
            ].copy()
        else:
            masked_df = masked_df.loc[
                masked_df["primary_evaluation_eligible"].astype(bool)
            ].copy()

    return masked_df.sort_values("relative_path").reset_index(drop=True)


def _load_binary_mask_png(mask_path: Path) -> np.ndarray:
    """Load a binary mask PNG as a 2D boolean numpy array."""
    if not mask_path.exists():
        raise FileNotFoundError(f"Reference mask PNG not found: {mask_path}")
    with Image.open(mask_path) as img:
        arr = np.asarray(img.convert("L"))
    return arr > 0


def _build_qualitative_grid(
    per_image_df: pd.DataFrame,
    overlay_paths: dict[str, Path],
    out_path: Path,
    max_items: int = 9,
) -> Path | None:
    """Create a best/median/worst visual grid from primary-eligible dev overlays."""
    primary_df = per_image_df.loc[per_image_df["primary_evaluation_eligible"].astype(bool)].copy()
    if primary_df.empty:
        return None

    sorted_df = primary_df.sort_values("iou", ascending=False).reset_index(drop=True)
    n = len(sorted_df)
    per_group = max(1, max_items // 3)

    best_idx = list(range(min(per_group, n)))
    mid_start = max(0, (n // 2) - (per_group // 2))
    mid_idx = list(range(mid_start, min(n, mid_start + per_group)))
    worst_idx = list(range(max(0, n - per_group), n))

    chosen_indices: list[tuple[str, int]] = []
    seen: set[int] = set()
    for tag, group in [("BEST", best_idx), ("MEDIAN", mid_idx), ("WORST", worst_idx)]:
        for idx in group:
            if idx not in seen:
                chosen_indices.append((tag, idx))
                seen.add(idx)

    tiles: list[np.ndarray] = []
    tile_w, tile_h = 360, 360
    for tag, idx in chosen_indices[:max_items]:
        row = sorted_df.iloc[idx]
        rel = str(row["relative_path"])
        ov_path = overlay_paths.get(rel)
        if ov_path is None or not ov_path.exists():
            continue
        bgr = cv2.imread(str(ov_path))
        if bgr is None:
            continue
        resized = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        label = f"{tag} | IoU={float(row['iou']):.3f}"
        cv2.rectangle(resized, (0, tile_h - 24), (tile_w, tile_h), (15, 15, 15), -1)
        cv2.putText(
            resized,
            label,
            (8, tile_h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(resized)

    if not tiles:
        return None

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _compact_param_summary(cfg: ClassicalPipelineConfig) -> str:
    """Format key classical parameters into a concise single-line string for logs."""
    clahe_str = (
        f"True(clip={cfg.preprocess.clahe_clip_limit},grid={cfg.preprocess.clahe_grid_size})"
        if cfg.preprocess.clahe_enabled
        else "False"
    )
    if cfg.threshold.method in {"adaptive_gaussian", "adaptive_mean"}:
        thr_str = (
            f"{cfg.threshold.method}(blk={cfg.threshold.adaptive_block_size},"
            f"C={cfg.threshold.adaptive_c},pol={cfg.threshold.polarity})"
        )
    else:
        thr_str = f"{cfg.threshold.method}({cfg.threshold.polarity})"
    cand = cfg.candidates
    cand_str = (
        f"sol>={cand.min_solidity},ell>={cand.min_ellipse_iou},"
        f"bdr<={cand.max_border_touch_fraction},area=[{cand.min_area_fraction},{cand.max_area_fraction}],"
        f"scr>={cand.min_total_score}"
    )
    return (
        f"ch={cfg.threshold.channel}, thr={thr_str}, "
        f"blur={cfg.preprocess.blur_method}({cfg.preprocess.blur_ksize}), "
        f"clahe={clahe_str}, "
        f"open={cfg.morphology.open_ksize}x{cfg.morphology.open_iterations}, "
        f"close={cfg.morphology.close_ksize}x{cfg.morphology.close_iterations}, "
        f"ws={cfg.watershed.enabled}, {cand_str}"
    )


def compute_failure_category_counts(
    per_image_df: pd.DataFrame,
    iou_success_threshold: float = 0.50,
) -> dict[str, Any]:
    """Summarize mutually exclusive outcome/failure counts on primary dev rows."""
    primary_df = per_image_df.loc[
        per_image_df["primary_evaluation_eligible"].astype(bool)
    ].copy()
    outcome_counts = {
        "success_iou_ge_threshold": 0,
        "background_merge_oversegmentation": 0,
        "wrong_region_or_fragment": 0,
        "all_candidates_rejected": 0,
        "no_foreground_regions": 0,
    }
    rejection_reasons: Counter[str] = Counter()

    for _, row in primary_df.iterrows():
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
            for match in re.finditer(r"([a-z_]+):(\d+)", reason):
                rejection_reasons[match.group(1)] += int(match.group(2))

    return {
        "primary_total": int(len(primary_df)),
        "iou_success_threshold": float(iou_success_threshold),
        "outcome_counts": outcome_counts,
        "rejected_candidate_reason_counts": dict(sorted(rejection_reasons.items())),
    }


def _load_baseline_primary_metrics(output_dir: Path) -> dict[str, float] | None:
    """Load `exp01_baseline_gray_otsu` primary metrics if available for direct comparison."""
    baseline_summary = output_dir / "exp01_baseline_gray_otsu" / "summary.json"
    if baseline_summary.exists():
        payload = json.loads(baseline_summary.read_text(encoding="utf-8"))
        m = payload.get("tiered_metrics", {}).get("primary", {}).get("metrics", {})
        if m and m.get("count", 0) > 0:
            return {
                "mean_iou": float(m["iou"]["mean"]),
                "median_iou": float(m["iou"]["median"]),
                "detection_success_rate": float(m["detection_success_rate"]),
                "detection_rate": float(m["detection_rate"]),
            }
    csv_path = output_dir / "experiment_log.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        sub = df.loc[df["experiment_id"] == "exp01_baseline_gray_otsu"]
        if not sub.empty:
            r = sub.iloc[0]
            return {
                "mean_iou": float(r["primary_mean_iou"]),
                "median_iou": float(r["primary_median_iou"]),
                "detection_success_rate": float(r["primary_detection_success_rate"]),
                "detection_rate": float(r.get("primary_detection_rate", 0.0)),
            }
    return None


def _render_failure_categories_markdown(failure_cats: dict[str, Any]) -> str:
    """Render primary-cohort failure-category counts as Markdown tables."""
    oc = failure_cats["outcome_counts"]
    lines = [
        f"### Primary Cohort Failure-Category Counts (`N = {failure_cats['primary_total']}`)",
        "",
        "| Outcome / Failure Category | Count | Share | Definition |",
        "| :--- | ---: | ---: | :--- |",
    ]
    total = max(int(failure_cats["primary_total"]), 1)
    defs = {
        "success_iou_ge_threshold": (
            "Success",
            f"Prediction with `IoU >= {failure_cats['iou_success_threshold']:.2f}`",
        ),
        "background_merge_oversegmentation": (
            "Background-merge over-segmentation",
            "`IoU < 0.50`, `recall >= 0.50`, `precision < 0.50`",
        ),
        "wrong_region_or_fragment": (
            "Wrong region or partial fragment",
            "`IoU < 0.50` with `recall < 0.50`",
        ),
        "all_candidates_rejected": (
            "All candidates rejected (no prediction)",
            "Regions found, all failed geometric/border/score filters",
        ),
        "no_foreground_regions": (
            "No foreground regions (no prediction)",
            "Empty mask after thresholding and morphology",
        ),
    }
    for key, (label, desc) in defs.items():
        cnt = int(oc.get(key, 0))
        lines.append(f"| {label} | {cnt} | {cnt / total:.1%} | {desc} |")
    lines.append("")
    rej = failure_cats.get("rejected_candidate_reason_counts", {})
    if rej:
        lines.extend(
            [
                "Rejected-candidate filter hit counts (images with no admissible prediction):",
                "",
                "| Filter Reason | Candidate Hits |",
                "| :--- | ---: |",
            ]
        )
        for reason_key, cnt in rej.items():
            lines.append(f"| `{reason_key}` | {cnt} |")
        lines.append("")
    return "\n".join(lines)


def _format_opt_float(val: Any, fmt: str = ".4f", signed: bool = False) -> str:
    """Format a numeric log field cleanly, returning `-` for NaN/None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    num = float(val)
    return f"{num:+{fmt}}" if signed else f"{num:{fmt}}"


def _update_experiment_logs(output_dir: Path, log_entry: dict[str, Any]) -> tuple[Path, Path]:
    """Idempotently upsert `log_entry` into `experiment_log.csv` and `experiment_log.md`."""
    csv_path = output_dir / "experiment_log.csv"
    md_path = output_dir / "experiment_log.md"

    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        existing_rows = [
            row
            for row in existing_df.to_dict(orient="records")
            if str(row.get("experiment_id")) != log_entry["experiment_id"]
        ]
    else:
        existing_rows = []

    existing_rows.append(log_entry)
    log_df = pd.DataFrame.from_records(existing_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(csv_path, index=False)

    md_lines = [
        "# Phase 3 Classical Segmentation Experiment Log (`development` Split Only)",
        "",
        "> **Strict Split Policy:** All experiments in this log are evaluated exclusively on the "
        "`development` split against eligible Phase 2 SAM reference masks (`not human ground "
        "truth`). Tuning and reporting use `primary_evaluation_eligible` (63 clean automatic "
        "masks only).",
        "",
        "## Locked Model-Selection Rule (Recorded Before Running Experiments 2–5)",
        "",
        "1. Maximize mean IoU on the primary development cohort "
        "(63 clean automatic reference masks).",
        "2. Break ties using detection-success rate at `IoU >= 0.50`.",
        "3. Then use median IoU.",
        "4. Prefer the simpler pipeline if results are effectively tied.",
        "5. Do not choose a method based only on a few attractive visual examples.",
        "",
        (
            "| Experiment ID | Hypothesis | Exact Change | Parameters | Primary N | "
            "Primary Mean IoU | Delta Mean IoU vs exp01 | Primary Det. Success (IoU>=0.5) | "
            "Delta Det. Success vs exp01 | Primary Median IoU | Primary Mean Dice | "
            "Failure Counts (Succ/BgMerge/Wrong/AllRej/NoFg) | Qualitative Result | "
            "Decision | Reason |"
        ),
        (
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | :--- | :--- | :--- | :--- |"
        ),
    ]
    for row in existing_rows:
        exact_chg = row.get("exact_change", "")
        if not exact_chg or (isinstance(exact_chg, float) and np.isnan(exact_chg)):
            exact_chg = "-"
        fail_summary = row.get("primary_failure_summary", "")
        if not fail_summary or (isinstance(fail_summary, float) and np.isnan(fail_summary)):
            fail_summary = "-"
        prim_n = row.get("primary_n")
        prim_n_valid = prim_n is not None and not (
            isinstance(prim_n, float) and np.isnan(prim_n)
        )
        prim_n_str = str(int(prim_n)) if prim_n_valid else "-"
        md_lines.append(
            f"| `{row['experiment_id']}` | {row['hypothesis']} | {exact_chg} | "
            f"`{row['parameters']}` | {prim_n_str} | "
            f"{_format_opt_float(row.get('primary_mean_iou'))} | "
            f"{_format_opt_float(row.get('delta_mean_iou_vs_exp01'), signed=True)} | "
            f"{_format_opt_float(row.get('primary_detection_success_rate'))} | "
            f"{_format_opt_float(row.get('delta_det_success_vs_exp01'), signed=True)} | "
            f"{_format_opt_float(row.get('primary_median_iou'))} | "
            f"{_format_opt_float(row.get('primary_mean_dice'))} | "
            f"{fail_summary} | {row.get('qualitative_result', '-')} | "
            f"`{row['decision']}` | {row['reason']} |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return csv_path, md_path


def run_single_experiment(
    trial: ExperimentTrialSpec,
    suite_cfg: ExperimentsSuiteConfig,
) -> dict[str, Any]:
    """Run one classical segmentation trial strictly on eligible development images."""
    if suite_cfg.split != DEVELOPMENT_SPLIT:
        raise ExperimentLeakageError(
            f"Refusing to run Phase 3 experiment on split={suite_cfg.split!r}."
        )

    exp_dir = suite_cfg.output_dir / trial.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    resolved_cfg_path = exp_dir / "config_used.yaml"
    resolved_cfg_path.write_text(
        yaml.safe_dump(classical_config_to_dict(trial.pipeline), sort_keys=False),
        encoding="utf-8",
    )

    run_timestamp = datetime.now(timezone.utc).isoformat()
    if trial.deliberately_not_run:
        summary_payload = {
            "experiment_id": trial.experiment_id,
            "generated_at": run_timestamp,
            "split": DEVELOPMENT_SPLIT,
            "status": "deliberately_not_run",
            "hypothesis": trial.hypothesis,
            "exact_change": trial.exact_change,
            "parameters_summary": _compact_param_summary(trial.pipeline),
            "config": classical_config_to_dict(trial.pipeline),
            "decision": trial.decision,
            "reason": trial.reason,
        }
        (exp_dir / "summary.json").write_text(
            json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
        )
        (exp_dir / "summary.md").write_text(
            f"# Experiment `{trial.experiment_id}` (Deliberately Not Run)\n\n"
            f"- **Hypothesis:** {trial.hypothesis}\n"
            f"- **Exact Change:** {trial.exact_change or '-'}\n"
            f"- **Parameters:** `{_compact_param_summary(trial.pipeline)}`\n"
            f"- **Decision:** `{trial.decision}`\n"
            f"- **Reason:** {trial.reason}\n",
            encoding="utf-8",
        )
        log_entry = {
            "experiment_id": trial.experiment_id,
            "timestamp": run_timestamp,
            "hypothesis": trial.hypothesis,
            "exact_change": trial.exact_change,
            "parameters": _compact_param_summary(trial.pipeline),
            "primary_cohort": "development / primary_evaluation_eligible",
            "primary_n": None,
            "primary_mean_iou": None,
            "delta_mean_iou_vs_exp01": None,
            "primary_median_iou": None,
            "primary_std_iou": None,
            "primary_mean_dice": None,
            "primary_mean_precision": None,
            "primary_mean_recall": None,
            "primary_detection_rate": None,
            "primary_detection_success_rate": None,
            "delta_det_success_vs_exp01": None,
            "primary_failure_summary": "Not run (see reason)",
            "secondary_n": 0,
            "secondary_mean_iou": None,
            "secondary_detection_success_rate": None,
            "qualitative_result": trial.qualitative_result,
            "decision": trial.decision,
            "reason": trial.reason,
        }
        _update_experiment_logs(suite_cfg.output_dir, log_entry)
        logger.info("Recorded %s as deliberately not run.", trial.experiment_id)
        return summary_payload

    dev_df = load_development_cohort(
        manifest_path=suite_cfg.eligibility_manifest_path,
        include_secondary=suite_cfg.include_secondary,
        include_optional_full=suite_cfg.include_optional_full,
    )

    overlays_dir = exp_dir / "overlays"
    masks_dir = exp_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    if suite_cfg.save_overlays:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    overlay_paths: dict[str, Path] = {}
    t_start = time.perf_counter()

    for _, row in dev_df.iterrows():
        if str(row["split"]) != DEVELOPMENT_SPLIT:
            raise ExperimentLeakageError(f"Non-development row {row['relative_path']} encountered.")

        rel_path = str(row["relative_path"])
        img_path = suite_cfg.data_root / rel_path
        ref_mask_path = suite_cfg.data_root / str(row["mask_path"])

        bgr = load_image_bgr(img_path)
        ref_mask = _load_binary_mask_png(ref_mask_path)

        t0 = time.perf_counter()
        seg_res = segment_image(bgr, trial.pipeline)
        runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        m = compute_mask_metrics(
            pred_mask=seg_res.selected_mask,
            ref_mask=ref_mask,
            iou_success_threshold=suite_cfg.iou_success_threshold,
        )

        safe_stem = rel_path.replace("/", "__").replace(".jpg", "")
        pred_mask_out = masks_dir / f"{safe_stem}.png"
        Image.fromarray(seg_res.selected_mask.astype(np.uint8) * 255).save(pred_mask_out)

        if suite_cfg.save_overlays:
            ov_out = overlays_dir / f"{safe_stem}_overlay.png"
            ov_img = render_classical_overlay(
                bgr,
                seg_res.selected_mask,
                ref_mask=ref_mask,
                title=f"{row['source_id']} | IoU={m.iou:.3f} | {row['eligibility_category']}",
            )
            cv2.imwrite(str(ov_out), ov_img)
            overlay_paths[rel_path] = ov_out

        rows.append(
            {
                "relative_path": rel_path,
                "split": str(row["split"]),
                "source_id": str(row["source_id"]),
                "eligibility_category": str(row["eligibility_category"]),
                "primary_evaluation_eligible": bool(row["primary_evaluation_eligible"]),
                "secondary_evaluation_eligible": bool(row["secondary_evaluation_eligible"]),
                "review_only": bool(row["review_only"]),
                "has_valid_mask": bool(row["has_valid_mask"]),
                "chosen_polarity": seg_res.chosen_polarity,
                "num_admissible_candidates": len(seg_res.admissible_instances),
                "failure_reason": seg_res.failure_reason or "",
                "has_prediction": m.has_prediction,
                "detection_success": m.detection_success,
                "iou": round(m.iou, 6),
                "dice": round(m.dice, 6),
                "precision": round(m.precision, 6),
                "recall": round(m.recall, 6),
                "pred_area_px": m.pred_area_px,
                "ref_area_px": m.ref_area_px,
                "pred_area_fraction": round(m.pred_area_fraction, 6),
                "ref_area_fraction": round(m.ref_area_fraction, 6),
                "runtime_ms": runtime_ms,
                "pred_mask_path": pred_mask_out.as_posix(),
                "ref_mask_path": str(row["mask_path"]),
            }
        )

    total_time_sec = round(time.perf_counter() - t_start, 3)
    per_image_df = pd.DataFrame.from_records(rows)
    per_image_csv = exp_dir / "per_image_metrics.csv"
    per_image_df.to_csv(per_image_csv, index=False)

    tiered = build_tiered_metric_reports(
        per_image_df=per_image_df,
        iou_success_threshold=suite_cfg.iou_success_threshold,
    )
    failure_cats = compute_failure_category_counts(
        per_image_df=per_image_df,
        iou_success_threshold=suite_cfg.iou_success_threshold,
    )
    grid_path = None
    if suite_cfg.save_overlays:
        grid_path = _build_qualitative_grid(
            per_image_df=per_image_df,
            overlay_paths=overlay_paths,
            out_path=exp_dir / "qualitative_grid.png",
            max_items=suite_cfg.qualitative_grid_count,
        )

    primary_m = tiered["primary"]["metrics"]
    secondary_m = tiered["secondary"]["metrics"]
    primary_mean_iou = float(primary_m["iou"]["mean"] or 0.0)
    primary_median_iou = float(primary_m["iou"]["median"] or 0.0)
    primary_det_succ = float(primary_m["detection_success_rate"] or 0.0)

    baseline_ref = _load_baseline_primary_metrics(suite_cfg.output_dir)
    if trial.experiment_id == "exp01_baseline_gray_otsu":
        delta_iou = 0.0
        delta_succ = 0.0
        delta_med = 0.0
    elif baseline_ref is not None:
        delta_iou = round(primary_mean_iou - baseline_ref["mean_iou"], 4)
        delta_succ = round(primary_det_succ - baseline_ref["detection_success_rate"], 4)
        delta_med = round(primary_median_iou - baseline_ref["median_iou"], 4)
    else:
        delta_iou = None
        delta_succ = None
        delta_med = None

    comparison_vs_exp01 = (
        {
            "baseline_experiment_id": "exp01_baseline_gray_otsu",
            "baseline_primary_mean_iou": (
                baseline_ref["mean_iou"] if baseline_ref else primary_mean_iou
            ),
            "baseline_primary_det_success_rate": (
                baseline_ref["detection_success_rate"] if baseline_ref else primary_det_succ
            ),
            "baseline_primary_median_iou": (
                baseline_ref["median_iou"] if baseline_ref else primary_median_iou
            ),
            "delta_mean_iou": delta_iou,
            "delta_det_success_rate": delta_succ,
            "delta_median_iou": delta_med,
        }
        if delta_iou is not None
        else None
    )

    summary_payload: dict[str, Any] = {
        "experiment_id": trial.experiment_id,
        "generated_at": run_timestamp,
        "split": DEVELOPMENT_SPLIT,
        "reference_disclaimer": (
            "Metrics compare classical predictions against Phase 2 SAM pretrained-model "
            "reference masks (NOT human ground truth) on the development split only."
        ),
        "hypothesis": trial.hypothesis,
        "exact_change": trial.exact_change,
        "parameters_summary": _compact_param_summary(trial.pipeline),
        "config": classical_config_to_dict(trial.pipeline),
        "runtime_sec": total_time_sec,
        "tiered_metrics": tiered,
        "primary_failure_categories": failure_cats,
        "comparison_vs_exp01_baseline": comparison_vs_exp01,
        "outputs": {
            "per_image_metrics_csv": per_image_csv.as_posix(),
            "config_used_yaml": resolved_cfg_path.as_posix(),
            "qualitative_grid_png": grid_path.as_posix() if grid_path else None,
        },
    }
    summary_json_path = exp_dir / "summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    # Render Markdown summary: report strictly primary when secondary/optional are disabled
    if not suite_cfg.include_secondary and not suite_cfg.include_optional_full:
        pm = primary_m
        metrics_md = (
            "### Primary Metric Table (development — Clean Automatic References Only)\n\n"
            "| Tier / Cohort | N | Mean IoU | Median IoU | Std IoU | "
            "Mean Dice | Mean Precision | Mean Recall | Det. Success (IoU >= 0.5) |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
            f"| Primary (`primary_evaluation_eligible`) | {pm['count']} | "
            f"{pm['iou']['mean']:.4f} | {pm['iou']['median']:.4f} | {pm['iou']['std']:.4f} | "
            f"{pm['dice']['mean']:.4f} | {pm['precision']['mean']:.4f} | "
            f"{pm['recall']['mean']:.4f} | {pm['detection_success_rate']:.4f} |\n\n"
        )
    else:
        metrics_md = render_tiered_metrics_markdown(tiered, split_label="development")

    cmp_md = ""
    if comparison_vs_exp01 is not None:
        cmp_md = (
            "### Direct Comparison to `exp01_baseline_gray_otsu`\n\n"
            "| Metric | `exp01_baseline_gray_otsu` | This Experiment | Delta vs `exp01` |\n"
            "| :--- | ---: | ---: | ---: |\n"
            f"| Primary Mean IoU | {comparison_vs_exp01['baseline_primary_mean_iou']:.4f} | "
            f"{primary_mean_iou:.4f} | {delta_iou:+.4f} |\n"
            f"| Primary Det. Success (IoU >= 0.50) | "
            f"{comparison_vs_exp01['baseline_primary_det_success_rate']:.4f} | "
            f"{primary_det_succ:.4f} | {delta_succ:+.4f} |\n"
            f"| Primary Median IoU | {comparison_vs_exp01['baseline_primary_median_iou']:.4f} | "
            f"{primary_median_iou:.4f} | {delta_med:+.4f} |\n\n"
        )

    summary_md_path = exp_dir / "summary.md"
    summary_md_path.write_text(
        f"# Experiment `{trial.experiment_id}` (Development Split Only)\n\n"
        f"- **Hypothesis:** {trial.hypothesis}\n"
        f"- **Exact Change:** {trial.exact_change or '-'}\n"
        f"- **Parameters:** `{_compact_param_summary(trial.pipeline)}`\n\n"
        + metrics_md
        + cmp_md
        + _render_failure_categories_markdown(failure_cats),
        encoding="utf-8",
    )

    oc = failure_cats["outcome_counts"]
    fail_summary = (
        f"{oc['success_iou_ge_threshold']}/"
        f"{oc['background_merge_oversegmentation']}/"
        f"{oc['wrong_region_or_fragment']}/"
        f"{oc['all_candidates_rejected']}/"
        f"{oc['no_foreground_regions']}"
    )

    log_entry = {
        "experiment_id": trial.experiment_id,
        "timestamp": run_timestamp,
        "hypothesis": trial.hypothesis,
        "exact_change": trial.exact_change,
        "parameters": _compact_param_summary(trial.pipeline),
        "primary_cohort": "development / primary_evaluation_eligible",
        "primary_n": primary_m["count"],
        "primary_mean_iou": primary_mean_iou,
        "delta_mean_iou_vs_exp01": delta_iou,
        "primary_median_iou": primary_median_iou,
        "primary_std_iou": primary_m["iou"]["std"] or 0.0,
        "primary_mean_dice": primary_m["dice"]["mean"] or 0.0,
        "primary_mean_precision": primary_m["precision"]["mean"] or 0.0,
        "primary_mean_recall": primary_m["recall"]["mean"] or 0.0,
        "primary_detection_rate": primary_m["detection_rate"] or 0.0,
        "primary_detection_success_rate": primary_det_succ,
        "delta_det_success_vs_exp01": delta_succ,
        "primary_failure_summary": fail_summary,
        "secondary_n": secondary_m["count"],
        "secondary_mean_iou": secondary_m["iou"]["mean"] or 0.0,
        "secondary_detection_success_rate": secondary_m["detection_success_rate"] or 0.0,
        "qualitative_result": trial.qualitative_result,
        "decision": trial.decision,
        "reason": trial.reason,
    }
    _update_experiment_logs(suite_cfg.output_dir, log_entry)

    logger.info(
        "Completed %s (development): primary_n=%d mean_iou=%.4f median_iou=%.4f "
        "mean_dice=%.4f det_success=%.4f",
        trial.experiment_id,
        primary_m["count"],
        primary_mean_iou,
        primary_median_iou,
        primary_m["dice"]["mean"] or 0.0,
        primary_det_succ,
    )
    return summary_payload


def run_experiments_suite(
    suite_cfg: ExperimentsSuiteConfig,
    experiment_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Run selected (or all enabled) Phase 3 trials on the development split."""
    requested = set(experiment_ids) if experiment_ids else None
    if requested is not None:
        known = {t.experiment_id for t in suite_cfg.experiments}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown experiment id(s): {unknown}. Known: {sorted(known)}")

    results: list[dict[str, Any]] = []
    for trial in suite_cfg.experiments:
        if requested is not None:
            if trial.experiment_id not in requested:
                continue
        elif not trial.enabled:
            continue
        results.append(run_single_experiment(trial, suite_cfg))
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Phase 3 classical segmentation experiments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run config-driven Phase 3 classical OpenCV segmentation experiments "
            "strictly on the development split."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Path to Phase 3 experiments YAML config (default: configs/experiments.yaml).",
    )
    parser.add_argument(
        "--experiment",
        nargs="+",
        default=None,
        help="Optional experiment ID(s) to run (defaults to all enabled trials in config).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m egg_tracker.experiments`."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    suite_cfg = load_experiments_config(args.config)
    results = run_experiments_suite(suite_cfg, experiment_ids=args.experiment)
    if not results:
        logger.warning("No enabled experiments matched the selection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
