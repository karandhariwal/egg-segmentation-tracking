"""Leakage-safe grouped 80:20 development/evaluation split and verification."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEVELOPMENT_SPLIT = "development"
EVALUATION_SPLIT = "evaluation"
VALID_SPLITS: frozenset[str] = frozenset({DEVELOPMENT_SPLIT, EVALUATION_SPLIT})


class LeakageError(ValueError):
    """Raised when a split manifest violates group, source-ID, or hash isolation."""


@dataclass(frozen=True)
class LeakageReport:
    """Summary of leakage verification checks on a split DataFrame."""

    passed: bool
    total_images: int
    total_groups: int
    development_images: int
    development_groups: int
    evaluation_images: int
    evaluation_groups: int
    overlapping_source_ids: int
    overlapping_file_hashes: int
    overlapping_pixel_hashes: int
    overlapping_group_ids: int


class _UnionFind:
    """Disjoint-set structure for merging rows that share source IDs or content hashes."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_leakage_safe_groups(df: pd.DataFrame) -> pd.Series:
    """Group rows by `source_id` and transitive file/pixel hash equivalence.

    Any two rows sharing `source_id`, `file_sha256`, or (when present)
    `pixel_sha256` are placed into the same group so neither augmented variants
    nor exact duplicate images can cross between splits.
    """
    required = {"source_id", "file_sha256"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Inventory DataFrame missing required columns: {sorted(missing)}")

    n = len(df)
    if n == 0:
        return pd.Series([], index=df.index, dtype="object")

    uf = _UnionFind(n)
    key_columns = ["source_id", "file_sha256"]
    if "pixel_sha256" in df.columns:
        key_columns.append("pixel_sha256")

    for col in key_columns:
        seen: dict[str, int] = {}
        for idx, val in enumerate(df[col].astype(str)):
            if val in seen:
                uf.union(seen[val], idx)
            else:
                seen[val] = idx

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        components[uf.find(idx)].append(idx)

    source_ids = df["source_id"].astype(str).tolist()
    group_labels = [""] * n
    for member_indices in components.values():
        canonical = min(source_ids[i] for i in member_indices)
        for idx in member_indices:
            group_labels[idx] = canonical

    return pd.Series(group_labels, index=df.index, dtype="object")


def create_grouped_split(
    inventory_df: pd.DataFrame,
    seed: int = 42,
    dev_ratio: float = 0.8,
    include_unlabeled: bool = False,
    generated_at: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Create a deterministic grouped development/evaluation split from inventory rows.

    Returns `(split_df, excluded_unlabeled_count)`.
    """
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError(f"dev_ratio must be strictly between 0 and 1; got {dev_ratio}.")

    required = {"relative_path", "source_id", "file_sha256"}
    missing = required - set(inventory_df.columns)
    if missing:
        raise ValueError(f"Inventory DataFrame missing required columns: {sorted(missing)}")

    df = inventory_df.copy()
    excluded_unlabeled_count = 0
    if not include_unlabeled and "is_unlabeled" in df.columns:
        unlabeled_mask = df["is_unlabeled"].astype(bool)
        excluded_unlabeled_count = int(unlabeled_mask.sum())
        df = df.loc[~unlabeled_mask].copy()

    if df.empty:
        raise ValueError("No usable images remain after filtering unlabeled samples.")

    df = df.sort_values("relative_path").reset_index(drop=True)
    df["group_id"] = assign_leakage_safe_groups(df)

    unique_groups = sorted(df["group_id"].unique().tolist())
    if len(unique_groups) < 2:
        raise ValueError(
            f"At least 2 distinct source groups are required to split; found {len(unique_groups)}."
        )

    rng = random.Random(seed)
    shuffled_groups = list(unique_groups)
    rng.shuffle(shuffled_groups)

    n_dev_groups = round(len(shuffled_groups) * dev_ratio)
    n_dev_groups = max(1, min(len(shuffled_groups) - 1, n_dev_groups))

    dev_group_set = set(shuffled_groups[:n_dev_groups])
    df["split"] = df["group_id"].map(
        lambda g: DEVELOPMENT_SPLIT if g in dev_group_set else EVALUATION_SPLIT
    )
    df["seed"] = int(seed)
    df["dev_ratio"] = float(dev_ratio)
    df["generated_at"] = generated_at or datetime.now(timezone.utc).isoformat()

    verify_no_leakage(df)
    return df, excluded_unlabeled_count


def verify_no_leakage(split_df: pd.DataFrame) -> LeakageReport:
    """Verify that no source ID, content hash, group ID, or path leaks across splits."""
    required = {"relative_path", "source_id", "file_sha256", "split"}
    missing = required - set(split_df.columns)
    if missing:
        raise LeakageError(f"Split DataFrame missing required columns: {sorted(missing)}")

    if split_df.empty:
        raise LeakageError("Split DataFrame is empty.")

    if split_df["relative_path"].duplicated().any():
        dups = split_df.loc[split_df["relative_path"].duplicated(), "relative_path"].tolist()
        raise LeakageError(f"Duplicate relative_path entries detected in split: {dups[:5]}")

    split_values = set(split_df["split"].astype(str).unique())
    unexpected = split_values - VALID_SPLITS
    if unexpected:
        raise LeakageError(f"Unexpected split labels found: {sorted(unexpected)}")
    if split_values != VALID_SPLITS:
        raise LeakageError(
            f"Both '{DEVELOPMENT_SPLIT}' and '{EVALUATION_SPLIT}' splits must be non-empty; "
            f"found {sorted(split_values)}."
        )

    dev_df = split_df.loc[split_df["split"] == DEVELOPMENT_SPLIT]
    eval_df = split_df.loc[split_df["split"] == EVALUATION_SPLIT]

    source_overlap = sorted(set(dev_df["source_id"]) & set(eval_df["source_id"]))
    file_hash_overlap = sorted(set(dev_df["file_sha256"]) & set(eval_df["file_sha256"]))
    pixel_hash_overlap: list[str] = []
    if "pixel_sha256" in split_df.columns:
        pixel_hash_overlap = sorted(set(dev_df["pixel_sha256"]) & set(eval_df["pixel_sha256"]))

    group_col = "group_id" if "group_id" in split_df.columns else "source_id"
    group_overlap = sorted(set(dev_df[group_col]) & set(eval_df[group_col]))

    errors: list[str] = []
    if source_overlap:
        errors.append(f"source_id overlap ({len(source_overlap)}): {source_overlap[:5]}")
    if file_hash_overlap:
        errors.append(
            f"file_sha256 overlap ({len(file_hash_overlap)}): {file_hash_overlap[:5]}"
        )
    if pixel_hash_overlap:
        errors.append(
            f"pixel_sha256 overlap ({len(pixel_hash_overlap)}): {pixel_hash_overlap[:5]}"
        )
    if group_overlap:
        errors.append(f"group_id overlap ({len(group_overlap)}): {group_overlap[:5]}")

    if errors:
        raise LeakageError("Data leakage detected across splits: " + "; ".join(errors))

    return LeakageReport(
        passed=True,
        total_images=len(split_df),
        total_groups=int(split_df[group_col].nunique()),
        development_images=len(dev_df),
        development_groups=int(dev_df[group_col].nunique()),
        evaluation_images=len(eval_df),
        evaluation_groups=int(eval_df[group_col].nunique()),
        overlapping_source_ids=0,
        overlapping_file_hashes=0,
        overlapping_pixel_hashes=0,
        overlapping_group_ids=0,
    )


def build_split_summary(
    split_df: pd.DataFrame,
    report: LeakageReport,
    inventory_path: Path,
    seed: int,
    dev_ratio: float,
    include_unlabeled: bool,
    excluded_unlabeled_count: int,
) -> dict[str, object]:
    """Build a structured JSON-serializable summary dictionary for a split run."""
    total_images = report.total_images
    total_groups = report.total_groups
    generated_at = str(split_df["generated_at"].iloc[0])

    return {
        "generated_at": generated_at,
        "inventory_path": inventory_path.as_posix(),
        "seed": seed,
        "dev_ratio": dev_ratio,
        "include_unlabeled": include_unlabeled,
        "excluded_unlabeled_count": excluded_unlabeled_count,
        "total_images": total_images,
        "total_groups": total_groups,
        "development": {
            "images": report.development_images,
            "groups": report.development_groups,
            "image_fraction": round(report.development_images / total_images, 4),
            "group_fraction": round(report.development_groups / total_groups, 4),
        },
        "evaluation": {
            "images": report.evaluation_images,
            "groups": report.evaluation_groups,
            "image_fraction": round(report.evaluation_images / total_images, 4),
            "group_fraction": round(report.evaluation_groups / total_groups, 4),
        },
        "leakage_check": asdict(report),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for creating or verifying a grouped split."""
    parser = argparse.ArgumentParser(
        description="Create or verify a deterministic, leakage-safe 80:20 dataset split."
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("results/manifests/inventory.csv"),
        help="Input inventory CSV path (default: results/manifests/inventory.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/manifests/split.csv"),
        help="Output split manifest CSV path (default: results/manifests/split.csv).",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional summary JSON path (default: <out_dir>/<out_stem>_summary.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for group shuffling (default: 42).",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.8,
        help="Fraction of source groups assigned to development (default: 0.8).",
    )
    parser.add_argument(
        "--include-unlabeled",
        action="store_true",
        help="Include images marked as Unlabeled in the split (excluded by default).",
    )
    parser.add_argument(
        "--verify-only",
        type=Path,
        default=None,
        help="Verify an existing split CSV for leakage without regenerating it.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m egg_tracker.split`."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.verify_only is not None:
        if not args.verify_only.exists():
            raise FileNotFoundError(f"Split manifest not found: '{args.verify_only}'")
        existing_df = pd.read_csv(args.verify_only)
        report = verify_no_leakage(existing_df)
        logger.info(
            "Leakage check PASSED for %s | dev=%d images (%d groups) | eval=%d images (%d groups)",
            args.verify_only.as_posix(),
            report.development_images,
            report.development_groups,
            report.evaluation_images,
            report.evaluation_groups,
        )
        return 0

    if not args.inventory.exists():
        raise FileNotFoundError(
            f"Inventory CSV not found at '{args.inventory}'. "
            "Run `python -m egg_tracker.inventory` first."
        )

    inventory_df = pd.read_csv(args.inventory)
    split_df, excluded_unlabeled = create_grouped_split(
        inventory_df=inventory_df,
        seed=args.seed,
        dev_ratio=args.dev_ratio,
        include_unlabeled=args.include_unlabeled,
    )
    report = verify_no_leakage(split_df)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(out_path, index=False)

    summary_path = (
        args.summary_out
        if args.summary_out is not None
        else out_path.parent / f"{out_path.stem}_summary.json"
    )
    summary = build_split_summary(
        split_df=split_df,
        report=report,
        inventory_path=args.inventory,
        seed=args.seed,
        dev_ratio=args.dev_ratio,
        include_unlabeled=args.include_unlabeled,
        excluded_unlabeled_count=excluded_unlabeled,
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    logger.info("Wrote split manifest to %s", out_path.as_posix())
    logger.info("Wrote split summary to %s", summary_path.as_posix())
    if excluded_unlabeled:
        logger.info("Excluded %d unlabeled image(s) from split.", excluded_unlabeled)
    logger.info(
        "Split summary: development=%d images (%d groups, %.1f%%) | "
        "evaluation=%d images (%d groups, %.1f%%)",
        report.development_images,
        report.development_groups,
        100.0 * report.development_images / report.total_images,
        report.evaluation_images,
        report.evaluation_groups,
        100.0 * report.evaluation_images / report.total_images,
    )
    logger.info("Leakage check PASSED: 0 overlapping source_ids, file hashes, or pixel hashes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
