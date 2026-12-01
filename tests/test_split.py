"""Unit tests for leakage-safe filename grouping, 80:20 splitting, and verification."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from egg_tracker.split import (
    DEVELOPMENT_SPLIT,
    EVALUATION_SPLIT,
    LeakageError,
    create_grouped_split,
    main,
    verify_no_leakage,
)


def _make_synthetic_inventory() -> pd.DataFrame:
    """Create a synthetic inventory with multi-variant source groups and exact-hash duplicates."""
    rows: list[dict[str, object]] = []
    # 8 distinct source groups; group_0 has 3 augmented variants (distinct hashes),
    # group_1 and group_2 have different source_ids but share the same file hash.
    for i in range(10):
        rows.append(
            {
                "relative_path": f"train/egg/img_{i:02d}_jpg.rf.hash{i:02d}a.jpg",
                "filename": f"img_{i:02d}_jpg.rf.hash{i:02d}a.jpg",
                "original_split": "train",
                "class_label": "egg",
                "is_unlabeled": False,
                "source_id": f"img_{i:02d}_jpg",
                "width": 640,
                "height": 640,
                "file_sha256": f"filehash_{i:02d}_a",
                "pixel_sha256": f"pixhash_{i:02d}_a",
            }
        )

    # Augmented variants of img_00_jpg with different hashes (must stay with img_00_jpg).
    for variant_idx, orig_split in enumerate(["valid", "test"], start=1):
        rows.append(
            {
                "relative_path": f"{orig_split}/egg/img_00_jpg.rf.aug{variant_idx}.jpg",
                "filename": f"img_00_jpg.rf.aug{variant_idx}.jpg",
                "original_split": orig_split,
                "class_label": "egg",
                "is_unlabeled": False,
                "source_id": "img_00_jpg",
                "width": 640,
                "height": 640,
                "file_sha256": f"filehash_00_aug_{variant_idx}",
                "pixel_sha256": f"pixhash_00_aug_{variant_idx}",
            }
        )

    # Cross-named exact duplicate: different source_id ("img_dup_jpg"), same hashes as img_01_jpg.
    rows.append(
        {
            "relative_path": "valid/egg/img_dup_jpg.rf.dup1.jpg",
            "filename": "img_dup_jpg.rf.dup1.jpg",
            "original_split": "valid",
            "class_label": "egg",
            "is_unlabeled": False,
            "source_id": "img_dup_jpg",
            "width": 640,
            "height": 640,
            "file_sha256": "filehash_01_a",
            "pixel_sha256": "pixhash_01_a",
        }
    )

    # Unlabeled row that should be excluded by default.
    rows.append(
        {
            "relative_path": "train/Unlabeled/unlabeled_01_jpg.rf.u1.jpg",
            "filename": "unlabeled_01_jpg.rf.u1.jpg",
            "original_split": "train",
            "class_label": "Unlabeled",
            "is_unlabeled": True,
            "source_id": "unlabeled_01_jpg",
            "width": 640,
            "height": 640,
            "file_sha256": "filehash_unlabeled",
            "pixel_sha256": "pixhash_unlabeled",
        }
    )
    return pd.DataFrame(rows)


def test_grouped_split_keeps_source_variants_and_duplicates_together() -> None:
    inv = _make_synthetic_inventory()
    split_df, excluded_unlabeled = create_grouped_split(inv, seed=42, dev_ratio=0.8)

    assert excluded_unlabeled == 1
    assert len(split_df) == 13
    assert set(split_df["split"].unique()) == {DEVELOPMENT_SPLIT, EVALUATION_SPLIT}

    # All 3 variants of img_00_jpg must land in the exact same split.
    img00_splits = set(split_df.loc[split_df["source_id"] == "img_00_jpg", "split"])
    assert len(img00_splits) == 1

    # img_01_jpg and img_dup_jpg share content hashes, so they must share a group and split.
    dup_rows = split_df.loc[split_df["source_id"].isin(["img_01_jpg", "img_dup_jpg"])]
    assert dup_rows["group_id"].nunique() == 1
    assert dup_rows["split"].nunique() == 1

    report = verify_no_leakage(split_df)
    assert report.passed is True
    assert report.overlapping_source_ids == 0
    assert report.overlapping_file_hashes == 0
    assert report.overlapping_pixel_hashes == 0


def test_grouped_split_is_deterministic_across_row_permutations() -> None:
    inv = _make_synthetic_inventory()
    shuffled_inv = inv.sample(frac=1.0, random_state=99).reset_index(drop=True)

    split_a, _ = create_grouped_split(inv, seed=42, dev_ratio=0.8, generated_at="fixed")
    split_b, _ = create_grouped_split(shuffled_inv, seed=42, dev_ratio=0.8, generated_at="fixed")

    pd.testing.assert_frame_equal(split_a, split_b)


def test_verify_no_leakage_catches_source_id_and_hash_overlap() -> None:
    inv = _make_synthetic_inventory()
    split_df, _ = create_grouped_split(inv, seed=42, dev_ratio=0.8)

    # 1. Force a source_id collision across splits.
    leaked_source = split_df.copy()
    eval_idx = leaked_source.index[leaked_source["split"] == EVALUATION_SPLIT][0]
    dev_source = leaked_source.loc[leaked_source["split"] == DEVELOPMENT_SPLIT, "source_id"].iloc[0]
    leaked_source.loc[eval_idx, "source_id"] = dev_source
    with pytest.raises(LeakageError, match="source_id overlap"):
        verify_no_leakage(leaked_source)

    # 2. Force a file_sha256 collision across splits.
    leaked_file_hash = split_df.copy()
    dev_hash = leaked_file_hash.loc[
        leaked_file_hash["split"] == DEVELOPMENT_SPLIT, "file_sha256"
    ].iloc[0]
    leaked_file_hash.loc[eval_idx, "file_sha256"] = dev_hash
    with pytest.raises(LeakageError, match="file_sha256 overlap"):
        verify_no_leakage(leaked_file_hash)

    # 3. Force a pixel_sha256 collision across splits.
    leaked_pixel_hash = split_df.copy()
    dev_pix = leaked_pixel_hash.loc[
        leaked_pixel_hash["split"] == DEVELOPMENT_SPLIT, "pixel_sha256"
    ].iloc[0]
    leaked_pixel_hash.loc[eval_idx, "pixel_sha256"] = dev_pix
    with pytest.raises(LeakageError, match="pixel_sha256 overlap"):
        verify_no_leakage(leaked_pixel_hash)


def test_split_cli_and_verify_only(tmp_path: Path) -> None:
    inv = _make_synthetic_inventory()
    inv_path = tmp_path / "inventory.csv"
    out_path = tmp_path / "split.csv"
    inv.to_csv(inv_path, index=False)

    exit_code = main(
        ["--inventory", str(inv_path), "--out", str(out_path), "--seed", "42", "--dev-ratio", "0.8"]
    )
    assert exit_code == 0
    assert out_path.exists()
    assert (tmp_path / "split_summary.json").exists()

    verify_code = main(["--verify-only", str(out_path)])
    assert verify_code == 0
