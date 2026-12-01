"""Unit tests for dataset discovery, source-ID extraction, and inventory CSV output."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from egg_tracker.inventory import build_inventory, extract_source_id, main


def _save_solid_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")


def test_extract_source_id_handles_roboflow_and_plain_names() -> None:
    assert (
        extract_source_id("not_damaged_100_jpg.rf.5d780a6024004fa2f68741fa56ddf4c9.jpg")
        == "not_damaged_100_jpg"
    )
    assert (
        extract_source_id("train/egg/sample_01_png.rf.abcdef123456.jpg") == "sample_01_png"
    )
    assert extract_source_id("plain_egg_image.png") == "plain_egg_image"


def test_extract_source_id_rejects_empty_prefix() -> None:
    with pytest.raises(ValueError, match="empty prefix"):
        extract_source_id(".rf.abcdef.jpg")


def test_build_inventory_discovers_images_and_ignores_non_data(tmp_path: Path) -> None:
    _save_solid_image(
        tmp_path / "train" / "egg" / "egg_01_jpg.rf.aaa111.jpg",
        size=(64, 48),
        color=(200, 180, 150),
    )
    _save_solid_image(
        tmp_path / "valid" / "egg" / "egg_01_jpg.rf.bbb222.jpg",
        size=(64, 48),
        color=(200, 180, 150),
    )
    _save_solid_image(
        tmp_path / "train" / "Unlabeled" / "egg_02_jpg.rf.ccc333.jpg",
        size=(80, 60),
        color=(10, 20, 30),
    )
    # Non-image and excluded-directory files should not be inventoried.
    (tmp_path / "train" / "egg" / "notes.txt").write_text("ignore me", encoding="utf-8")
    _save_solid_image(
        tmp_path / "results" / "overlay.jpg",
        size=(32, 32),
        color=(0, 0, 0),
    )

    df = build_inventory(tmp_path)
    assert len(df) == 3
    assert df["source_id"].tolist() == ["egg_02_jpg", "egg_01_jpg", "egg_01_jpg"]
    assert int(df["is_unlabeled"].sum()) == 1
    assert df.loc[df["source_id"] == "egg_01_jpg", "source_id_group_size"].tolist() == [2, 2]
    assert df.loc[df["source_id"] == "egg_01_jpg", "width"].tolist() == [64, 64]
    assert df.loc[df["source_id"] == "egg_01_jpg", "height"].tolist() == [48, 48]

    labeled_only = build_inventory(tmp_path, exclude_unlabeled=True)
    assert len(labeled_only) == 2
    assert not labeled_only["is_unlabeled"].any()


def test_inventory_cli_writes_csv(tmp_path: Path) -> None:
    _save_solid_image(
        tmp_path / "train" / "egg" / "egg_10_jpg.rf.111111.jpg",
        size=(100, 100),
        color=(220, 210, 200),
    )
    out_csv = tmp_path / "results" / "manifests" / "inventory.csv"

    exit_code = main(["--data-dir", str(tmp_path), "--out", str(out_csv)])
    assert exit_code == 0
    assert out_csv.exists()

    loaded = pd.read_csv(out_csv)
    assert len(loaded) == 1
    assert loaded.loc[0, "source_id"] == "egg_10_jpg"
    assert loaded.loc[0, "width"] == 100
    assert loaded.loc[0, "height"] == 100
