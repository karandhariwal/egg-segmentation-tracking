"""Dataset discovery, hashing, and CSV inventory generation."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
        "src",
        "tests",
        "scripts",
        "configs",
        "reports",
        "docs",
        "results",
        "tmp",
        "checkpoints",
        "weights",
    }
)

KNOWN_ORIGINAL_SPLITS: frozenset[str] = frozenset({"train", "valid", "val", "test"})


@dataclass(frozen=True)
class ImageRecord:
    """Metadata record for a single discovered dataset image."""

    relative_path: str
    filename: str
    original_split: str
    class_label: str
    is_unlabeled: bool
    source_id: str
    width: int
    height: int
    mode: str
    file_size_bytes: int
    file_sha256: str
    pixel_sha256: str


def extract_source_id(filename_or_path: str | Path) -> str:
    """Extract the canonical source identity from a filename before `.rf.`.

    Roboflow exports commonly append `.rf.<hash>` to augmented variants of the
    same underlying image (for example,
    `not_damaged_100_jpg.rf.5d780a6024004fa2f68741fa56ddf4c9.jpg` ->
    `not_damaged_100_jpg`). When `.rf.` is absent, the filename stem is used.
    """
    name = Path(filename_or_path).name
    if not name:
        raise ValueError("Cannot extract source_id from an empty filename.")

    if ".rf." in name:
        prefix = name.split(".rf.", 1)[0]
        if not prefix:
            raise ValueError(f"Filename has an empty prefix before '.rf.': {name!r}")
        return prefix

    stem = Path(name).stem
    if not stem:
        raise ValueError(f"Cannot extract source_id from filename: {name!r}")
    return stem


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> tuple[int, int, str, str]:
    """Read image dimensions, original mode, and normalized RGB pixel SHA-256."""
    try:
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            width, height = transposed.size
            mode = transposed.mode or img.mode
            rgb = transposed.convert("RGB")
            pixel_digest = hashlib.sha256()
            pixel_digest.update(f"{width}x{height}:RGB:".encode("ascii"))
            pixel_digest.update(rgb.tobytes())
            return width, height, mode, pixel_digest.hexdigest()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Failed to decode image '{path}': {exc}") from exc


def _infer_path_metadata(rel_path: Path) -> tuple[str, str, bool]:
    """Infer original split folder, class label, and unlabeled flag from a relative path."""
    parts = rel_path.parts
    original_split = (
        parts[0] if len(parts) >= 2 and parts[0].lower() in KNOWN_ORIGINAL_SPLITS else ""
    )
    class_label = rel_path.parent.name if rel_path.parent != Path(".") else ""
    is_unlabeled = any(part.lower() == "unlabeled" for part in parts[:-1])
    return original_split, class_label, is_unlabeled


def discover_images(
    data_dir: Path,
    include_subdirs: Sequence[str] | None = None,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
    exclude_unlabeled: bool = False,
) -> list[Path]:
    """Recursively discover image files under `data_dir` in deterministic order."""
    root = Path(data_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: '{root}'")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: '{root}'")

    search_roots: list[Path]
    if include_subdirs:
        search_roots = []
        for subdir in include_subdirs:
            candidate = root / subdir
            if not candidate.exists():
                raise FileNotFoundError(
                    f"Requested dataset subdirectory '{subdir}' not found under '{root}'."
                )
            if not candidate.is_dir():
                raise NotADirectoryError(
                    f"Requested subdirectory is not a directory: '{candidate}'"
                )
            search_roots.append(candidate)
    else:
        search_roots = [root]

    discovered: list[Path] = []
    for base in search_roots:
        for dirpath, dirnames, filenames in os.walk(base):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in exclude_dirs and not d.startswith(".")
            )
            for fname in sorted(filenames):
                file_path = current_dir / fname
                if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rel_path = file_path.relative_to(root)
                _, _, is_unlabeled = _infer_path_metadata(rel_path)
                if exclude_unlabeled and is_unlabeled:
                    continue
                discovered.append(file_path)

    discovered.sort(key=lambda p: p.relative_to(root).as_posix())
    return discovered


def build_inventory(
    data_dir: Path,
    include_subdirs: Sequence[str] | None = None,
    exclude_unlabeled: bool = False,
) -> pd.DataFrame:
    """Scan `data_dir` and return a DataFrame with image metadata, source IDs, and hashes."""
    root = Path(data_dir).resolve()
    image_paths = discover_images(
        data_dir=root,
        include_subdirs=include_subdirs,
        exclude_unlabeled=exclude_unlabeled,
    )
    if not image_paths:
        raise RuntimeError(
            f"No supported image files ({sorted(IMAGE_EXTENSIONS)}) found under '{root}'."
        )

    records: list[dict[str, object]] = []
    for path in image_paths:
        rel_path = path.relative_to(root)
        original_split, class_label, is_unlabeled = _infer_path_metadata(rel_path)
        source_id = extract_source_id(path.name)
        width, height, mode, pixel_sha256 = inspect_image(path)
        file_sha256 = compute_file_sha256(path)
        file_size_bytes = path.stat().st_size

        records.append(
            asdict(
                ImageRecord(
                    relative_path=rel_path.as_posix(),
                    filename=path.name,
                    original_split=original_split,
                    class_label=class_label,
                    is_unlabeled=is_unlabeled,
                    source_id=source_id,
                    width=width,
                    height=height,
                    mode=mode,
                    file_size_bytes=file_size_bytes,
                    file_sha256=file_sha256,
                    pixel_sha256=pixel_sha256,
                )
            )
        )

    df = pd.DataFrame.from_records(records)
    df["source_id_group_size"] = df.groupby("source_id")["relative_path"].transform("count")
    df["duplicate_file_group_size"] = df.groupby("file_sha256")["relative_path"].transform("count")
    df["duplicate_pixel_group_size"] = df.groupby("pixel_sha256")["relative_path"].transform(
        "count"
    )
    return df


def write_inventory(df: pd.DataFrame, out_path: Path) -> Path:
    """Write the inventory DataFrame to CSV and return the resolved output path."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset inventory generation."""
    parser = argparse.ArgumentParser(
        description="Discover dataset images, extract source IDs, compute hashes, and write CSV."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Repository or dataset root directory to scan (default: current directory).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/manifests/inventory.csv"),
        help="Output CSV path (default: results/manifests/inventory.csv).",
    )
    parser.add_argument(
        "--subdirs",
        nargs="+",
        default=None,
        help="Optional list of subdirectories under --data-dir to scan (e.g. train valid test).",
    )
    parser.add_argument(
        "--exclude-unlabeled",
        action="store_true",
        help="Exclude images inside 'Unlabeled' folders from the inventory.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m egg_tracker.inventory`."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    df = build_inventory(
        data_dir=args.data_dir,
        include_subdirs=args.subdirs,
        exclude_unlabeled=args.exclude_unlabeled,
    )
    written = write_inventory(df, args.out)

    unlabeled_count = int(df["is_unlabeled"].sum())
    dup_file_groups = int((df.groupby("file_sha256").size() > 1).sum())
    dup_pixel_groups = int((df.groupby("pixel_sha256").size() > 1).sum())
    multi_source_groups = int((df.groupby("source_id").size() > 1).sum())

    logger.info("Wrote inventory for %d images to %s", len(df), written.as_posix())
    logger.info(
        "Unique source_ids: %d | Multi-image source groups: %d | Unlabeled images: %d",
        df["source_id"].nunique(),
        multi_source_groups,
        unlabeled_count,
    )
    logger.info(
        "Exact duplicate file-hash groups: %d | Exact duplicate pixel-hash groups: %d",
        dup_file_groups,
        dup_pixel_groups,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
