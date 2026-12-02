"""Offline unit tests for SAM reference-mask scoring, selection, config, and outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from egg_tracker.reference_masks import (
    REFERENCE_MASK_LABEL,
    REFERENCE_MASK_OVERRIDE_LABEL,
    AmbiguityConfig,
    ConfigValidationError,
    MetaSamBackend,
    OutputConfig,
    PromptStrategyConfig,
    RawCandidate,
    ReferenceMaskConfig,
    SelectionConfig,
    assess_ambiguity,
    build_output_paths,
    deduplicate_candidates,
    evaluate_candidate,
    load_config,
    load_labeled_manifest,
    load_prompt_overrides,
    run_reference_mask_pipeline,
    select_best_candidate,
    validate_config,
)


def _ellipse_mask(
    shape: tuple[int, int],
    center_xy: tuple[int, int],
    axes_ab: tuple[int, int],
    angle_deg: float = 0.0,
) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(
        canvas,
        center=center_xy,
        axes=axes_ab,
        angle=angle_deg,
        startAngle=0.0,
        endAngle=360.0,
        color=1,
        thickness=-1,
    )
    return canvas > 0


def test_default_yaml_config_loads_and_validates() -> None:
    cfg = load_config(Path("configs/reference_sam.yaml"))
    assert cfg.sam.model_type == "vit_b"
    assert cfg.sam.checkpoint_path == Path("checkpoints/sam_vit_b_01ec64.pth")
    assert cfg.input.manifest_path == Path("results/manifests/split.csv")
    assert cfg.input.splits == ("development", "evaluation")


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["sam"].__setitem__("model_type", "vit_huge_invalid"),
        lambda d: d["sam"].__setitem__("device", "tpu"),
        lambda d: d["prompt_strategy"].__setitem__("mode", "magic"),
        lambda d: d["prompt_strategy"].__setitem__("center_prompt_norm", [1.5, 0.5]),
        lambda d: d["selection"].__setitem__("min_area_fraction", 0.70),
        lambda d: d["selection"].__setitem__("min_solidity", 1.2),
        lambda d: d["selection"]["weights"].__setitem__("centrality", -0.1),
        lambda d: d["selection"].__setitem__(
            "weights",
            {
                "centrality": 0.0,
                "area_plausibility": 0.0,
                "solidity": 0.0,
                "ellipse_likeness": 0.0,
                "sam_confidence": 0.0,
            },
        ),
        lambda d: d["output"].__setitem__("masks_subdir", "../escape"),
    ],
)
def test_config_validation_rejects_invalid_values(tmp_path: Path, mutator: Any) -> None:
    import yaml

    raw = yaml.safe_load(Path("configs/reference_sam.yaml").read_text(encoding="utf-8"))
    mutator(raw)
    bad_cfg = tmp_path / "bad_ref.yaml"
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ConfigValidationError):
        load_config(bad_cfg)


def test_output_path_logic_avoids_collisions_and_blocks_traversal() -> None:
    out_cfg = OutputConfig(output_dir=Path("results/reference_masks"))
    p_train = build_output_paths("train/egg/sample_01.rf.aaa.jpg", out_cfg)
    p_valid = build_output_paths("valid/egg/sample_01.rf.aaa.jpg", out_cfg)

    assert p_train.mask_path != p_valid.mask_path
    assert p_train.overlay_path != p_valid.overlay_path
    assert p_train.metadata_path != p_valid.metadata_path
    assert p_train.mask_path == Path(
        "results/reference_masks/masks/train/egg/sample_01.rf.aaa.png"
    )
    assert p_train.overlay_path == Path(
        "results/reference_masks/overlays/train/egg/sample_01.rf.aaa_overlay.png"
    )
    assert p_train.metadata_path == Path(
        "results/reference_masks/metadata/train/egg/sample_01.rf.aaa.json"
    )

    with pytest.raises(ValueError, match="safe repository-relative"):
        build_output_paths("../outside/img.jpg", out_cfg)
    with pytest.raises(ValueError, match="safe repository-relative"):
        build_output_paths("/abs/img.jpg", out_cfg)


def test_candidate_scoring_and_selection_ignores_bad_first_mask() -> None:
    shape = (200, 200)
    selection = SelectionConfig()

    # Candidate 0 (SAM's first mask): full background rectangle touching all borders -> invalid.
    bg_mask = np.ones(shape, dtype=bool)
    # Candidate 1: tiny 3x3 speckle -> too small.
    tiny_mask = np.zeros(shape, dtype=bool)
    tiny_mask[100:103, 100:103] = True
    # Candidate 2: hollow/crescent L-shape -> low solidity / low ellipse IoU.
    l_mask = np.zeros(shape, dtype=bool)
    l_mask[30:170, 30:55] = True
    l_mask[145:170, 30:160] = True
    # Candidate 3: clean centered egg-like ellipse (~16% area, aspect ~1.43).
    egg_mask = _ellipse_mask(shape, center_xy=(100, 100), axes_ab=(50, 35), angle_deg=15.0)

    candidates = [
        RawCandidate(mask=bg_mask, sam_predicted_iou=0.98, source_prompt="point_0"),
        RawCandidate(mask=tiny_mask, sam_predicted_iou=0.95, source_prompt="point_0"),
        RawCandidate(mask=l_mask, sam_predicted_iou=0.92, source_prompt="automatic"),
        RawCandidate(mask=egg_mask, sam_predicted_iou=0.91, source_prompt="automatic"),
    ]

    selected_idx, evals, failure_reason = select_best_candidate(
        candidates=candidates,
        image_shape=shape,
        center_prompt_norm=(0.5, 0.5),
        selection=selection,
    )

    assert failure_reason is None
    assert selected_idx == 3
    assert not evals[0].valid
    assert "area_too_large" in evals[0].rejection_reasons
    assert "excessive_border_contact" in evals[0].rejection_reasons
    assert not evals[1].valid
    assert "area_too_small" in evals[1].rejection_reasons
    assert not evals[2].valid
    assert evals[3].valid
    assert evals[3].solidity >= 0.95
    assert evals[3].ellipse_iou >= 0.90
    assert 1.3 <= evals[3].aspect_ratio <= 1.55
    assert evals[3].prompt_contained is True


def test_candidate_selection_prefers_more_central_egg_when_two_eggs_present() -> None:
    shape = (200, 200)
    selection = SelectionConfig()

    off_center_egg = _ellipse_mask(shape, center_xy=(42, 42), axes_ab=(30, 22))
    central_egg = _ellipse_mask(shape, center_xy=(102, 98), axes_ab=(32, 24))

    candidates = [
        RawCandidate(mask=off_center_egg, sam_predicted_iou=0.93, source_prompt="automatic"),
        RawCandidate(mask=central_egg, sam_predicted_iou=0.92, source_prompt="automatic"),
    ]
    selected_idx, evals, failure_reason = select_best_candidate(
        candidates=candidates,
        image_shape=shape,
        center_prompt_norm=(0.5, 0.5),
        selection=selection,
    )

    assert failure_reason is None
    assert selected_idx == 1
    assert evals[1].centrality_score > evals[0].centrality_score


def test_select_best_candidate_reports_failure_when_all_rejected() -> None:
    shape = (100, 100)
    tiny = np.zeros(shape, dtype=bool)
    tiny[50:52, 50:52] = True
    ev_empty = evaluate_candidate(
        RawCandidate(mask=np.zeros(shape, dtype=bool), source_prompt="p0"),
        candidate_index=0,
        image_shape=shape,
        center_prompt_norm=(0.5, 0.5),
        selection=SelectionConfig(),
    )
    assert not ev_empty.valid
    assert ev_empty.rejection_reasons == ("empty_mask",)

    selected_idx, evals, failure_reason = select_best_candidate(
        candidates=[RawCandidate(mask=tiny, sam_predicted_iou=0.9, source_prompt="p0")],
        image_shape=shape,
        center_prompt_norm=(0.5, 0.5),
        selection=SelectionConfig(),
    )
    assert selected_idx is None
    assert len(evals) == 1
    assert failure_reason is not None
    assert "area_too_small" in failure_reason


def test_deduplicate_candidates_keeps_higher_sam_confidence() -> None:
    shape = (100, 100)
    egg_a = _ellipse_mask(shape, center_xy=(50, 50), axes_ab=(25, 18))
    egg_b = _ellipse_mask(shape, center_xy=(50, 50), axes_ab=(25, 18))
    deduped = deduplicate_candidates(
        [
            RawCandidate(mask=egg_a, sam_predicted_iou=0.75, source_prompt="point_0"),
            RawCandidate(mask=egg_b, sam_predicted_iou=0.94, source_prompt="automatic"),
        ],
        iou_threshold=0.90,
    )
    assert len(deduped) == 1
    assert deduped[0].sam_predicted_iou == pytest.approx(0.94)
    assert deduped[0].source_prompt == "automatic"


class _FakeSamBackend:
    """Offline fake SAM backend returning deterministic egg masks or failure masks."""

    def __init__(self, fail_filename_substr: str = "fail_case") -> None:
        self._fail_substr = fail_filename_substr

    @property
    def checkpoint_identifier(self) -> str:
        return "fake_sam_vit_b.pth (sha256:000000000000)"

    @property
    def resolved_device(self) -> str:
        return "cpu"

    def generate_candidates(
        self,
        image_rgb: np.ndarray,
        prompt_strategy: PromptStrategyConfig,
    ) -> tuple[list[RawCandidate], dict[str, Any]]:
        height, width = image_rgb.shape[:2]
        # Encode whether to emit a valid egg or only invalid masks via mean red intensity.
        mean_r = float(image_rgb[:, :, 0].mean())
        prompt_meta = {
            "mode": prompt_strategy.mode,
            "center_prompt_norm": list(prompt_strategy.center_prompt_norm),
            "center_prompt_px": [width * 0.5, height * 0.5],
            "predictor_points_px": [[width * 0.5, height * 0.5]],
            "used_automatic_generator": True,
        }
        if mean_r < 50.0:
            # Return only a full-frame mask so selection rejects it.
            return [
                RawCandidate(
                    mask=np.ones((height, width), dtype=bool),
                    sam_predicted_iou=0.91,
                    sam_stability_score=0.90,
                    source_prompt="point_0",
                )
            ], prompt_meta

        bad_first = np.ones((height, width), dtype=bool)
        good_egg = _ellipse_mask(
            (height, width),
            center_xy=(width // 2, height // 2),
            axes_ab=(width // 4, height // 5),
        )
        return [
            RawCandidate(
                mask=bad_first,
                sam_predicted_iou=0.95,
                sam_stability_score=0.92,
                source_prompt="point_0",
            ),
            RawCandidate(
                mask=good_egg,
                sam_predicted_iou=0.93,
                sam_stability_score=0.95,
                source_prompt="automatic_grid",
            ),
        ], prompt_meta

    def predict_with_points(
        self,
        image_rgb: np.ndarray,
        positive_points_norm: Any,
        negative_points_norm: Any,
        multimask_output: bool = True,
    ) -> tuple[list[RawCandidate], dict[str, Any]]:
        height, width = image_rgb.shape[:2]
        pos_pt = positive_points_norm[0]
        cx = int(round(pos_pt[0] * (width - 1)))
        cy = int(round(pos_pt[1] * (height - 1)))
        guided_egg = _ellipse_mask(
            (height, width),
            center_xy=(cx, cy),
            axes_ab=(width // 5, height // 6),
        )
        return [
            RawCandidate(
                mask=guided_egg,
                sam_predicted_iou=0.96,
                source_prompt="manual_override_m0",
            )
        ], {
            "positive_points_px": [[cx, cy]],
            "negative_points_px": [],
            "image_encoder_calls": 0,
        }


def test_single_encode_hybrid_matches_double_encode_and_halves_encoder_calls() -> None:
    shape = (120, 120)
    egg_mask = _ellipse_mask(shape, center_xy=(60, 60), axes_ab=(26, 19))
    other_mask = _ellipse_mask(shape, center_xy=(30, 30), axes_ab=(18, 14))

    class _CountingPredictor:
        def __init__(self) -> None:
            self.encode_calls = 0
            self.is_image_set = False
            self.features = None

        def set_image(self, image: np.ndarray, image_format: str = "RGB") -> None:
            self.encode_calls += 1
            self.is_image_set = True
            self.features = f"feat:{image.shape}"

        def reset_image(self) -> None:
            self.is_image_set = False
            self.features = None

        def predict(
            self,
            point_coords: np.ndarray,
            point_labels: np.ndarray,
            multimask_output: bool = True,
        ) -> tuple[np.ndarray, np.ndarray, None]:
            assert self.is_image_set
            return (np.stack([egg_mask]), np.array([0.92], dtype=np.float32), None)

    class _FakeAutoGenerator:
        def __init__(self) -> None:
            self.predictor = _CountingPredictor()

        def generate(self, image: np.ndarray) -> list[dict[str, Any]]:
            self.predictor.set_image(image)
            assert self.predictor.is_image_set
            res = [
                {
                    "segmentation": other_mask,
                    "predicted_iou": 0.90,
                    "stability_score": 0.91,
                    "point_coords": [[30.0, 30.0]],
                },
                {
                    "segmentation": egg_mask,
                    "predicted_iou": 0.94,
                    "stability_score": 0.95,
                    "point_coords": [[60.0, 60.0]],
                },
            ]
            self.predictor.reset_image()
            return res

    class _DummyTorch:
        @staticmethod
        def inference_mode():
            import contextlib

            return contextlib.nullcontext()

    image_rgb = np.zeros((120, 120, 3), dtype=np.uint8)
    image_rgb[40:80, 40:80] = 200

    # Construct backend without loading weights on disk.
    backend_single = MetaSamBackend.__new__(MetaSamBackend)
    backend_single._torch = _DummyTorch()
    backend_single._device = "cpu"
    backend_single._checkpoint_id = "synthetic"
    backend_single._auto_generator = _FakeAutoGenerator()
    backend_single._predictor = backend_single._auto_generator.predictor
    backend_single._encoded_digest = None

    cands_single, meta_single = backend_single.generate_candidates(
        image_rgb,
        PromptStrategyConfig(mode="hybrid", single_encode_hybrid=True),
    )

    backend_double = MetaSamBackend.__new__(MetaSamBackend)
    backend_double._torch = _DummyTorch()
    backend_double._device = "cpu"
    backend_double._checkpoint_id = "synthetic"
    backend_double._auto_generator = _FakeAutoGenerator()
    backend_double._predictor = backend_double._auto_generator.predictor
    backend_double._encoded_digest = None

    cands_double, meta_double = backend_double.generate_candidates(
        image_rgb,
        PromptStrategyConfig(mode="hybrid", single_encode_hybrid=False),
    )

    assert backend_single._auto_generator.predictor.encode_calls == 1
    assert meta_single["image_encoder_calls"] == 1
    assert backend_double._auto_generator.predictor.encode_calls == 2
    assert meta_double["image_encoder_calls"] == 2

    assert len(cands_single) == len(cands_double)
    for cs, cd in zip(cands_single, cands_double, strict=True):
        assert np.array_equal(cs.mask, cd.mask)
        assert cs.sam_predicted_iou == pytest.approx(cd.sam_predicted_iou)
        assert cs.source_prompt == cd.source_prompt


def test_ambiguity_assessment_flags_close_candidates_and_passes_clear_winner() -> None:
    shape = (200, 200)
    sel_cfg = SelectionConfig()
    amb_cfg = AmbiguityConfig(
        enabled=True,
        min_score_margin=0.08,
        competitive_score_delta=0.08,
        competitive_min_score=0.80,
        max_plausible_candidates=1,
        min_confident_score=0.80,
    )

    # Case 1: Two nearly equal plausible eggs -> ambiguous.
    egg_a = _ellipse_mask(shape, center_xy=(80, 80), axes_ab=(30, 22))
    egg_b = _ellipse_mask(shape, center_xy=(122, 118), axes_ab=(30, 22))
    cands_amb = [
        RawCandidate(mask=egg_a, sam_predicted_iou=0.92, source_prompt="auto"),
        RawCandidate(mask=egg_b, sam_predicted_iou=0.92, source_prompt="auto"),
    ]
    idx_amb, evals_amb, _ = select_best_candidate(cands_amb, shape, (0.5, 0.5), sel_cfg)
    amb = assess_ambiguity(cands_amb, evals_amb, idx_amb, amb_cfg)
    assert amb.is_ambiguous is True
    assert any("low_score_margin" in r for r in amb.reasons)
    assert any("multiple_plausible_candidates" in r for r in amb.reasons)

    # Case 2: Clear single central egg -> not ambiguous.
    central_egg = _ellipse_mask(shape, center_xy=(100, 100), axes_ab=(36, 26))
    weak_corner = _ellipse_mask(shape, center_xy=(35, 35), axes_ab=(24, 18))
    cands_clear = [
        RawCandidate(mask=central_egg, sam_predicted_iou=0.96, source_prompt="auto"),
        RawCandidate(mask=weak_corner, sam_predicted_iou=0.70, source_prompt="auto"),
    ]
    idx_clear, evals_clear, _ = select_best_candidate(cands_clear, shape, (0.5, 0.5), sel_cfg)
    clear = assess_ambiguity(cands_clear, evals_clear, idx_clear, amb_cfg)
    assert clear.is_ambiguous is False
    assert clear.reasons == ()


def test_overrides_yaml_validation_and_auditability(tmp_path: Path) -> None:
    import yaml

    data_root = tmp_path / "repo"
    (data_root / "train" / "egg").mkdir(parents=True)
    rel_img = "train/egg/ambig_01.rf.111.jpg"
    Image.new("RGB", (200, 200), color=(200, 190, 180)).save(data_root / rel_img, format="JPEG")

    manifest_path = data_root / "results" / "manifests" / "split.csv"
    manifest_path.parent.mkdir(parents=True)
    pd.DataFrame(
        [{"relative_path": rel_img, "split": "development", "source_id": "ambig_01"}]
    ).to_csv(manifest_path, index=False)

    overrides_path = data_root / "overrides.yaml"
    overrides_path.write_text(
        yaml.safe_dump(
            {
                "overrides": {
                    rel_img: {
                        "reason": "Select upper egg instead of lower decoy.",
                        "reviewer": "unit_test",
                        "positive_points_norm": [[0.5, 0.25]],
                        "negative_points_norm": [[0.5, 0.75]],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    loaded_ov = load_prompt_overrides(overrides_path)
    assert rel_img in loaded_ov

    # Invalid override (missing reason) must raise ConfigValidationError.
    bad_ov = tmp_path / "bad_overrides.yaml"
    bad_ov.write_text(
        yaml.safe_dump({"overrides": {rel_img: {"positive_points_norm": [[0.5, 0.5]]}}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError, match="reason"):
        load_prompt_overrides(bad_ov)

    class _AmbiguousFakeBackend(_FakeSamBackend):
        def generate_candidates(
            self, image_rgb: np.ndarray, prompt_strategy: PromptStrategyConfig
        ) -> tuple[list[RawCandidate], dict[str, Any]]:
            h, w = image_rgb.shape[:2]
            decoy = _ellipse_mask((h, w), center_xy=(100, 130), axes_ab=(30, 22))
            real = _ellipse_mask((h, w), center_xy=(100, 68), axes_ab=(30, 22))
            return [
                RawCandidate(mask=decoy, sam_predicted_iou=0.92, source_prompt="auto"),
                RawCandidate(mask=real, sam_predicted_iou=0.92, source_prompt="auto"),
            ], {
                "mode": prompt_strategy.mode,
                "center_prompt_norm": list(prompt_strategy.center_prompt_norm),
                "predictor_points_px": [[w * 0.5, h * 0.5]],
                "image_encoder_calls": 1,
            }

    out_dir = data_root / "results" / "ref"
    base_cfg = ReferenceMaskConfig()
    cfg = validate_config(
        ReferenceMaskConfig(
            sam=base_cfg.sam,
            seed=42,
            input=type(base_cfg.input)(
                manifest_path=manifest_path,
                data_root=data_root,
                splits=("development",),
                exclude_unlabeled=True,
            ),
            output=OutputConfig(
                output_dir=out_dir,
                contact_sheet_path=out_dir / "contact_sheet.png",
                summary_csv_path=out_dir / "summary.csv",
                summary_json_path=out_dir / "summary.json",
            ),
            prompt_strategy=PromptStrategyConfig(prompt_overrides_path=overrides_path),
            selection=base_cfg.selection,
        )
    )

    summary = run_reference_mask_pipeline(config=cfg, backend=_AmbiguousFakeBackend())
    assert summary["automatic_ambiguous_count"] == 1
    assert summary["selected_with_override_count"] == 1
    assert summary["ambiguous_count"] == 0
    assert summary["is_human_ground_truth"] is False

    meta_path = out_dir / "metadata" / "train" / "egg" / "ambig_01.rf.111.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["mask_type"] == REFERENCE_MASK_OVERRIDE_LABEL
    assert meta["is_human_ground_truth"] is False
    assert meta["automatic_status"] == "ambiguous"
    assert meta["status"] == "selected_with_override"
    assert meta["automatic_result"]["is_ambiguous"] is True
    assert meta["override_result"]["override_applied"] is True
    assert Path(meta["output_files"]["ambiguous_candidates_sheet_png"]).exists()


def test_pipeline_offline_end_to_end_creates_labeled_outputs(tmp_path: Path) -> None:
    data_root = tmp_path / "repo"
    (data_root / "train" / "egg").mkdir(parents=True)
    (data_root / "valid" / "egg").mkdir(parents=True)
    (data_root / "train" / "Unlabeled").mkdir(parents=True)

    img_paths = [
        ("train/egg/egg_01.rf.111.jpg", "development", False, (200, 190, 180)),
        ("valid/egg/egg_02.rf.222.jpg", "evaluation", False, (10, 10, 10)),
        ("train/Unlabeled/unlab.rf.333.jpg", "development", True, (200, 200, 200)),
    ]
    rows: list[dict[str, object]] = []
    for rel, split_name, is_unlab, color in img_paths:
        full = data_root / rel
        Image.new("RGB", (160, 160), color=color).save(full, format="JPEG")
        rows.append(
            {
                "relative_path": rel,
                "split": split_name,
                "source_id": Path(rel).stem.split(".rf.")[0],
                "is_unlabeled": is_unlab,
            }
        )

    manifest_path = data_root / "results" / "manifests" / "split.csv"
    manifest_path.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(manifest_path, index=False)

    out_dir = data_root / "results" / "reference_masks"
    cfg = validate_config(
        ReferenceMaskConfig()
    )
    cfg = ReferenceMaskConfig(
        sam=cfg.sam,
        seed=42,
        input=type(cfg.input)(
            manifest_path=manifest_path,
            data_root=data_root,
            splits=("development", "evaluation"),
            exclude_unlabeled=True,
        ),
        output=OutputConfig(
            output_dir=out_dir,
            contact_sheet_path=out_dir / "contact_sheet.png",
            summary_csv_path=out_dir / "summary.csv",
            summary_json_path=out_dir / "summary.json",
        ),
        prompt_strategy=cfg.prompt_strategy,
        selection=cfg.selection,
    )

    loaded_df = load_labeled_manifest(manifest_path, data_root)
    assert len(loaded_df) == 2

    summary = run_reference_mask_pipeline(config=cfg, backend=_FakeSamBackend())

    assert summary["mask_type"] == REFERENCE_MASK_LABEL
    assert summary["is_human_ground_truth"] is False
    assert summary["total_images"] == 2
    assert summary["selected_count"] == 1
    assert summary["failed_count"] == 1

    # Selected image has binary 0/255 mask + overlay + metadata.
    mask_png = out_dir / "masks" / "train" / "egg" / "egg_01.rf.111.png"
    assert mask_png.exists()
    mask_arr = np.asarray(Image.open(mask_png))
    assert set(np.unique(mask_arr).tolist()) == {0, 255}

    # Failed image has no mask PNG, but has overlay + metadata with failure_reason.
    failed_mask_png = out_dir / "masks" / "valid" / "egg" / "egg_02.rf.222.png"
    assert not failed_mask_png.exists()
    failed_meta_path = out_dir / "metadata" / "valid" / "egg" / "egg_02.rf.222.json"
    failed_meta = json.loads(failed_meta_path.read_text(encoding="utf-8"))
    assert failed_meta["is_human_ground_truth"] is False
    assert failed_meta["status"] == "failed"
    assert "area_too_large" in failed_meta["failure_reason"]

    assert (out_dir / "contact_sheet.png").exists()
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "summary.json").exists()
