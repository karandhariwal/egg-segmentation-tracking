# Egg Segmentation and Video Tracking

A reproducible computer-vision project for egg segmentation (pretrained SAM reference masks + classical OpenCV pipeline), held-out evaluation, and multi-object video tracking.

> **Current Status:** **Phases 0–6 implemented.** All still-image segmentation experiments, held-out evaluation (`configs/final_classical.yaml`), multi-egg video tracking (`configs/tracking.yaml`, `T3_reid_m5_d45_c70`), and final technical documentation are complete.

## Final Reports & Video Deliverable

- **Final Technical Report (Markdown):** [reports/final_project_report.md](reports/final_project_report.md)
- **Final Technical Report (PDF):** [reports/final_project_report.pdf](reports/final_project_report.pdf)
- **PDF Builder Script:** [scripts/build_final_report_pdf.py](scripts/build_final_report_pdf.py)
- **Submission Checklist:** [reports/submission_checklist.md](reports/submission_checklist.md)
- **Public Annotated Tracking Video (Google Drive):** [Watch `tracked_eggs.mp4` on Google Drive](https://drive.google.com/file/d/1ppEaaiKYMliBlsEeS97qJZdXisrJxgpP/view?usp=drive_link) (`results/tracking/tracked_eggs.mp4`, `10,903,901` bytes, H.264/`avc1`, SHA-256 `c9ebc033f679a6231229b771dd6d8a5e09377a8b507c4349509f58da1cf6ff13`)

## Dataset Notes

- The supplied Roboflow export under `train/`, `valid/`, and `test/` contains **110 JPEG images** organized by class folder (`train/egg`, `valid/egg`, `test/egg`, and `train/Unlabeled`).
- **No human pixel-level ground-truth masks are supplied.** In later phases, pretrained SAM masks serve only as *pretrained-model reference masks*, not human ground truth.
- Rather than relying on the original `train`/`valid`/`test` folders directly, Phase 1 creates a deterministic **80:20 `development` / `evaluation` split** grouped by source image identity (the filename prefix before `.rf.`) and image content hashes so augmented or duplicate variants cannot leak across splits.

## Repository Layout

```text
.
├── configs/                 # Pipeline and experiment configuration files
│   ├── experiments.yaml     # Phase 3 development-only classical experiment config
│   ├── final_classical.yaml # Phase 4 locked classical configuration (immutable)
│   ├── reference_sam.yaml   # Phase 2 SAM reference-mask configuration
│   ├── reference_sam_overrides.yaml # Documented point-prompt override (not_damaged_117)
│   └── tracking.yaml        # Phase 5 tracking-mode config (reuses final_classical preprocessing)
├── docs/                    # Project QA notes and summaries
├── reports/                 # Final Markdown/PDF reports, evaluation summary, and checklist
│   ├── final_project_report.md
│   ├── final_project_report.pdf
│   ├── phase4_evaluation_report.md
│   ├── report_template.md
│   └── submission_checklist.md
├── results/                 # Generated outputs (gitignored except manifests/*.csv, *.json)
│   ├── manifests/           # Inventory, split, and benchmark-eligibility manifests (tracked)
│   ├── reference_masks_full/ # Phase 2 SAM reference masks (NOT ground truth; gitignored)
│   ├── experiments/         # Phase 3 classical segmentation trial outputs & logs (gitignored)
│   ├── evaluation/          # Phase 4 held-out evaluation outputs, plots & grids (gitignored)
│   ├── tracking/            # Final T3 tracked_eggs.mp4, CSV/JSON, provenance, contact sheets (gitignored)
│   ├── tracking_baseline_v1/ # Preserved Phase 5B baseline tracking run (gitignored)
│   └── tracking_refinement/ # Phase 5C detection cache & sweep logs (gitignored)
├── scripts/                 # Helper scripts (PDF builder)
│   └── build_final_report_pdf.py
├── src/
│   └── egg_tracker/         # Python package (CLIs & core modules)
│       ├── __init__.py
│       ├── benchmark_eligibility.py # Phase 2 QA eligibility manifest & summary
│       ├── classical.py     # Phase 3/5 classical OpenCV segmentation & multi-instance extractor
│       ├── evaluate.py      # Phase 4 held-out evaluation CLI
│       ├── experiments.py   # Phase 3 development-only experiment runner & logger
│       ├── inventory.py     # Dataset discovery, hashing, and CSV inventory
│       ├── metrics.py       # Binary mask IoU/Dice/precision/recall & tiered tables
│       ├── reference_masks.py # Phase 2 SAM pretrained reference-mask generator
│       ├── split.py         # Leakage-safe grouped 80:20 split + verifier
│       ├── track_video.py   # Phase 5 multi-egg video tracking CLI & MP4/CSV/JSON exporter
│       └── tracker.py       # Phase 5 Hungarian multi-object tracker with IoU & occlusion handling
├── tests/                   # Unit tests (synthetic fixtures, offline-safe)
├── train/                   # Supplied dataset (read-only)
├── valid/                   # Supplied dataset (read-only)
├── test/                    # Supplied dataset (read-only)
├── .gitignore
├── BUILD_PLAN.md
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Windows PowerShell Setup

Use Python 3.10+ in a virtual environment:

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install the project with dev/test dependencies
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Optional SAM dependencies (for Phase 2 only; do not download weights without confirming first):

```powershell
pip install -e ".[sam]"
```

If running directly against an already-populated Python environment without installing editable metadata, ensure `src` is on `PYTHONPATH` (or run `pytest`, which is configured via `pyproject.toml` `pythonpath = ["src"]`):

```powershell
$env:PYTHONPATH = "src"
```

## Phase 0 & Phase 1 Commands (Windows PowerShell)

1. **Generate the dataset inventory CSV:**

```powershell
python -m egg_tracker.inventory --data-dir . --out results/manifests/inventory.csv
```

2. **Create the deterministic 80:20 leakage-safe split and verify zero leakage:**

```powershell
python -m egg_tracker.split --inventory results/manifests/inventory.csv --seed 42 --dev-ratio 0.8 --out results/manifests/split.csv
```

By default, images in `Unlabeled` folders are excluded from the labeled `development`/`evaluation` split (pass `--include-unlabeled` to include them). Both `source_id` (prefix before `.rf.`) and exact file/pixel SHA-256 hashes are used to merge potential duplicates before splitting, and an explicit leakage check fails if any `source_id` or hash appears in both splits.

3. **Verify an existing split manifest for leakage:**

```powershell
python -m egg_tracker.split --verify-only results/manifests/split.csv
```

4. **Run the unit test suite and linter:**

```powershell
ruff check src tests
pytest
```

## Phase 2 Commands: Pretrained-Model Reference Masks (Windows PowerShell)

> **Important:** Phase 2 outputs are **pretrained-model reference masks** generated by Meta's Segment Anything Model (SAM), **not human pixel-level ground truth**.

1. **Install Phase 2 dependencies (OpenCV, scikit-image, PyTorch, torchvision, and `segment-anything`):**

```powershell
pip install -e ".[dev,sam]"
```

2. **Download the official SAM ViT-B checkpoint (`sam_vit_b_01ec64.pth`, ~358 MiB / ~375 MB) into `checkpoints/` (gitignored):**

```powershell
New-Item -ItemType Directory -Force -Path checkpoints | Out-Null
Invoke-WebRequest `
  -Uri "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth" `
  -OutFile "checkpoints/sam_vit_b_01ec64.pth"
```

3. **Run a 5-image development smoke test first (does not overwrite the full run directory):**

```powershell
python -m egg_tracker.reference_masks `
  --config configs/reference_sam.yaml `
  --splits development `
  --limit 5 `
  --sample-seed 42 `
  --output-dir results/reference_masks_smoke
```

4. **Run Phase 2 across all 108 labeled images in `results/manifests/split.csv`:**

```powershell
python -m egg_tracker.reference_masks --config configs/reference_sam.yaml
```

5. **Inspect Phase 2 outputs (overlays, contact sheet, ambiguity review sheets, metadata, and run summaries):**

```powershell
Get-Content results/reference_masks/summary.json
Import-Csv results/reference_masks/summary.csv | Select-Object relative_path, split, status, automatic_status, override_applied, score_margin, total_score, failure_reason | Format-Table -AutoSize
Get-ChildItem results/reference_masks/masks -Recurse -File | Measure-Object
```

Ambiguous / requires-review images (close candidate score margins or multiple plausible oval candidates) automatically generate ranked candidate sheets under `results/<run>/review/` and can be resolved using reviewed positive/negative point-prompt guidance in `configs/reference_sam_overrides.yaml` (preserving both the automatic result and guided result in metadata; pass `--no-overrides` to run purely automatic inference). Only the single documented override for `not_damaged_117` is used.

### Phase 2 Quality Control & Benchmark-Eligibility Policy

All Phase 2 artifacts across the **108 labeled images** (`106` valid binary masks plus `2` failure records) are preserved under `results/reference_masks_full/`. However, **ambiguous and failed pretrained masks cannot be treated as equally reliable reference masks**:

- **`primary_evaluation_eligible`** (`status == "selected"`): Clean automatic SAM reference masks only (`63` development, `17` evaluation, `80` total). These passed all geometric admissibility checks and ambiguity margin checks without human prompt guidance.
- **`secondary_evaluation_eligible`** (`status in {"selected", "selected_with_override"}`): Clean automatic masks **plus** the single documented prompt-guided mask (`train/egg/not_damaged_117_jpg...` in development; `64` development, `17` evaluation, `81` total).
- **`review_only`** (`status == "ambiguous"`): Ambiguous automatic SAM masks (`20` development, `5` evaluation, `25` total) where multiple oval candidates competed closely or winning geometry confidence was `< 0.80`. Their masks are preserved for inspection and optional supplementary analysis, but excluded from primary and secondary benchmarks.
- **`excluded`** (`status == "failed"`): Failed images with no valid reference mask output (`2` development, `0` evaluation, `2` total).

Generate and verify the benchmark-eligibility manifest and QA summary table:

```powershell
python -m egg_tracker.benchmark_eligibility --summary-csv results/reference_masks_full/summary.csv
```

Outputs:
- `results/manifests/benchmark_eligibility.csv`
- `results/manifests/benchmark_eligibility_summary.json`
- `docs/phase2_qa_summary.md`

| Eligibility Category / Benchmark Cohort | Definition | Development | Evaluation | Total |
| :--- | :--- | ---: | ---: | ---: |
| `primary_evaluation_eligible` | Clean automatic SAM masks only (`status == selected`) | 63 | 17 | 80 |
| `secondary_evaluation_eligible` (prompt-guided delta) | Documented prompt-guided mask (`not_damaged_117` only) | 1 | 0 | 1 |
| `review_only` | Ambiguous automatic SAM masks (excluded from primary/secondary) | 20 | 5 | 25 |
| `excluded` | Failed SAM images with no valid mask output | 2 | 0 | 2 |
| **All labeled images (partition sum)** | **Complete Phase 1 split manifest** | **86** | **22** | **108** |
| **Cumulative `secondary_evaluation_eligible` cohort** | Clean automatic + documented prompt-guided mask | **64** | **17** | **81** |
| **Preserved valid masks (`has_valid_mask`)** | Primary + prompt-guided + `review_only` (optional full analysis) | **84** | **22** | **106** |

Downstream metric reporting (Phase 3 development tuning and Phase 4 held-out evaluation) always separates:
1. A **primary metric table** using only `primary_evaluation_eligible` clean automatic references;
2. A **secondary metric table** (`secondary_evaluation_eligible`) including the one documented prompt-guided reference;
3. A clearly labeled **optional / full-cohort supplementary analysis** including `review_only` ambiguous masks.

## Phase 3 Commands: Classical OpenCV Segmentation Experiments (Windows PowerShell)

> **Strict Split Rule:** Phase 3 tuning and experiment runs evaluate **exclusively** on the `development` split (`primary_evaluation_eligible` as the primary tuning target; `evaluation` images are never accessed).

1. **Run the Phase 3 baseline experiment (`exp01_baseline_gray_otsu`):**

```powershell
python -m egg_tracker.experiments --config configs/experiments.yaml --experiment exp01_baseline_gray_otsu
```

2. **Inspect Phase 3 development outputs and experiment log:**

```powershell
Get-Content results/experiments/exp01_baseline_gray_otsu/summary.md
Get-Content results/experiments/experiment_log.md
```

3. **Run the classical OpenCV pipeline directly on an image or folder:**

```powershell
python -m egg_tracker.classical --config results/experiments/exp01_baseline_gray_otsu/config_used.yaml --input path/to/image.jpg --output-dir results/classical_preview
```

## Phase 4 & Phase 5 Commands: Held-Out Evaluation & Video Tracking (Windows PowerShell)

1. **Run the locked held-out evaluation (`configs/final_classical.yaml`, `evaluation` split):**

```powershell
python -m egg_tracker.evaluate --config configs/final_classical.yaml --split evaluation
```

2. **Place your local input MP4 under `data/video/` (gitignored):**

```powershell
New-Item -ItemType Directory -Force -Path data/video | Out-Null
# Copy or move your downloaded assignment MP4 to: data/video/input.mp4
```

3. **Run the multi-egg video tracking pipeline (`configs/tracking.yaml`, `T3_reid_m5_d45_c70`):**

```powershell
python -m egg_tracker.track_video `
  --input data/video/input.mp4 `
  --output results/tracking/tracked_eggs.mp4 `
  --config configs/tracking.yaml
```

4. **Inspect generated tracking outputs:**

```powershell
Get-Content results/tracking/tracked_eggs_summary.json
Import-Csv results/tracking/tracked_eggs_tracks.csv | Select-Object -First 20 | Format-Table -AutoSize
```

Generated artifacts alongside `--output`:
- `results/tracking/tracked_eggs.mp4` — Annotated MP4 with semi-transparent per-ID masks, contours, bounding boxes, centroids, frame counter, and persistent IDs (`1440` frames, `5` unique confirmed IDs, `3` dormant reactivations, `0` false positives, `0` observed ID switches).
- `results/tracking/tracked_eggs_tracks.csv` — Per-frame table (`frame_index`, `timestamp_sec`, `track_id`, `detection_status`, `confirmed`, `centroid_x`, `centroid_y`, `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`, `area_px`, `matching_cost`, `iou`, `centroid_distance_px`, `missed_frames`, `track_age`, `hit_count`).
- `results/tracking/tracked_eggs_tracks.json` — Structured JSON mirror with run metadata and per-frame records.
- `results/tracking/tracked_eggs_summary.json` — Aggregate counts, video properties, and resolved config snapshot.
- `results/tracking/tracked_eggs_run_provenance.json` & `tracked_eggs_run_metadata.json` — Input/output SHA-256 hashes, dependency versions, and runtime provenance.

## Phase 6 Commands: Rebuild Final PDF Report (Windows PowerShell)

```powershell
# Requires reportlab (`pip install reportlab` if not already in the environment)
python scripts/build_final_report_pdf.py --output reports/final_project_report.pdf
```
