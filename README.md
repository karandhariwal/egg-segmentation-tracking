# Egg Segmentation and Video Tracking

A reproducible computer-vision project for egg segmentation (pretrained SAM reference masks + classical OpenCV pipeline), held-out evaluation, and multi-object video tracking.

> **Current implementation status:** **Phase 0** (project foundation & data inventory) and **Phase 1** (leakage-safe 80:20 development/evaluation split) are implemented and verified. Phases 2–6 (SAM reference masks, classical segmentation experiments, evaluation, video tracking, and final report) will be added in subsequent phases.

## Dataset Notes

- The supplied Roboflow export under `train/`, `valid/`, and `test/` contains **110 JPEG images** organized by class folder (`train/egg`, `valid/egg`, `test/egg`, and `train/Unlabeled`).
- **No human pixel-level ground-truth masks are supplied.** In later phases, pretrained SAM masks serve only as *pretrained-model reference masks*, not human ground truth.
- Rather than relying on the original `train`/`valid`/`test` folders directly, Phase 1 creates a deterministic **80:20 `development` / `evaluation` split** grouped by source image identity (the filename prefix before `.rf.`) and image content hashes so augmented or duplicate variants cannot leak across splits.

## Repository Layout

```text
.
├── configs/                 # Pipeline and split configuration files
├── docs/                    # Additional project notes and documentation
├── reports/                 # Report templates and final deliverables
├── results/                 # Generated outputs (gitignored except manifests)
│   └── manifests/           # Inventory and leakage-safe split manifests
├── scripts/                 # Helper scripts
├── src/
│   └── egg_tracker/         # Python package (CLIs & core modules)
│       ├── __init__.py
│       ├── inventory.py     # Dataset discovery, hashing, and CSV inventory
│       └── split.py         # Leakage-safe grouped 80:20 split + verifier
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

4. **Run the unit test suite:**

```powershell
pytest
```

## Planned Phases (Not Yet Implemented)

- **Phase 2:** Pretrained SAM reference mask generation (`egg_tracker.reference_masks`)
- **Phase 3:** Classical OpenCV segmentation experiments tuned on `development` only (`egg_tracker.experiments`)
- **Phase 4:** Held-out evaluation on `evaluation` (`egg_tracker.evaluate`)
- **Phase 5:** Video instance tracking with persistent IDs (`egg_tracker.track_video`)
- **Phase 6:** Final report and submission polish
