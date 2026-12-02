# Phase 6 Submission Checklist

## Automated & Verified Repository Checks

- [x] **Frozen configs untouched:** `configs/final_classical.yaml` (`850338f2f40ee6c4721bd4d1747e9070f22c026657018367fa15e448dce2c2db`) and `configs/tracking.yaml` (`da65363c40812ff3210b951b5579207de9d85eec6560d2f93cda2c6e7008c70e`) unchanged.
- [x] **Split leakage check:** `python -m egg_tracker.split --verify-only results/manifests/split.csv` (`108` labeled images, `86` dev / `22` eval, `0` overlapping source IDs/hashes/groups).
- [x] **Phase 2 QA manifest & disclaimer:** Pretrained SAM `vit_b` masks explicitly labeled as model-generated reference masks (not human ground truth); `1` documented override (`not_damaged_117`) in `configs/reference_sam_overrides.yaml`.
- [x] **Phase 3–4 classical experiments & held-out evaluation:** Complete development log (`results/experiments/experiment_log.csv`) and locked held-out evaluation (`results/evaluation/evaluation_summary.json`, `phase4_evaluation_report.md`).
- [x] **Phase 5B–5C video tracking deliverable:** Final `1440`-frame annotated video (`results/tracking/tracked_eggs.mp4`, SHA-256 `db92fa638c017ab1ff2e1c4790726f2f823a70339155fab71a425f66a584f464`), matching CSV/JSON/summary/provenance, baseline preserved in `results/tracking_baseline_v1/`.
- [x] **Report deliverables:** `reports/final_project_report.md` and `reports/final_project_report.pdf` created and every PDF page visually inspected.
- [x] **Gitignore hygiene:** Checkpoints (`checkpoints/`, `*.pth`), raw/rendered videos (`data/video/`, `*.mp4`), temporary scratch (`tmp/`), and large generated results (`results/*` except `results/manifests/*.csv` and `*.json`) are ignored; source, configs, tests, docs, and final reports/PDF remain trackable.
- [x] **Linter & tests:** `ruff check src tests` clean; `pytest` passes (`52 passed`).

## Remaining Manual Submission Steps

- [ ] **Upload final tracking video to Google Drive:** Upload `results/tracking/tracked_eggs.mp4` (`16.18 MB`, SHA-256 `db92fa638c017ab1ff2e1c4790726f2f823a70339155fab71a425f66a584f464`) and set link sharing to *"Anyone with the link — Viewer"*.
- [ ] **Insert public Google Drive URL:** Replace `<PASTE_PUBLIC_GOOGLE_DRIVE_LINK_HERE>` in `reports/final_project_report.md`, `README.md`, and `scripts/build_final_report_pdf.py` (then re-run `python scripts/build_final_report_pdf.py` to refresh `reports/final_project_report.pdf`).
- [ ] **Git commit & push:** Review `git status` to verify no binaries/videos/checkpoints are staged, then commit and push the submission branch/repository.
- [ ] **Fresh-environment smoke test (optional final verification):** Confirm `pip install -e ".[dev]"` and `pytest` pass in a clean virtual environment before submitting.
