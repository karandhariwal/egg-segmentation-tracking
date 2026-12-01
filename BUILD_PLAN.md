# Egg Segmentation and Video Tracking - Build Plan

## What this project must demonstrate

Build a reproducible computer-vision project that:

1. uses a pretrained segmentation model to create egg masks;
2. builds a separate classical image-processing pipeline to segment eggs;
3. evaluates the classical masks against the pretrained masks; and
4. tracks each egg with a stable ID in a supplied video.

The emphasis is not only on a high score. The repository must make the experiments, decisions, limitations, and final result easy to reproduce and explain in an interview.

## Important dataset note

The current Roboflow export has 110 images and class-folder labels (`train/egg`, `valid/egg`, `test/egg`, plus `train/Unlabeled`). It does **not** contain pixel-level mask annotations. Therefore, Task 1's pretrained model masks are the reference masks used for this assignment's comparison; describe them accurately as *model-generated reference masks*, not human ground truth.

Do not blindly use the supplied `train`, `valid`, and `test` folders as the Task 2 development/evaluation design. Create a deterministic 80:20 development/evaluation manifest. Before splitting, group images by their source identity (the portion of the filename before `.rf.`) so augmentations or duplicates of a source image cannot appear on both sides.

## Copy-ready Antigravity prompt

Paste the following prompt into Antigravity from the repository root. Ask it to work phase by phase, review each generated file, and run the commands after every phase.

```text
Build a complete, interview-ready Python project in this repository named "egg-segmentation-tracking". It is a computer-vision intern assignment. Inspect the existing workspace first: it contains image data under train/, valid/, and test/, a PDF assignment brief, and dataset readmes. Do not delete or rename supplied data. Use Python 3.10+ and implement production-quality, readable code with type hints, docstrings, CLI commands, logging, deterministic seeds, and useful error messages.

Assignment requirements:
1. Task 1: use a pretrained segmentation model (SAM is preferred) to produce one binary egg mask for every usable dataset image. Save masks as PNGs and visualization overlays. Because no human pixel masks are supplied, label these clearly as "pretrained-model reference masks", not human ground truth. Preserve the chosen-object selection strategy in metadata (for example: point prompt at image centre plus candidate scoring by centrality, plausible area, and egg-like shape). Make the SAM checkpoint/model configurable; never download large weights without asking. Provide a documented fallback that uses a manually specified checkpoint path.
2. Task 2: construct a classical OpenCV pipeline with no learned segmentation model. Split all usable images deterministically into 80% development and 20% evaluation, grouping filename source IDs before splitting to prevent leakage (strip Roboflow `.rf.<hash>` suffixes). Tune only on the development set. The pipeline should be configurable and include appropriate steps such as colour-space conversion, thresholding, morphology, connected components/contours, candidate scoring, and optional watershed for touching eggs. Output exactly one binary mask per image (or report no detection).
3. Keep an experiment log with successful and unsuccessful trials. Each entry needs: hypothesis/change, parameters, development metrics, qualitative result, decision, and reason. Never invent scores: derive all metrics by running code.
4. Task 3: evaluate the classical prediction masks against the pretrained reference masks on the held-out evaluation split. Report per-image and aggregate IoU, Dice/F1, precision, recall, and detection success rate. Generate CSV/JSON metrics, a summary table, plots, and visual grids for best, median, and worst predictions. Explain likely failure modes without claiming unavailable evidence.
5. Task 4: implement video tracking for an input video supplied later. Segment each frame with the final classical pipeline, extract instances, and assign persistent IDs using a robust centroid/Kalman tracker with distance gating, missed-frame tolerance, and optional IoU matching. Render an annotated MP4 with mask overlays, bounding boxes, centroids, and IDs. If no video is present, the CLI must explain how to supply one rather than failing mysteriously.

Repository requirements:
- Create a clean structure: src/egg_tracker/, scripts/, configs/, reports/, results/ (gitignored), tests/, docs/.
- Add pyproject.toml or requirements.txt, .gitignore, README.md, and a Makefile or equivalent documented commands.
- Implement CLIs for: inventory/split, generate-reference-masks, run-classical-segmentation, run-experiments, evaluate, and track-video.
- Store split manifests, pipeline configs, model metadata, and run parameters under results/ so each run is traceable.
- Keep generated images, masks, model checkpoints, videos, and other large files out of Git; retain small example outputs only if useful.
- Add unit tests for filename grouping/splitting, mask metrics, and tracker ID matching. Use a small synthetic test fixture; tests must not require SAM weights or internet.
- Add a report template that includes: objective, dataset/split, Task 1 method, Task 2 experiment log, evaluation table/plots, qualitative errors, video tracking method/results, limitations, reproducibility, and AI-tools disclosure.
- Add an AI usage disclosure that says coding assistance was used for scaffolding/review, while the author verified outputs and can explain the algorithm. Do not claim results that were not generated.

Implementation rules:
- Work in phases. At the end of each phase, show changed files, run relevant tests/commands, and state what remains.
- Start with a short implementation plan based on the actual files you found, then create Phase 1 only. Wait for confirmation before attempting model downloads, large dataset copies, or video processing.
- Do not hard-code absolute paths. Use pathlib and repository-relative defaults.
- Prefer CPU-compatible defaults. Handle missing optional dependencies with actionable installation instructions.
- Generate a README that includes exact Windows PowerShell commands.
```

## Phase 0 - Repository and environment foundation

**Goal:** make the project runnable before implementing vision logic.

- Create the repository layout and an isolated Python environment.
- Add pinned or minimum dependency versions: `opencv-python`, `numpy`, `pandas`, `matplotlib`, `scikit-image`, `scipy`, `tqdm`, and testing tools. Add SAM dependencies separately as an optional extra.
- Add `.gitignore` entries for Python artifacts, virtual environments, downloaded checkpoints, `results/`, rendered videos, and raw external videos.
- Create a `README.md` with Windows PowerShell setup and the command sequence.
- Add a data-inventory command that records image path, dimensions, source ID, and image hash in a CSV.

**Done when:** a new machine can install dependencies and run `python -m ... inventory` successfully.

## Phase 1 - Leakage-safe data split

**Goal:** generate a fair, reproducible 4:1 split.

- Discover images recursively, excluding non-images and optionally excluding the `Unlabeled` folder unless it is needed for pretrained inference.
- Extract a source ID from each filename before `.rf.`. Also flag exact duplicate content via image/file hash.
- Use a fixed seed to assign source-ID groups, not individual files, to `development` (80%) or `evaluation` (20%).
- Save `results/manifests/split.csv` with path, source ID, hash, split, and generation timestamp/config.
- Write a leakage check that fails if source IDs or exact hashes occur in both splits.

**Done when:** the split manifest and leakage-check output are committed, with group counts and image counts documented.

## Phase 2 - Pretrained reference-mask pipeline (Task 1)

**Goal:** create consistent reference masks for all selected images.

- Add a configurable SAM adapter: checkpoint path, model variant, device, automatic/manual prompting mode, and output directory.
- Use candidate selection rather than assuming the first SAM mask is an egg. Rank masks by centre proximity (if the egg is normally centred), reasonable relative area, solidity, and ellipse-like shape. Save candidate scores in JSON.
- Export a binary PNG, transparent overlay, contour/bounding-box visualization, and metadata per image.
- Randomly inspect a representative sample and record obvious failure cases; never manually overwrite a mask without logging it.

**Done when:** every usable image has either a reference mask or an explicit failure record, and an overlay contact sheet exists.

## Phase 3 - Classical segmentation experiments (Task 2)

**Goal:** arrive at a defendable OpenCV baseline by tuning only on development images.

Start simple and make each trial reproducible:

1. grayscale or HSV/Lab colour channel + Otsu/adaptive threshold;
2. opening/closing to remove speckles and fill small holes;
3. connected components/contours with area, solidity, aspect ratio, and location filters;
4. improve threshold/colour-channel selection and morphological kernel size;
5. apply distance transform/watershed only if touching eggs materially hurt results.

For every trial, save a configuration file, development metrics, sample overlays, and an experiment-log row. Select the final configuration solely by development results plus justified qualitative inspection.

**Done when:** one `final_classical.yaml` configuration is selected and its reasoning is written in the experiment log.

## Phase 4 - Held-out evaluation and analysis (Task 3)

**Goal:** make an honest, visual comparison on data never used for tuning.

- Lock the selected classical configuration.
- Run it once on the evaluation split and compare each output with its pretrained reference mask.
- Calculate: IoU, Dice/F1, pixel precision, pixel recall, and a detection-success criterion such as IoU >= 0.5. Clearly document conventions for empty masks.
- Write raw per-image metrics to CSV and summary statistics (mean, median, standard deviation, percentiles) to JSON/Markdown.
- Generate metric distributions, a summary table, and grids of best/median/worst masks and overlays.
- Write a short failure analysis tied to observed examples: shadows, reflections, similar-coloured backgrounds, truncation, occlusion, and multi-egg/touching-egg ambiguity when applicable.

**Done when:** all evaluation artifacts can be regenerated with one command and the report contains no hand-entered metrics.

## Phase 5 - Video instance tracking (Task 4)

**Goal:** render a clear video in which each egg retains an identity across frames.

- Implement a video CLI that validates the input video and creates an output directory.
- Segment each frame using the final pipeline; keep separate contours/masks per detected egg.
- Compute centroid, bounding box, area, and optional mask IoU for every detection.
- Match detections to active tracks with gated Euclidean distance and the Hungarian assignment algorithm; retain tracks for a short `max_missed_frames` window to survive momentary occlusion.
- Render frame number, ID, centroid, bounding box, and semi-transparent coloured mask. Write a track-summary CSV.
- Inspect the finished MP4 for ID swaps, missed eggs, and label readability. Record limitations honestly.

**Done when:** a publicly shareable rendered MP4 exists, its Google Drive link is added to the final report, and the tracking run is reproducible from the documented command.

## Phase 6 - Submission polish

**Goal:** make the repository easy for a reviewer to run and discuss.

- Finalize the PDF report using the generated figures and tables.
- Include the public Google Drive tracking-video link in the report.
- Confirm README setup commands work in a fresh environment.
- Confirm the repository contains no checkpoints, raw video, secrets, or excessively large generated files.
- Add an explicit AI-tools disclosure and rehearse: why the split is leakage-safe, how the reference masks were generated, each classical step, metric definitions, and how tracker IDs are matched.

## Suggested final commands

```powershell
# Inventory and create the deterministic split
python -m egg_tracker.inventory --data-dir . --out results/manifests/inventory.csv
python -m egg_tracker.split --inventory results/manifests/inventory.csv --seed 42 --dev-ratio 0.8

# Task 1 (after providing a checkpoint path)
python -m egg_tracker.reference_masks --config configs/reference_sam.yaml

# Task 2 and Task 3
python -m egg_tracker.experiments --config configs/experiments.yaml
python -m egg_tracker.evaluate --config configs/final_classical.yaml --split evaluation

# Task 4 (after downloading/providing the allowed input video)
python -m egg_tracker.track_video --input data/video/input.mp4 --config configs/final_classical.yaml
```

The exact module names can change during implementation, but retain the same reproducible stages and do not report metrics until the commands have actually run.
