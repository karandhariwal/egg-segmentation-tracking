# Phase 4 Held-Out Evaluation Report (`evaluation` Split)

> **Reference-Mask Disclaimer:** Pretrained SAM masks are *model-generated reference masks*, **not human pixel-level ground truth**. All Phase 4 evaluation metrics compare the locked classical OpenCV pipeline (`exp04_revised_candidate_filtering`) against existing Phase 2 SAM reference masks without using any SAM masks during inference.

## 1. Locked Configuration & Final-Run Metadata

| Field | Value |
| :--- | :--- |
| Locked Config Path | `configs/final_classical.yaml` |
| Locked Config SHA-256 | `850338f2f40ee6c4721bd4d1747e9070f22c026657018367fa15e448dce2c2db` |
| Source Experiment ID | `exp04_revised_candidate_filtering` |
| Config Created / Locked At | `2026-12-02T19:01:25.752395+00:00` |
| Evaluation Executed At | `2026-12-02T19:05:07.035394+00:00` |
| Held-Out Split | `evaluation` (`22` images: `17` primary, `5` review_only, `0` excluded) |
| Inference Isolation | SAM reference masks were NOT loaded or accessed during Stage 1 classical inference; metrics were computed only in Stage 2 after all prediction PNGs were saved. |
| Reproducible Command | `python -m egg_tracker.evaluate --config configs/final_classical.yaml --split evaluation` |

**Locked Model-Selection Rule (Phase 3):**

- 1. Maximize mean IoU on the primary development cohort (63 clean automatic reference masks).
- 2. Break ties using detection-success rate at `IoU >= 0.50`.
- 3. Then use median IoU.
- 4. Prefer the simpler pipeline if results are effectively tied.
- 5. Do not choose a method based only on a few attractive visual examples.

**Source Development Metrics (`exp04_revised_candidate_filtering`, Primary Dev N=63`):** Mean IoU `0.5275`, Median IoU `0.6352`, Std IoU `0.3501`, Mean Dice `0.6063`, Det. Success (`IoU >= 0.50`) `0.6667` (`42/63`).

## 2. Held-Out Evaluation Metric Tables

### 2.1 Primary Evaluation (`primary_evaluation_eligible` — Clean Automatic References Only)

| Cohort | N | Detected | Mean IoU | Median IoU | Std IoU | Mean Dice/F1 | Mean Precision | Mean Recall | Det. Success (IoU >= 0.50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary (`primary_evaluation_eligible`) | 17 | 13/17 (0.7647) | 0.3708 | 0.1464 | 0.4109 | 0.4178 | 0.4546 | 0.4388 | 7/17 (0.4118) |

### 2.2 Secondary Evaluation (`secondary_evaluation_eligible`)

> **Explicit Equivalence Note:** Secondary evaluation is identical to primary evaluation on the held-out evaluation split because there are 0 prompt-guided evaluation masks (the single documented prompt-guided override `not_damaged_117` belongs to `development`).

| Cohort | N | Detected | Mean IoU | Median IoU | Std IoU | Mean Dice/F1 | Mean Precision | Mean Recall | Det. Success (IoU >= 0.50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Secondary (`secondary_evaluation_eligible`, identical to Primary) | 17 | 13/17 (0.7647) | 0.3708 | 0.1464 | 0.4109 | 0.4178 | 0.4546 | 0.4388 | 7/17 (0.4118) |

### 2.3 Optional Supplementary Full-Cohort Evaluation (All Valid References, Less Reliable)

> **Reliability Warning:** Includes `5` `review_only` ambiguous automatic SAM masks. These ambiguous masks are less reliable than clean `primary_evaluation_eligible` references; report this tier strictly as supplementary context.

| Cohort | N | Detected | Mean IoU | Median IoU | Std IoU | Mean Dice/F1 | Mean Precision | Mean Recall | Det. Success (IoU >= 0.50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Optional Full (`has_valid_mask`, includes `review_only`) | 22 | 18/22 (0.8182) | 0.4014 | 0.2775 | 0.4045 | 0.4543 | 0.5197 | 0.4618 | 10/22 (0.4545) |

## 3. Metric Distributions & Primary Failure Breakdown

| Cohort | Metric | Mean | Median | Std | P25 | P75 | P90 | Min | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary (N=17) | IoU | 0.3708 | 0.1464 | 0.4109 | 0.0000 | 0.8246 | 0.9064 | 0.0000 | 0.9892 |
| Primary (N=17) | Dice/F1 | 0.4178 | 0.2555 | 0.4400 | 0.0000 | 0.9039 | 0.9506 | 0.0000 | 0.9946 |
| Primary (N=17) | Precision | 0.4546 | 0.1476 | 0.4865 | 0.0000 | 0.9914 | 0.9965 | 0.0000 | 0.9990 |
| Primary (N=17) | Recall | 0.4388 | 0.4165 | 0.4481 | 0.0000 | 0.8813 | 0.9583 | 0.0000 | 0.9933 |
| Optional Full (N=22) | IoU | 0.4014 | 0.2775 | 0.4045 | 0.0000 | 0.8235 | 0.8790 | 0.0000 | 0.9892 |
| Optional Full (N=22) | Dice/F1 | 0.4543 | 0.4178 | 0.4336 | 0.0000 | 0.9032 | 0.9356 | 0.0000 | 0.9946 |
| Optional Full (N=22) | Precision | 0.5197 | 0.7798 | 0.4777 | 0.0000 | 0.9826 | 0.9957 | 0.0000 | 0.9990 |
| Optional Full (N=22) | Recall | 0.4618 | 0.5089 | 0.4375 | 0.0000 | 0.8783 | 0.9498 | 0.0000 | 0.9933 |

**IoU Histogram Bins:**

| IoU Bin | Primary (N=17) | Optional Full (N=22) |
| :--- | ---: | ---: |
| `[0.00, 0.25)` | 9 | 11 |
| `[0.25, 0.50)` | 1 | 1 |
| `[0.50, 0.75)` | 2 | 2 |
| `[0.75, 1.00]` | 5 | 8 |

**Outcome / Failure Category Counts:**

| Outcome Category | Primary Count | Full-Cohort Count | Definition |
| :--- | ---: | ---: | :--- |
| Success | 7 | 10 | `IoU >= 0.50` |
| Background-merge over-segmentation | 1 | 1 | `IoU < 0.50`, `recall >= 0.50`, `precision < 0.50` |
| Wrong region or fragment | 5 | 7 | `IoU < 0.50`, `recall < 0.50`, `has_prediction = True` |
| All candidates rejected (no detection) | 4 | 4 | `has_prediction = False`, regions rejected |
| No foreground regions (no detection) | 0 | 0 | `has_prediction = False`, empty foreground |

## 4. Per-Image Evaluation Results (`N = 22`)

| Source ID | Eligibility | Detected | IoU | Dice/F1 | Precision | Recall | Det. Success | Polarity / Failure Reason |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `not_damaged_34_jpg` | `primary_evaluation_eligible` | Yes | 0.9892 | 0.9946 | 0.9959 | 0.9933 | Yes | `bright` |
| `not_damaged_17_jpg` | `primary_evaluation_eligible` | Yes | 0.9451 | 0.9718 | 0.9974 | 0.9475 | Yes | `bright` |
| `not_damaged_2_jpg` | `primary_evaluation_eligible` | Yes | 0.8805 | 0.9365 | 0.9990 | 0.8813 | Yes | `bright` |
| `not_damaged_127_jpg` | `primary_evaluation_eligible` | Yes | 0.8653 | 0.9278 | 0.9947 | 0.8693 | Yes | `bright` |
| `not_damaged_110_jpg` | `review_only` | Yes | 0.8262 | 0.9048 | 0.9688 | 0.8488 | Yes | `bright` |
| `not_damaged_152_jpg` | `primary_evaluation_eligible` | Yes | 0.8246 | 0.9039 | 0.9914 | 0.8305 | Yes | `bright` |
| `not_damaged_129_jpg` | `review_only` | Yes | 0.8201 | 0.9012 | 0.9043 | 0.8981 | Yes | `bright` |
| `not_damaged_113_jpg` | `review_only` | Yes | 0.7565 | 0.8613 | 0.9003 | 0.8256 | Yes | `bright` |
| `not_damaged_104_jpg` | `primary_evaluation_eligible` | Yes | 0.6464 | 0.7852 | 0.6593 | 0.9706 | Yes | `bright` |
| `not_damaged_22_jpg` | `primary_evaluation_eligible` | Yes | 0.5967 | 0.7474 | 0.9872 | 0.6014 | Yes | `bright` |
| `not_damaged_4_jpg` | `primary_evaluation_eligible` | Yes | 0.4085 | 0.5801 | 0.9553 | 0.4165 | No | `bright` |
| `not_damaged_125_jpg` | `primary_evaluation_eligible` | Yes | 0.1464 | 0.2555 | 0.1476 | 0.9500 | No | `bright` |
| `not_damaged_132_jpg` | `review_only` | Yes | 0.1258 | 0.2235 | 0.9312 | 0.1270 | No | `bright` |
| `not_damaged_44_jpg` | `primary_evaluation_eligible` | Yes | 0.0000 | 0.0001 | 0.0005 | 0.0001 | No | `bright` |
| `not_damaged_103_jpg` | `review_only` | Yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `bright` |
| `not_damaged_161_jpg` | `primary_evaluation_eligible` | No | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `all_64_candidates_rejected (area_too_small:58, low_total_score:38, aspect_ratio_out_of_range:23, low_solidity:3, low_ellipse_iou:2)` |
| `not_damaged_112_jpg` | `primary_evaluation_eligible` | No | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `all_31_candidates_rejected (area_too_small:27, low_total_score:16, aspect_ratio_out_of_range:6, low_solidity:2)` |
| `not_damaged_116_jpg` | `primary_evaluation_eligible` | Yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `bright` |
| `not_damaged_42_jpg` | `primary_evaluation_eligible` | Yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `bright` |
| `not_damaged_62_jpg` | `primary_evaluation_eligible` | No | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `all_184_candidates_rejected (area_too_small:182, low_total_score:94, aspect_ratio_out_of_range:41, low_solidity:21, low_ellipse_iou:16)` |
| `not_damaged_126_jpg` | `primary_evaluation_eligible` | Yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `bright` |
| `not_damaged_6_jpg` | `primary_evaluation_eligible` | No | 0.0000 | 0.0000 | 0.0000 | 0.0000 | No | `all_83_candidates_rejected (area_too_small:80, low_total_score:49, aspect_ratio_out_of_range:20, low_solidity:8, low_ellipse_iou:8)` |

## 5. Failure Case Index & Observed Qualitative Error Analysis

### 5.1 Failure Grid Index

- **Best / Median / Worst Grid:** `results/evaluation/grids/best_median_worst_grid.png`
- **False-Positive / Background-Merge Grid:** `results/evaluation/grids/false_positive_grid.png` — `not_damaged_103_jpg` (`review_only`, IoU=0.000, P=0.000, R=0.000), `not_damaged_126_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000), `not_damaged_42_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000), `not_damaged_116_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000).
- **False-Negative / Partial-Mask Grid:** `results/evaluation/grids/false_negative_grid.png` — `not_damaged_126_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000), `not_damaged_103_jpg` (`review_only`, IoU=0.000, P=0.000, R=0.000), `not_damaged_42_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000), `not_damaged_116_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000).
- **No-Detection Grid:** `results/evaluation/grids/no_detection_grid.png` — `not_damaged_161_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000), `not_damaged_112_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000), `not_damaged_6_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000), `not_damaged_62_jpg` (`primary_evaluation_eligible`, IoU=0.000, P=0.000, R=0.000).

### 5.2 Observed Failure Modes (Grounded in Visual Overlays & Error Maps)

1. **White-on-White / Low-Contrast No-Detections (`4/17` primary):**
   - `not_damaged_112_jpg` (white egg on white printed plastic bag) and `not_damaged_6_jpg` (white egg on bright plaid/white cloth near top border) lack sufficient intensity/saturation separation in `hsv_v_low_sat`, leaving only fragmented or merged candidates that fail area/score filtering (`27` and `80` `area_too_small` rejections, respectively).
   - `not_damaged_62_jpg` (white egg nestled inside coiled white earphone cables on a patterned carpet) fragments into `184` components (`182` `area_too_small`) due to overlapping white cables and high-frequency carpet texture.
   - `not_damaged_161_jpg` (egg in palm against pale wall) fragments into `64` candidates (`58` `area_too_small`, `38` `low_total_score`) and yields no admissible egg mask.
2. **Egg-Colored Trays & Clutter False Positives (`3/17` primary wrong-region):**
   - `not_damaged_42_jpg` (`16,460` FP px) and `not_damaged_116_jpg` (`9,896` FP px) both depict white eggs inside white plastic egg-tray compartments with a divider bar. Because empty tray cavities share the same neutral brightness and oval-like contours, the candidate ranker selects a neighboring tray cavity instead of the egg.
   - `not_damaged_126_jpg` (`23,641` FP px, `51,430` FN px) shows a white egg in a bowl of white rice; the classical pipeline selects a bright rice cluster at the bottom-right rather than the egg.
3. **Backlighting & Fixed Bright Polarity (`not_damaged_44_jpg`, primary, IoU `0.00005`):**
   - The egg is strongly backlit and appears darker than the bright background gap below it. Because `threshold.polarity` is locked to `bright`, the pipeline selects a bright background region (`14,943` FP px) and misses the dark egg silhouette (`129,917` FN px).
4. **Background-Merge Over-Segmentation & Partial Fragments (`not_damaged_125_jpg`, `not_damaged_4_jpg`, `not_damaged_104_jpg`):**
   - `not_damaged_125_jpg` (IoU `0.1464`, `R=0.9500`, `P=0.1476`): Captures the egg (`95.0%` recall) but floods onto the adjacent white tissue-box surface (`78,550` FP px).
   - `not_damaged_4_jpg` (IoU `0.4085`, `P=0.9553`, `R=0.4165`): Captures the bright upper-right highlight cleanly (`95.5%` precision) but loses the shaded lower-left portion of the egg (`56,638` FN px).
   - `not_damaged_104_jpg` (IoU `0.6464`, `P=0.6593`, `R=0.9706`): Succeeds overall (`IoU >= 0.50`) while leaking onto a bright white tissue fold on the left (`16,572` FP px).
5. **`review_only` Reference-Ambiguity Cases (`2/5` ambiguous eval images):**
   - `not_damaged_103_jpg` (`IoU = 0.0000`): Multi-egg scene where the classical pipeline cleanly segments the top egg (`26,080` px), whereas SAM's `review_only` reference mask selected the middle egg (`25,595` px).
   - `not_damaged_132_jpg` (`IoU = 0.1258`, `P=0.9312`): Multi-egg scene where the classical pipeline segments an egg (`18,827` px), whereas SAM's `review_only` reference mask selected the large metal scale surface (`138,058` px).

### 5.3 Development-to-Evaluation Generalization Summary

On the primary cohort (`primary_evaluation_eligible`), held-out evaluation performance (`N=17`: Mean IoU `0.3708`, Median IoU `0.1464`, Det. Success `0.4118` / `7/17`) is lower than development (`N=63`: Mean IoU `0.5275`, Median IoU `0.6352`, Det. Success `0.6667` / `42/63`). Held-out images contain a higher concentration of white-on-white tray/bag/rice/earphone scenes (`not_damaged_42`, `116`, `112`, `126`, `62`, `6`) and a backlit silhouette (`not_damaged_44`) where intensity/achromaticity-only classical thresholding cannot separate egg from background without learned semantics. No tuning or re-runs were performed on evaluation.

## 6. Dependency Versions & Output Artifacts

- **Dependencies:** `python==3.13.14`, `platform==Windows-11-10.0.26300-SP0`, `egg-segmentation-tracking==not-installed`, `opencv-python==5.1.0.95`, `numpy==2.4.4`, `pandas==2.3.3`, `matplotlib==3.11.1`, `pillow==11.3.0`, `pyyaml==6.0.3`, `scikit-image==0.26.0`, `scipy==1.18.0`, `tqdm==4.67.1`
- **Artifacts:**
  - `final_run_metadata_json`: `results/evaluation/final_run_metadata.json`
  - `config_used_yaml`: `results/evaluation/config_used.yaml`
  - `per_image_metrics_csv`: `results/evaluation/per_image_metrics.csv`
  - `evaluation_summary_json`: `results/evaluation/evaluation_summary.json`
  - `phase4_report_md`: `results/evaluation/phase4_evaluation_report.md`
  - `metric_distributions_plot`: `results/evaluation/plots/metric_distributions.png`
  - `per_image_metrics_bar_plot`: `results/evaluation/plots/per_image_metrics_bar.png`
  - `best_median_worst_grid`: `results/evaluation/grids/best_median_worst_grid.png`
  - `false_positive_grid`: `results/evaluation/grids/false_positive_grid.png`
  - `false_negative_grid`: `results/evaluation/grids/false_negative_grid.png`
  - `no_detection_grid`: `results/evaluation/grids/no_detection_grid.png`
