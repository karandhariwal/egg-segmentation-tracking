# Phase 2 Quality Control & Benchmark-Eligibility Summary

> **Reference-Mask Policy:** Pretrained SAM masks are *pretrained-model reference masks*, not human pixel-level ground truth. Ambiguous (`review_only`) and failed (`excluded`) pretrained masks cannot be treated as equally reliable reference masks. Masks for all 106 segmented images (plus 2 failure records across all 108 labeled images) are preserved, and downstream metric reporting separates primary, secondary, and optional full-cohort analyses.

## Phase 2 QA Summary Table (Counts by Split and Eligibility Category)

| Eligibility Category / Benchmark Cohort | Definition | Development | Evaluation | Total |
| :--- | :--- | ---: | ---: | ---: |
| `primary_evaluation_eligible` | Clean automatic SAM masks only (`status == selected`) | 63 | 17 | 80 |
| `secondary_evaluation_eligible` (prompt-guided delta) | Documented prompt-guided mask (`not_damaged_117` only) | 1 | 0 | 1 |
| `review_only` | Ambiguous automatic SAM masks (excluded from primary/secondary) | 20 | 5 | 25 |
| `excluded` | Failed SAM images with no valid mask output | 2 | 0 | 2 |
| **All labeled images (partition sum)** | **Complete Phase 1 split manifest** | **86** | **22** | **108** |
| **Cumulative `secondary_evaluation_eligible` cohort** | Clean automatic + documented prompt-guided mask | **64** | **17** | **81** |
| **Preserved valid masks (`has_valid_mask`)** | Primary + prompt-guided + `review_only` (optional full analysis) | **84** | **22** | **106** |
