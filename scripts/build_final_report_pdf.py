"""Build the polished Phase 6 PDF report (`reports/final_project_report.pdf`)."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#0F766E")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
LIGHT_BG = colors.HexColor("#F8FAFC")
ROW_ALT = colors.HexColor("#F1F5F9")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#D97706")
HIGHLIGHT_BG = colors.HexColor("#ECFDF5")

VIDEO_DRIVE_URL = (
    "https://drive.google.com/file/d/1ppEaaiKYMliBlsEeS97qJZdXisrJxgpP/view?usp=drive_link"
)
VIDEO_DRIVE_LINK_XML = (
    f'<link href="{xml_escape(VIDEO_DRIVE_URL)}" color="#0F766E">'
    f"<u>{xml_escape(VIDEO_DRIVE_URL)}</u></link>"
)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "TitleBanner": ParagraphStyle(
            "TitleBanner",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.white,
            spaceAfter=4,
        ),
        "SubtitleBanner": ParagraphStyle(
            "SubtitleBanner",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#E2E8F0"),
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=NAVY,
            spaceBefore=11,
            spaceAfter=4,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13.5,
            textColor=TEAL,
            spaceBefore=7,
            spaceAfter=3,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=12.5,
            textColor=SLATE,
            spaceAfter=4,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=12.0,
            leftIndent=12,
            firstLineIndent=-8,
            textColor=SLATE,
            spaceAfter=2.5,
        ),
        "Callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.8,
            textColor=colors.HexColor("#1E293B"),
        ),
        "TH": ParagraphStyle(
            "TH",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=10.0,
            textColor=colors.white,
        ),
        "TD": ParagraphStyle(
            "TD",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.6,
            leading=9.8,
            textColor=SLATE,
        ),
        "TDBold": ParagraphStyle(
            "TDBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.6,
            leading=9.8,
            textColor=NAVY,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.0,
            leading=10.5,
            textColor=MUTED,
            spaceBefore=2,
            spaceAfter=6,
        ),
        "Code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.2,
            leading=9.6,
            leftIndent=0,
            rightIndent=0,
            firstLineIndent=0,
            textColor=colors.HexColor("#0F172A"),
            backColor=LIGHT_BG,
        ),
    }


def _callout(
    text: str, st: dict[str, ParagraphStyle], width: float, *, warn: bool = False
) -> Table:
    bg = WARN_BG if warn else LIGHT_BG
    bdr = WARN_BORDER if warn else TEAL
    tbl = Table([[Paragraph(text, st["Callout"])]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, bdr),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    st: dict[str, ParagraphStyle],
    *,
    highlight_rows: set[int] | None = None,
) -> Table:
    data = [[Paragraph(h, st["TH"]) for h in headers]]
    for r_idx, row in enumerate(rows):
        style_key = "TDBold" if highlight_rows and r_idx in highlight_rows else "TD"
        data.append([Paragraph(cell, st[style_key]) for cell in row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for idx in range(1, len(data)):
        r_idx = idx - 1
        if highlight_rows and r_idx in highlight_rows:
            cmds.append(("BACKGROUND", (0, idx), (-1, idx), HIGHLIGHT_BG))
        elif idx % 2 == 0:
            cmds.append(("BACKGROUND", (0, idx), (-1, idx), ROW_ALT))
        else:
            cmds.append(("BACKGROUND", (0, idx), (-1, idx), colors.white))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _figure(
    img_path: Path,
    caption: str,
    max_width: float,
    max_height: float,
    st: dict[str, ParagraphStyle],
) -> KeepTogether:
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_width / float(iw), max_height / float(ih))
    w_pt = iw * scale
    h_pt = ih * scale
    img = Image(str(img_path), width=w_pt, height=h_pt)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(caption, st["Caption"])])


def _on_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, 0.48 * inch, letter[0] - doc.rightMargin, 0.48 * inch)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        doc.leftMargin,
        0.33 * inch,
        "Egg Segmentation & Multi-Object Video Tracking — Final Technical Report",
    )
    canvas.drawRightString(letter[0] - doc.rightMargin, 0.33 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.62 * inch,
        title="Egg Segmentation and Multi-Object Video Tracking — Final Technical Report",
        author="egg-segmentation-tracking",
    )
    W = doc.width
    st = _styles()
    story: list = []

    # Cover / Header Banner
    banner = Table(
        [
            [Paragraph("Egg Segmentation &amp; Multi-Object Video Tracking", st["TitleBanner"])],
            [
                Paragraph(
                    "Final Technical Report (Phases 0–6) &bull; Pretrained SAM Reference Masks, "
                    "Classical OpenCV Pipeline, Held-Out Evaluation, and Persistent Video Tracking",
                    st["SubtitleBanner"],
                )
            ],
        ],
        colWidths=[W],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("TOPPADDING", (0, 0), (-1, 0), 11),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 0),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 6))

    story.append(
        _callout(
            "<b>Important Reference-Mask Disclaimer:</b> No human pixel-level ground-truth masks were "
            "supplied with the Roboflow dataset. All Task 1 masks are <b>pretrained-model reference "
            "masks</b> generated by Meta SAM (<i>vit_b</i>), <b>not human ground truth</b>. Ambiguous "
            "(<i>review_only</i>) and failed (<i>excluded</i>) pretrained masks are strictly separated "
            "from primary and secondary benchmarks.",
            st,
            W,
            warn=True,
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        _styled_table(
            ["Project Artifact / Key Field", "Verified Value"],
            [
                [
                    "Report Date & Scope",
                    "2026-12-03 &bull; 110 still JPEGs (108 labeled) + 1440-frame local MP4",
                ],
                [
                    "Locked Classical Config (Task 2/3)",
                    "configs/final_classical.yaml (exp04_revised_candidate_filtering) &bull; "
                    "SHA-256: 850338f2...dce2c2db",
                ],
                [
                    "Final Video Tracking Config (Task 4)",
                    "configs/tracking.yaml (T3_reid_m5_d45_c70) &bull; SHA-256: da65363c...008c70e",
                ],
                [
                    "Annotated Tracking Video (Google Drive)",
                    f"{VIDEO_DRIVE_LINK_XML}<br/>(results/tracking/tracked_eggs.mp4 &bull; 10.40 MiB &bull; H.264/avc1 &bull; SHA-256: c9ebc033...1cf6ff13)",
                ],
                ["Quality Checks", "ruff check src tests: clean &bull; pytest: 52 passed"],
            ],
            [W * 0.34, W * 0.66],
            st,
        )
    )

    # Section 1
    story.append(Paragraph("1. Project Objective &amp; Assignment Scope", st["H1"]))
    story.append(
        Paragraph(
            "This project delivers a reproducible computer-vision pipeline covering four tasks: "
            "(1) generating pretrained-model reference masks via SAM <i>vit_b</i> with transparent "
            "candidate scoring and QA eligibility; (2) building an interpretable classical OpenCV "
            "segmentation pipeline (no learned segmentation models) tuned exclusively on the "
            "development split; (3) evaluating the locked classical pipeline once on the held-out "
            "evaluation split; and (4) tracking individual eggs across video frames with persistent IDs.",
            st["Body"],
        )
    )

    # Section 2
    story.append(Paragraph("2. Dataset &amp; Leakage-Safe 80:20 Split (Phases 0–1)", st["H1"]))
    for b in [
        "<b>Source Dataset:</b> 110 JPEG images (640&times;640 RGB) across <i>train/egg</i> (75), "
        "<i>valid/egg</i> (22), <i>test/egg</i> (11), and <i>train/Unlabeled</i> (2 unlabeled images "
        "excluded from labeled splits). Only class folders were provided—zero human pixel masks exist.",
        "<b>Leakage Prevention:</b> Images were grouped transitively by <i>source_id</i> (prefix "
        "before <i>.rf.</i>), file SHA-256, and decoded pixel SHA-256 before splitting deterministically "
        "(<i>seed=42</i>, <i>dev_ratio=0.8</i>) into <i>results/manifests/split.csv</i>.",
        "<b>Final Split &amp; Verification:</b> 108 labeled images across 108 unique groups &rarr; "
        "<b>86 development (79.63%)</b> and <b>22 evaluation (20.37%)</b>; leakage verifier passed "
        "with <b>0 overlapping source IDs, file hashes, pixel hashes, or group IDs</b>.",
    ]:
        story.append(Paragraph(f"&bull; {b}", st["Bullet"]))

    # Section 3
    story.append(
        Paragraph("3. Task 1: SAM ViT-B Reference Masks &amp; Quality Control (Phase 2)", st["H1"])
    )
    story.append(
        Paragraph(
            "Meta SAM <i>vit_b</i> (<i>checkpoints/sam_vit_b_01ec64.pth</i>, CPU, <i>seed=42</i>, "
            "6,835.23 s total across 108 images) ran in <i>single_encode_hybrid</i> mode (5 center/"
            "offset point prompts + automatic mask generator, IoU deduplication at 0.90). Candidates "
            "were filtered for egg geometry and ranked by centrality (0.25), area plausibility (0.20), "
            "solidity (0.25), ellipse likeness (0.20), and SAM confidence (0.10).",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Ambiguity Handling &amp; Single Override:</b> Automatic QA flagged 26 images with "
            "close candidate margins (&lt; 0.08), multiple competitive oval objects, or low winning "
            "scores (&lt; 0.80). Only one documented prompt-guided override "
            "(<i>train/egg/not_damaged_117_jpg.rf.d25ded9e...jpg</i> in <i>development</i>, recorded in "
            "<i>configs/reference_sam_overrides.yaml</i>) resolved an empty egg-tray cavity (0.8193) vs. "
            "partially occluded egg (0.8026) tie; both automatic and guided results are preserved.",
            st["Body"],
        )
    )
    story.append(PageBreak())
    story.append(Paragraph("3.3 Phase 2 Benchmark-Eligibility Summary", st["H2"]))
    story.append(
        _styled_table(
            ["Eligibility Category / Cohort", "Definition", "Dev", "Eval", "Total"],
            [
                [
                    "primary_evaluation_eligible",
                    "Clean automatic SAM masks only (status == selected)",
                    "63",
                    "17",
                    "80",
                ],
                [
                    "secondary_evaluation_eligible (delta)",
                    "Documented prompt-guided mask (not_damaged_117 only)",
                    "1",
                    "0",
                    "1",
                ],
                [
                    "review_only",
                    "Ambiguous automatic SAM masks (excluded from primary/secondary)",
                    "20",
                    "5",
                    "25",
                ],
                ["excluded", "Failed SAM images (not_damaged_10, not_damaged_124)", "2", "0", "2"],
                [
                    "All labeled images (partition sum)",
                    "Complete Phase 1 split manifest",
                    "86",
                    "22",
                    "108",
                ],
                [
                    "Cumulative secondary_evaluation_eligible",
                    "Clean automatic + documented prompt-guided mask",
                    "64",
                    "17",
                    "81",
                ],
                [
                    "Preserved valid masks (has_valid_mask)",
                    "Primary + prompt-guided + review_only",
                    "84",
                    "22",
                    "106",
                ],
            ],
            [W * 0.34, W * 0.45, W * 0.07, W * 0.07, W * 0.07],
            st,
            highlight_rows={0, 5},
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        _figure(
            Path("results/reference_masks_full/contact_sheet.png"),
            "Figure 1: Representative Phase 2 SAM ViT-B pretrained reference masks (selected, "
            "prompt-guided not_damaged_117, review_only ambiguous, and 2 failed cases; NOT human GT).",
            W,
            5.0 * inch,
            st,
        )
    )

    story.append(PageBreak())

    # Section 4
    story.append(
        Paragraph("4. Task 2: Classical OpenCV Pipeline &amp; Development Log (Phase 3)", st["H1"])
    )
    story.append(
        Paragraph(
            "<b>Selected Architecture (configs/final_classical.yaml):</b> Extracts <i>hsv_v_low_sat</i> "
            "(= V &bull; clip(1 &minus; 2S/255, 0, 1)) to suppress bright colored/skin backgrounds, "
            "applies CLAHE (clip=1.5, grid=8) + 5&times;5 Gaussian blur, thresholds with "
            "<i>adaptive_mean</i> (block=201, C=&minus;12.0, polarity=bright), cleans masks via "
            "5&times;5 open + 7&times;7 close + hole fill, and ranks connected components by centrality "
            "(0.35), area (0.20), solidity (0.20), and ellipse likeness (0.25). "
            "<b>Locked Selection Rule:</b> (1) maximize primary dev Mean IoU (N=63); (2) tie-break by "
            "Det. Success (IoU &ge; 0.50); (3) Median IoU; (4) prefer simpler pipeline; (5) no cherry-picking.",
            st["Body"],
        )
    )
    story.append(
        _styled_table(
            [
                "Experiment ID",
                "Key Change",
                "Mean IoU",
                "Med. IoU",
                "Mean Dice",
                "Det. Succ.",
                "Outcomes (S/Bg/Wr/Rej/NoFg)",
                "Decision",
            ],
            [
                [
                    "exp01_baseline_gray_otsu",
                    "gray, otsu, auto_border, clahe=False",
                    "0.2927",
                    "0.0000",
                    "0.3392",
                    "0.3333",
                    "21/8/4/30/0",
                    "baseline",
                ],
                [
                    "exp02_hsv_whiteness_otsu",
                    "hsv_v_low_sat + bright polarity",
                    "0.3419",
                    "0.2210",
                    "0.3954",
                    "0.3810",
                    "24/9/4/26/0",
                    "keep_interm.",
                ],
                [
                    "exp03_hsv_clahe_<br/>adaptive_mean",
                    "CLAHE(1.5,8) + adaptive_mean(201,-12)",
                    "0.4539",
                    "0.6100",
                    "0.5112",
                    "0.5556",
                    "35/0/11/17/0",
                    "keep_interm.",
                ],
                [
                    "exp04_revised_<br/>candidate_filtering",
                    "Relaxed sol>=0.55, ell>=0.40; scr>=0.50",
                    "0.5275",
                    "0.6352",
                    "0.6063",
                    "0.6667",
                    "42/3/10/8/0",
                    "locked final",
                ],
                [
                    "exp05_distance_transform_<br/>watershed",
                    "watershed.enabled=true (scratch diag.)",
                    "—",
                    "—",
                    "—",
                    "—",
                    "0 multi-egg scenes",
                    "not_run (over-split)",
                ],
            ],
            [W * 0.22, W * 0.20, W * 0.075, W * 0.075, W * 0.075, W * 0.075, W * 0.16, W * 0.12],
            st,
            highlight_rows={3},
        )
    )

    # Section 5
    story.append(
        Paragraph("5. Task 3: Held-Out Evaluation &amp; Failure Analysis (Phase 4)", st["H1"])
    )
    story.append(
        Paragraph(
            "Inference ran once on the 22 held-out evaluation images (7.517 s) with strict isolation "
            "from SAM reference masks. Empty-mask conventions: both empty &rarr; IoU/Dice=1.0; empty "
            "prediction vs. non-empty reference &rarr; 0.0.",
            st["Body"],
        )
    )
    story.append(
        _styled_table(
            [
                "Evaluation Cohort",
                "N",
                "Det.",
                "Mean IoU",
                "Med. IoU",
                "Std IoU",
                "Mean Dice",
                "Mean Prec.",
                "Mean Rec.",
                "Det. Succ. (>=0.5)",
            ],
            [
                [
                    "Primary (primary_evaluation_eligible)",
                    "17",
                    "13/17",
                    "0.3708",
                    "0.1464",
                    "0.4109",
                    "0.4178",
                    "0.4546",
                    "0.4388",
                    "7/17 (0.4118)",
                ],
                [
                    "Secondary (secondary_evaluation_eligible)*",
                    "17",
                    "13/17",
                    "0.3708",
                    "0.1464",
                    "0.4109",
                    "0.4178",
                    "0.4546",
                    "0.4388",
                    "7/17 (0.4118)",
                ],
                [
                    "Supplementary Full Cohort (incl. 5 review_only)",
                    "22",
                    "18/22",
                    "0.4014",
                    "0.2775",
                    "0.4045",
                    "0.4543",
                    "0.5197",
                    "0.4618",
                    "10/22 (0.4545)",
                ],
            ],
            [
                W * 0.29,
                W * 0.04,
                W * 0.07,
                W * 0.08,
                W * 0.08,
                W * 0.08,
                W * 0.08,
                W * 0.08,
                W * 0.08,
                W * 0.12,
            ],
            st,
            highlight_rows={0},
        )
    )
    story.append(
        Paragraph(
            "*Secondary-equivalence note: Secondary evaluation is identical to primary on the evaluation "
            "split because the single prompt-guided override (not_damaged_117) belongs to development. "
            "Supplementary full-cohort metrics include 5 ambiguous review_only masks and are non-primary.",
            st["Caption"],
        )
    )
    story.append(
        _figure(
            Path("results/evaluation/plots/metric_distributions.png"),
            "Figure 2: Held-out evaluation IoU/Dice distributions and primary metric boxplots (N=17 primary vs. N=22 full).",
            W,
            2.15 * inch,
            st,
        )
    )
    story.append(
        _figure(
            Path("results/evaluation/grids/best_median_worst_grid.png"),
            "Figure 3: Held-out qualitative grid — Best (not_damaged_34/17/2: IoU 0.989/0.945/0.881), "
            "Median (not_damaged_4/125/44: IoU 0.409/0.146/0.000), Worst (not_damaged_62/126/6: IoU 0.000).",
            W,
            3.55 * inch,
            st,
        )
    )

    story.append(Paragraph("5.1 Honest Failure Analysis &amp; Generalization Gap", st["H2"]))
    for b in [
        "<b>White-on-White &amp; Textured Clutter No-Detections (4/17 primary):</b> "
        "<i>not_damaged_112</i> (white bag), <i>not_damaged_6</i> (plaid/white cloth), "
        "<i>not_damaged_62</i> (white earphone cables on carpet, 184 rejected fragments), and "
        "<i>not_damaged_161</i> (palm/pale wall) lack intensity/saturation contrast in <i>hsv_v_low_sat</i>.",
        "<b>Egg-Colored Trays &amp; Rice False Positives (3/17 primary):</b> <i>not_damaged_42</i> "
        "and <i>not_damaged_116</i> select empty oval white egg-tray cavities; <i>not_damaged_126</i> "
        "selects a bright white rice cluster over the egg.",
        "<b>Backlighting &amp; Fixed Bright Polarity (not_damaged_44, IoU 0.00005):</b> Dark backlit "
        "egg silhouette is missed because <i>polarity=bright</i> targets the bright background gap.",
        "<b>Partial / Background-Merge Masks:</b> <i>not_damaged_125</i> (IoU 0.1464) floods onto "
        "a white tissue box (78,550 FP px); <i>not_damaged_4</i> (IoU 0.4085) captures only the upper highlight.",
        "<b>Generalization Gap:</b> Primary Mean IoU decreased from 0.5275 (dev, 42/63) to 0.3708 "
        "(eval, 7/17) due to higher prevalence of white-on-white clutter/trays in the held-out split.",
    ]:
        story.append(Paragraph(f"&bull; {b}", st["Bullet"]))

    story.append(
        _figure(
            Path("results/evaluation/plots/per_image_metrics_bar.png"),
            "Figure 4: Per-image held-out evaluation IoU across all 22 images (17 primary, 5 review_only).",
            W,
            4.55 * inch,
            st,
        )
    )

    story.append(PageBreak())

    # Section 6
    story.append(
        Paragraph(
            "6. Task 4: Multi-Egg Video Tracking &amp; Continuity Refinement (Phase 5)", st["H1"]
        )
    )
    story.append(
        Paragraph(
            "<b>Pipeline &amp; Tracking-Mode Extraction (configs/tracking.yaml):</b> Processes "
            "<i>data/video/input.mp4</i> (1280&times;720, 24.0 FPS, h264, 1440 readable frames / 60.0 s). "
            "Reuses <i>final_classical.yaml</i> preprocessing, thresholding, and morphology while applying "
            "tracking-specific filters tuned on a 300-frame preview: tightened geometry "
            "(<i>min_area_fraction=0.008</i>, <i>min_solidity=0.85</i>, <i>max_aspect_ratio=2.2</i>, "
            "<i>min_ellipse_iou=0.80</i>, <i>min_total_score=0.75</i>) to reject table glare, clothing, "
            "and text overlays, plus <i>min_feature_mean=140.0</i> on <i>hsv_v_low_sat</i> to reject glossy "
            "tabletop egg reflections (VLS 82–87 vs. 228–236 on real eggs). Hungarian assignment combines "
            "Euclidean distance (gate 85 px, weight 0.70), mask IoU (0.30), EMA velocity prediction, "
            "and <i>max_missed_frames=5</i> coasting.",
            st["Body"],
        )
    )
    story.append(
        Paragraph("6.1 Phase 5C Dormant Re-Identification Sweep (1440 Cached Frames)", st["H2"])
    )
    story.append(
        _styled_table(
            [
                "Trial ID",
                "Configuration",
                "Unique / Conf.",
                "In-Place Frag.",
                "Re-ID",
                "Missed (End-Card)",
                "FP / ID Sw.",
                "Decision",
            ],
            [
                [
                    "T0_baseline_m5",
                    "m=5, reid=False",
                    "8 / 8",
                    "3",
                    "0",
                    "46 (8)",
                    "0 / 0",
                    "baseline",
                ],
                [
                    "T1_short_m12",
                    "m=12, reid=False",
                    "7 / 7",
                    "2",
                    "0",
                    "99 (22)",
                    "0 / 0",
                    "rejected",
                ],
                [
                    "T2_short_m24",
                    "m=24, reid=False",
                    "5 / 5",
                    "0",
                    "0",
                    "169 (46)",
                    "0 / 0",
                    "rejected (ghosts)",
                ],
                [
                    "T3_reid_m5_d45_c70",
                    "m=5, d=45, dist<=120, area>=0.65, conf>=0.70",
                    "5 / 5",
                    "0",
                    "3",
                    "46 (8)",
                    "0 / 0",
                    "selected final",
                ],
                [
                    "T4_reid_m5_d60_c65",
                    "m=5, d=60, dist<=150, area>=0.65, conf>=0.65",
                    "5 / 5",
                    "0",
                    "3",
                    "46 (8)",
                    "0 / 0",
                    "equiv. (less strict)",
                ],
                [
                    "T5_reid_permissive_diag",
                    "m=5, d=120, dist<=250, area>=0.55, conf>=0.50",
                    "4 / 4",
                    "0",
                    "4",
                    "46 (8)",
                    "0 / 1",
                    "rejected (ID switch)",
                ],
            ],
            [W * 0.19, W * 0.27, W * 0.10, W * 0.09, W * 0.06, W * 0.11, W * 0.08, W * 0.10],
            st,
            highlight_rows={3},
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "6.2 Final Five-ID Continuity Table (1440 Frames, 1234 Detections, 0 FP, 0 ID Switches)",
            st["H2"],
        )
    )
    story.append(
        _styled_table(
            [
                "ID",
                "Physical Egg",
                "Frames",
                "Det / Mis",
                "Reactivations Preserving ID",
                "Intentional New-ID / Termination Boundary",
            ],
            [
                [
                    "1",
                    "Raw Egg (left)",
                    "221–479",
                    "220 / 15",
                    "2 (f=325, f=349) after arrow overlay touched top edge",
                    "Hand lift at f=475; moved 713 px over 82 frames.",
                ],
                [
                    "2",
                    "Hard-Boiled (right)",
                    "221–730",
                    "505 / 5",
                    "0 (continuous 505-frame track)",
                    "Hand lift at f=726; moved 500 px over 85 frames.",
                ],
                [
                    "3",
                    "Raw Egg (spun right)",
                    "556–651",
                    "91 / 5",
                    "0 (new ID after 713 px carry from ID 1)",
                    "Hand lift at f=647; moved 714 px over 109 frames.",
                ],
                [
                    "4",
                    "Raw Egg (left return)",
                    "755–1004",
                    "230 / 16",
                    "1 (f=775) after 9-fr hand pass; survived 4-fr occ.",
                    "New ID after 714 px carry (avoids ID 2 switch); wiped f=1000.",
                ],
                [
                    "5",
                    "Hard-Boiled (spun right)",
                    "810–1002",
                    "188 / 5",
                    "0 (new ID after 500 px carry from ID 2)",
                    "Expired during end black-circle wipe (998–1002).",
                ],
            ],
            [W * 0.04, W * 0.16, W * 0.10, W * 0.09, W * 0.29, W * 0.32],
            st,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        _callout(
            "<b>Intentional Limitation on Long Relocations:</b> When a hand lifts an egg off-table for "
            "82–109 frames and moves it 500–720 px, the two white eggs are visually indistinguishable. "
            "Forcing long-range matching causes false ID switches (verified in <i>T5</i>, where dormant "
            "Hard-Boiled Egg ID 2 jumped 186 px onto the returned Raw Egg at f=755). Therefore, "
            "<i>T3_reid_m5_d45_c70</i> intentionally starts a new ID when identity cannot be proven safely.",
            st,
            W,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        _figure(
            Path("results/tracking/contact_sheets/03_occlusion_and_difficult.png"),
            "Figure 5: Final tracked_eggs.mp4 difficult transitions — ID 1 preserved across arrow overlaps "
            "(310–349), hand pickups/spins (474–646, 725–810), ID 4 reactivation (775), and circular wipe (999).",
            W,
            2.95 * inch,
            st,
        )
    )

    story.append(
        _figure(
            Path(
                "results/tracking_refinement/contact_sheets/02_hand_reentry_and_id_switch_guard.png"
            ),
            "Figure 6: Phase 5C transition comparison (frames 725, 755, 771, 775, 810) — T0 fragments "
            "ID 6->7; selected T3 reactivates ID 4 safely; permissive T5 wrongly switches ID 2 onto the left egg.",
            W,
            2.50 * inch,
            st,
        )
    )

    # Section 7 & 8
    story.append(Paragraph("7. Public Annotated Tracking Video", st["H1"]))
    story.append(
        Paragraph(
            f"<b>Public Google Drive Tracking-Video Link:</b> {VIDEO_DRIVE_LINK_XML}<br/>"
            "<b>Local Rendered File:</b> <i>results/tracking/tracked_eggs.mp4</i> (10,903,901 bytes / "
            "10.40 MiB, 1280&times;720, 24.0 FPS, 1440 decodable frames, H.264 <i>avc1</i> / yuv420p, "
            "SHA-256 <i>c9ebc033f679a6231229b771dd6d8a5e09377a8b507c4349509f58da1cf6ff13</i>; post-hoc "
            "browser-compatible re-encode via <i>ffmpeg</i> from original <i>mp4v</i> render "
            "<i>db92fa638c017ab1ff2e1c4790726f2f823a70339155fab71a425f66a584f464</i>, 1,950.65 s tracking runtime).",
            st["Body"],
        )
    )
    story.append(PageBreak())
    story.append(Paragraph("8. Reproducibility &amp; Verification", st["H1"]))
    story.append(
        Paragraph(
            "<b>Environment &amp; Fixed Seeds:</b> Python 3.13.14 (Windows 11), opencv-python 5.1.0.95, "
            "numpy 2.4.4, pandas 2.3.3, scipy 1.18.0, scikit-image 0.26.0, matplotlib 3.11.1, "
            "pillow 11.3.0, pyyaml 6.0.3, pytest 8.3.4, ruff 0.8.4. Seed <i>42</i> fixed for split and SAM.",
            st["Body"],
        )
    )
    cmd_block = (
        'python -m venv .venv; .\\.venv\\Scripts\\Activate.ps1; pip install -e ".[dev]"\n'
        "python -m egg_tracker.inventory --data-dir . --out results/manifests/inventory.csv\n"
        "python -m egg_tracker.split --inventory results/manifests/inventory.csv --seed 42 --dev-ratio 0.8\n"
        "python -m egg_tracker.split --verify-only results/manifests/split.csv\n"
        "python -m egg_tracker.reference_masks --config configs/reference_sam.yaml\n"
        "python -m egg_tracker.benchmark_eligibility --summary-csv results/reference_masks_full/summary.csv\n"
        "python -m egg_tracker.experiments --config configs/experiments.yaml\n"
        "python -m egg_tracker.evaluate --config configs/final_classical.yaml --split evaluation\n"
        "python -m egg_tracker.track_video --input data/video/input.mp4 --output results/tracking/tracked_eggs.mp4\n"
        "python scripts/build_final_report_pdf.py --output reports/final_project_report.pdf\n"
        "ruff check src tests; pytest"
    )
    story.append(
        Table(
            [[Paragraph(cmd_block.replace("\n", "<br/>"), st["Code"])]],
            colWidths=[W],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                    ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            ),
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        _styled_table(
            ["Artifact / Config", "Repository Path", "Verified Hash / Status"],
            [
                [
                    "Split &amp; QA manifests",
                    "results/manifests/split.csv, benchmark_eligibility.csv",
                    "108 labeled (86/22), 0 leakage",
                ],
                [
                    "Locked classical config",
                    "configs/final_classical.yaml",
                    "SHA-256 850338f2...dce2c2db",
                ],
                [
                    "Tuned tracking config (T3)",
                    "configs/tracking.yaml",
                    "SHA-256 da65363c...008c70e",
                ],
                [
                    "SAM checkpoint (gitignored)",
                    "checkpoints/sam_vit_b_01ec64.pth",
                    "SHA-256 ec2df627...1eb8c912",
                ],
                ["Input MP4 (gitignored)", "data/video/input.mp4", "SHA-256 4119b9de...5b4ace16"],
                [
                    "Final tracked MP4 (gitignored)",
                    "results/tracking/tracked_eggs.mp4",
                    "SHA-256 c9ebc033...1cf6ff13 (H.264; mp4v: db92fa63...)",
                ],
                ["Automated test suite", "tests/ (7 modules)", "52 passed; ruff clean"],
            ],
            [W * 0.27, W * 0.42, W * 0.31],
            st,
        )
    )

    # Section 9
    story.append(Paragraph("9. AI-Tools Disclosure", st["H1"]))
    story.append(
        _callout(
            "AI coding assistance was used for project scaffolding, code review, test structuring, "
            "and documentation support. All experiments, model inferences, held-out evaluations, "
            "video tracking runs, visual inspections, and reported quantitative results were executed "
            "and verified directly by the author, who can explain every component of the implementation.",
            st,
            W,
        )
    )

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build reports/final_project_report.pdf.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/final_project_report.pdf"),
        help="Output PDF path.",
    )
    args = parser.parse_args()
    build_pdf(args.output)
    print(f"Built PDF: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
