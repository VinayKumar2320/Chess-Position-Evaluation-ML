import os
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

# Numbered canvas for professional footer
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))

        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(36, 11 * 72 - 28, "NYU Tandon (CS-GY 6923) — ML Final Project: Investigation Checkpoint | Team 4")
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(36, 11 * 72 - 32, 8.5 * 72 - 36, 11 * 72 - 32)

        # Footer (all pages)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(36, 36, 8.5 * 72 - 36, 36)
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * 72 - 36, 24, page_str)
        self.drawString(36, 24, "NYU Tandon School of Engineering — Department of Computer Science & Engineering")
        self.restoreState()

def build_pdf_report():
    pdf_filename = "Machine_Learning_Final_Project_Investigation_Checkpoint.pdf"
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=38,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=3
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=13.5,
        textColor=colors.HexColor("#2B6CB0"),
        spaceAfter=8
    )

    meta_style = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor("#4A5568")
    )

    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#1A365D"),
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=12.5,
        textColor=colors.HexColor("#2C5282"),
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#2D3748"),
        spaceAfter=4
    )

    callout_style = ParagraphStyle(
        "Callout_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#1A202C")
    )

    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.2,
        leading=9.2,
        textColor=colors.HexColor("#2D3748")
    )

    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.2,
        leading=9.2,
        textColor=colors.HexColor("#1A365D")
    )

    table_header = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.2,
        leading=9.5,
        textColor=colors.white
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("Can Neural Networks Evaluate Chess Without Search?", title_style))
    story.append(Paragraph("Investigating the Limits of Static Position Evaluation — Investigation & Iteration Checkpoint", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2B6CB0"), spaceAfter=5, spaceBefore=0))

    meta_text = """<b>Team 4:</b> Vinay Kumar (vk2771), Shalini Gupta (sg9152), Eesha Paruchuri (ep3523)<br/>
<b>Course:</b> CS-GY 6923 Graduate Machine Learning | <b>Institution:</b> NYU Tandon School of Engineering | <b>Date:</b> Fall 2026"""
    story.append(Paragraph(meta_text, meta_style))
    story.append(Spacer(1, 6))

    # Executive Summary Box
    summary_html = """<b>Executive Summary:</b> This checkpoint investigates the empirical limits of static neural position evaluation without tree search. Addressing all teaching team feedback, we execute seven targeted investigations (Experiments A–G) across five new Jupyter Notebooks (06–10). Key findings: (1) The positive association between search sensitivity and neural error persists against an independent Depth-20 reference (MLP rs=0.3117, CNN rs=0.4337, p < 0.002), reducing concern about direct shared-label coupling, but not establishing causality; (2) Clamping scores at ±1000 cp creates artificial ties—unclipped rank correlation rises to 0.4132 (p=5.12e-12); (3) Dense MLP displays high seed stability (0.1132 ± 0.0037), while CNN exhibits optimization volatility (0.1389 ± 0.0269); (4) In a major unexpected finding, removing 6 auxiliary channels improves CNN MAE to 0.1007 ± 0.0041; (5) Win probability represents a promising alternative formulation, elevating rank correlation to 0.6516; and (6) Tensor SHA-256 hashing certifies zero partition leakage."""
    
    summary_table = Table([[Paragraph(summary_html, callout_style)]], colWidths=[540])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EBF8FF")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#3182CE")),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # Section 1: Progress Made & Explicit Design Changes
    story.append(Paragraph("1. Progress Since Previous Checkpoint & Design Changes", h1_style))
    p1 = """Following our MVP baseline verification, Team 4 transitioned from basic pipeline validation to rigorous diagnostics. Four key design changes were adopted based on empirical feedback:
<br/>1. <b>Domain Heuristic Refinement & Phase Distribution Re-alignment:</b> In the MVP, the phase classifier checked <code>board.fullmove_number &le; 15</code> before checking piece material. Because Lichess FENs frequently default fullmove to 1, late-game positions were misclassified as Openings, reporting an inverted 195 Openings / 55 Endgames. Replacing this with a robust material-only heuristic reveals the true held-out test distribution: <b>195 Endgames (72.8%)</b>, <b>55 Openings (20.5%)</b>, and <b>18 Middlegames (6.7%)</b>. This methodological correction accounts for the count re-alignment from the MVP.
<br/>2. <b>Independent Oracle Integration:</b> Benchmarked Stockfish 19 at <b>Depth 20</b> (~1.2M nodes/position) to provide an independent reference distinct from Depth-16 training targets.
<br/>3. <b>Target Formulation Exploration:</b> Introduced sigmoid win-probability modeling alongside centipawns to mitigate saturation artifacts from large evaluation blowouts.
<br/>4. <b>Modular Code Architecture:</b> Centralized encoding, architectures, deterministic seeded loaders, and bootstrap metrics into a unified <code>src/</code> package, ensuring mathematical consistency."""
    story.append(Paragraph(p1, body_style))

    # Section 2: Research Hypotheses & Empirical Validation Matrix
    story.append(Paragraph("2. Research Hypotheses & Empirical Validation Matrix", h1_style))
    p2 = """We systematically evaluated all five central research hypotheses against pilot experimental data:"""
    story.append(Paragraph(p2, body_style))

    hyp_rows = [
        [Paragraph("Hypothesis", table_header), Paragraph("Predicted Relationship", table_header), Paragraph("Empirical Finding (N=268 / N=98)", table_header), Paragraph("Status", table_header)],
        [
            Paragraph("<b>H1: Static Horizon Limit</b>", table_cell),
            Paragraph("Static neural error correlates with search sensitivity &Delta; = |d16 - d8|", table_cell),
            Paragraph("MLP rs = 0.3718 (p = 3.29e-10); CNN rs = 0.3355 (p = 1.79e-08). Rises to rs = 0.4132 on unclipped data.", table_cell),
            Paragraph("Supported (Pilot)", table_cell_bold)
        ],
        [
            Paragraph("<b>H2: Inductive Bias Disparity</b>", table_cell),
            Paragraph("Dense MLP provides more stable evaluations than shallow 3-layer CNN on 8x8 grid", table_cell),
            Paragraph("MLP Test MAE = 0.1132 ± 0.0037 (3.3% std across seeds). CNN Test MAE = 0.1389 ± 0.0269 (19.4% std).", table_cell),
            Paragraph("Supported (Pilot)", table_cell_bold)
        ],
        [
            Paragraph("<b>H3: Reference Independence</b>", table_cell),
            Paragraph("Correlation persists when evaluated against independent Depth-20 ground truth", table_cell),
            Paragraph("Evaluating vs. d20 yields rs = 0.3117 (p = 1.78e-03) for MLP and rs = 0.4337 (p = 8.15e-06) for CNN.", table_cell),
            Paragraph("Supported (Pilot)", table_cell_bold)
        ],
        [
            Paragraph("<b>H4: Clipping Saturation</b>", table_cell),
            Paragraph("±1000 cp score clamping creates artificial ties and attenuates rank correlation", table_cell),
            Paragraph("4 positions collapsed to &Delta; = 0 despite raw shifts of 248–1308 cp. Removing them raises rs to 0.4132.", table_cell),
            Paragraph("Supported (Pilot)", table_cell_bold)
        ],
        [
            Paragraph("<b>H5: Sample Scaling Headroom</b>", table_cell),
            Paragraph("Test MAE improves with data size and has not plateaued at N=1,262", table_cell),
            Paragraph("MLP MAE drops monotonically (0.1657 → 0.1132). CNN improves overall (0.1578 → 0.1114) with non-monotonic variance at 75%.", table_cell),
            Paragraph("Supported (Pilot)", table_cell_bold)
        ]
    ]

    t_hyp = Table(hyp_rows, colWidths=[105, 135, 230, 70])
    t_hyp.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ('PADDING', (0, 0), (-1, -1), 3.5),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(t_hyp)
    story.append(Spacer(1, 8))

    # Section 3: Data Integrity, Leakage Audit & Game-ID Certification
    story.append(Paragraph("3. Data Integrity, Leakage Audit & Game-ID Certification (Notebook 06)", h1_style))
    p3 = """In response to teaching team inquiries regarding partition integrity and game boundaries:
<br/>• <b>FEN Uniqueness Audit:</b> All 2,000 raw pilot FENs and 1,801 continuous regression positions were programmatically verified to be 100% unique (0 duplicate FEN strings).
<br/>• <b>Tensor SHA-256 Collision Verification:</b> Hashing each 18×8×8 float32 state tensor yielded exactly 1,801 unique SHA-256 digests. Hash intersection confirmed 0% cross-split leakage: <code>Train &cap; Val = &empty;</code>, <code>Train &cap; Test = &empty;</code>, and <code>Val &cap; Test = &empty;</code>.
<br/>• <b>Forensic Game-ID Schema Audit:</b> Directly auditing the source open database (<code>Lichess/chess-position-evaluations</code> / <code>evals.parquet</code>) revealed that the corpus contains only five fields: <code>[fen, eval, pv, depth, knodes]</code>. No game IDs, player headers, or PGN move histories are recorded. Therefore, grouping by game is mathematically impossible on this dataset. Our splits provide a certified <b>position-disjoint</b> guarantee."""
    story.append(Paragraph(p3, body_style))
    story.append(Spacer(1, 8))

    # Section 4: Experiment B & C — Depth-20 Independent Validation & Clipping Ablation
    story.append(Paragraph("4. Independent Depth-20 Validation & Score-Clipping Ablation (Notebook 07)", h1_style))
    p4 = """<b>The Shared-Reference Question:</b> A critical methodological question was whether the correlation between search sensitivity &Delta; = |d16 - d8| and neural error |m - d16| is an artifact of shared d16 noise. We evaluated 98 continuous held-out test positions using Stockfish 19 at <b>Depth 20</b> (~1.2M nodes).
<br/><b>Findings & Scientific Nuance:</b> As shown in Table 2, evaluating models against d20 (|m - d20|) maintains a statistically significant positive correlation with &Delta; (MLP rs = 0.3117, p = 1.78e-03; CNN rs = 0.4337, p = 8.15e-06). <i>The positive association persists against a depth-20 reference, reducing concern about direct shared-label coupling, but not establishing causality.</i>"""
    story.append(Paragraph(p4, body_style))

    # Table 2: Depth-20 Results
    d20_rows = [
        [Paragraph("Model", table_header), Paragraph("Correlation vs. d16 (rs)", table_header), Paragraph("p-value (d16)", table_header), Paragraph("Correlation vs. d20 (rs)", table_header), Paragraph("p-value (d20)", table_header), Paragraph("Test MAE vs. d20", table_header)],
        [Paragraph("ChessMLP", table_cell), Paragraph("0.2974", table_cell), Paragraph("2.89e-03", table_cell), Paragraph("<b>0.3117</b>", table_cell_bold), Paragraph("1.78e-03", table_cell), Paragraph("0.1114", table_cell)],
        [Paragraph("ChessCNN", table_cell), Paragraph("0.3149", table_cell), Paragraph("1.58e-03", table_cell), Paragraph("<b>0.4337</b>", table_cell_bold), Paragraph("8.15e-06", table_cell), Paragraph("0.1094", table_cell)],
        [Paragraph("Material Baseline", table_cell), Paragraph("0.4612", table_cell), Paragraph("1.88e-06", table_cell), Paragraph("0.5045", table_cell), Paragraph("1.18e-07", table_cell), Paragraph("0.1508", table_cell)],
        [Paragraph("Ridge Regression", table_cell), Paragraph("0.2118", table_cell), Paragraph("3.64e-02", table_cell), Paragraph("0.2285", table_cell), Paragraph("2.37e-02", table_cell), Paragraph("0.1277", table_cell)],
    ]
    t_d20 = Table(d20_rows, colWidths=[100, 95, 80, 95, 85, 85])
    t_d20.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#2C5282")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ('PADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t_d20)
    story.append(Spacer(1, 6))

    if os.path.exists("investigation_artifacts/depth20_validation_scatter.png"):
        story.append(Image("investigation_artifacts/depth20_validation_scatter.png", width=6.8*inch, height=2.45*inch))
        story.append(Spacer(1, 6))

    p4_clip = """<b>Score-Clipping Ablation:</b> Clamping evaluations at ±1000 cp affected 11 test positions (4.1%). Exactly 4 positions had both depths clipped, collapsing them to artificial &Delta; = 0 ties despite raw engine evaluations shifting by 248 to 1,308 centipawns. Concurrently, neural error was severe on these positions (|m - d16| &gt; 0.81), artificially penalizing the rank correlation. On strictly unclipped test positions (N=257), the Spearman correlation strengthens from <b>rs = 0.3718 &rarr; 0.4132</b> (p = 5.12e-12, 95% CI [0.302, 0.509]), confirming that saturation dampens the observed association."""
    story.append(Paragraph(p4_clip, body_style))
    story.append(Spacer(1, 8))

    # Section 5: Experiments D & E — Sample Complexity & Multi-Seed Robustness
    story.append(Paragraph("5. Empirical Learning Curves & Multi-Seed Robustness (Notebook 08)", h1_style))
    p5 = """We trained 30 neural models across five nested dataset fractions (10% to 100%) and three independent random seeds (42, 123, 2026):
<br/>• <b>Learning Curve Dynamics:</b> For ChessMLP, test MAE decreases strictly monotonically across training fractions: 10% (0.1657) &rarr; 25% (0.1454) &rarr; 50% (0.1332) &rarr; 75% (0.1272) &rarr; 100% (0.1132). For ChessCNN, test performance improves overall (0.1578 at 10% to 0.1114 at 100%), but is not strictly monotonic across intermediate points, with MAE rising from 0.1254 at 50% data to 0.1389 at 75% before dropping to 0.1114 at 100%, reflecting CNN optimization volatility on small training subsets.
<br/>• <b>Optimization Stability & Inductive Bias:</b> ChessMLP exhibits high stability across seeds (Test MAE 0.1132 ± 0.0037, relative std 3.3%), whereas ChessCNN exhibits substantial seed volatility (0.1389 ± 0.0269, relative std 19.4%). A possible architectural explanation is that a shallow 3-layer CNN with 3×3 kernels may struggle to integrate long-range diagonal and file coordination without residual skip connections, though three random seeds cannot definitively isolate the underlying architectural mechanism."""
    story.append(Paragraph(p5, body_style))
    story.append(Spacer(1, 6))

    if os.path.exists("investigation_artifacts/learning_curves.png"):
        story.append(Image("investigation_artifacts/learning_curves.png", width=4.5*inch, height=2.45*inch))
        story.append(Spacer(1, 6))

    # Section 6: Experiment F & G — Failure Taxonomy & Controlled Ablations
    story.append(Paragraph("6. Failure Taxonomy & Controlled Scientific Ablations (Notebook 09)", h1_style))
    p6_fail = """<b>Diagnostic Failure Analysis:</b> Inspecting the top 10 prediction errors revealed two dominant failure modes: (1) <i>King Safety Blindspots</i> where exposed kings override material equality, causing catastrophic neural errors; and (2) <i>Pawn Endgame Zugzwang</i> where zero material imbalance belies concrete pawn breakthrough races that cannot be computed statically.
<br/>We formalized a 2×2 <b>Search Sensitivity vs. Error Quadrant Taxonomy</b>:
<br/>• <b>Q1 (Static Concordance):</b> Quiet opening; &Delta;=0.006, MLP Err=0.0007. Static material and pawn skeletons dominate.
<br/>• <b>Q2 (Tactical Horizon Blindspot):</b> Complex attack on king; &Delta;=0.122, MLP Err=0.7795. Static models miss forced mating nets.
<br/>• <b>Q3 (King Safety Blindspot):</b> King under check; &Delta;=0.000 (clipped), MLP Err=1.1540. Neural model misjudges king vulnerability.
<br/>• <b>Q4 (Tactical Resilience):</b> 81 cp tactical shift; &Delta;=0.081, MLP Err=0.0194. Static global grip correctly evaluated despite tactical branches."""
    story.append(Paragraph(p6_fail, body_style))
    story.append(Spacer(1, 6))

    p6_abl = """<b>Controlled Scientific Ablations & Major Unexpected Finding:</b>
<br/>• <i>Ablation 1 (Input Channels):</i> 18-channel vs. 12-channel pieces-only representation across 3 seeds revealed a major unexpected finding: while MLP performance remained nearly unchanged (0.1132 ± 0.0037 for 18-ch vs. 0.1140 ± 0.0060 for 12-ch), <b>ChessCNN improved dramatically on 12 channels</b>, dropping Test MAE from 0.1389 ± 0.0269 down to <b>0.1007 ± 0.0041</b> while slashing seed variance by 85%. A plausible interpretation is that in small datasets, uniform non-spatial auxiliary planes (castling rights, active turn) may act as noise or disrupt standard 2D spatial convolution kernels, whereas pieces-only planes provide cleaner spatial features.
<br/>• <i>Ablation 2 (Target Formulation):</i> The win-probability target yields a higher Spearman rank correlation (rs = 0.6516 vs. 0.5804, p = 8.99e-34), indicating improved monotonic ranking agreement. However, because MAE values operate on different scales ([0, 1] probability vs. [-1, 1] normalized centipawns), they cannot be compared directly as identical error magnitudes. We present win probability as a promising alternative formulation that tames extreme blowout outliers.
<br/>• <i>Ablation 3 (Sensitivity Metric):</i> Raw centipawn difference achieves rs = 0.4671 with neural error, outperforming normalized delta (0.3718) and win-prob delta (0.1442).
<br/>• <i>Ablation 4 (Game Phase Stratification):</i> Evaluating the corrected material-based phases yields: Endgame (N=195): MLP MAE 0.1105 (rs=0.3805); Opening (N=55): MLP MAE 0.1136 (rs=0.3015); Middlegame (N=18): MLP MAE 0.1408 (rs=0.4654). <i>Note: This phase re-alignment reflects the move-counter bug fix; the small Middlegame sample size (N=18) is an empirical property of Lichess data that motivates stratified sampling in our final scale-up.</i>"""
    story.append(Paragraph(p6_abl, body_style))
    story.append(Spacer(1, 6))

    if os.path.exists("investigation_artifacts/ablation_comparisons.png"):
        story.append(Image("investigation_artifacts/ablation_comparisons.png", width=6.5*inch, height=2.25*inch))
        story.append(Spacer(1, 6))

    # Section 7: Final Roadmap & Submission Deliverables
    story.append(Paragraph("7. Remaining Limitations & Final Project Roadmap (Notebook 10)", h1_style))
    p7 = """<b>Documented Limitations:</b> (1) The public Lichess corpus is 72.8% endgame-skewed, requiring active stratified re-sampling for middlegames; (2) Splits are certified position-disjoint rather than game-disjoint due to absent PGN headers; and (3) Current models operate purely statically without move lookahead.
<br/><b>Four-Phase Final Execution Roadmap:</b>
<br/>1. <i>Dataset Expansion (Weeks 1–2):</i> Scale from 1,801 to 50k–100k positions with 1:1:1 phase stratification.
<br/>2. <i>Deep Residual Architecture (Weeks 2–3):</i> Implement ResNet-10 with Squeeze-and-Excitation blocks and attack-ray planes.
<br/>3. <i>Objective & Quiescence Integration (Weeks 3–4):</i> Train on win-probability targets and benchmark against zero-tree quiescence.
<br/>4. <i>Final Deliverables (Week 5):</i> Author full 8-page research paper and complete open-source replication codebase."""
    story.append(Paragraph(p7, body_style))
    story.append(Spacer(1, 6))

    # Summary Checklist Table
    story.append(Paragraph("Checklist of Checkpoint Deliverables", h2_style))
    deliv_rows = [
        [Paragraph("Deliverable", table_header), Paragraph("Status", table_header), Paragraph("Primary Finding", table_header), Paragraph("Artifact Location", table_header)],
        [Paragraph("Experiment A: Leakage Audit", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("0 duplicate FENs; 0 hash collisions; position-disjoint certified.", table_cell), Paragraph("<code>06_Data_Leakage_Audit.ipynb</code>", table_cell)],
        [Paragraph("Experiment B: Depth-20 Eval", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("Association holds vs. d20 (MLP rs=0.312, CNN rs=0.434, p<0.002).", table_cell), Paragraph("<code>07_Depth20_And_Clipping_Ablation.ipynb</code>", table_cell)],
        [Paragraph("Experiment C: Clipping Ablation", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("Clamping masks ties; unclipped rs rises to 0.4132 (p=5.12e-12).", table_cell), Paragraph("<code>investigation_artifacts/clipping_ablation_scatter.png</code>", table_cell)],
        [Paragraph("Experiment D: Learning Curves", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("Monotonic for MLP (0.1657 → 0.1132); CNN displays variance at 75%.", table_cell), Paragraph("<code>08_Learning_Curves_And_Seed_Robustness.ipynb</code>", table_cell)],
        [Paragraph("Experiment E: Multi-Seed Stability", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("MLP is stable (std 3.3%); CNN exhibits seed volatility (std 19.4%).", table_cell), Paragraph("<code>data/repeated_seed_metrics.csv</code>", table_cell)],
        [Paragraph("Experiment F: Failure Analysis", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("Top 10 errors analyzed; 4 quadrant cases rendered as board diagrams.", table_cell), Paragraph("<code>09_Failure_Analysis_And_Ablations.ipynb</code>", table_cell)],
        [Paragraph("Experiment G: Controlled Ablations", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("12-ch stabilizes CNN (0.1007 vs 0.1389); win-prob yields rs=0.6516.", table_cell), Paragraph("<code>investigation_artifacts/ablation_comparisons.png</code>", table_cell)],
        [Paragraph("Synthesis & Final Roadmap", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("All 5 hypotheses supported in pilot; 4-phase execution plan defined.", table_cell), Paragraph("<code>10_Investigation_Summary.ipynb</code>", table_cell)],
        [Paragraph("Publication Report & PDF", table_cell), Paragraph("COMPLETE", table_cell_bold), Paragraph("Comprehensive 4-page report answering all 7 questions.", table_cell), Paragraph("<code>investigation_iteration_checkpoint.md</code>", table_cell)],
    ]
    t_deliv = Table(deliv_rows, colWidths=[110, 65, 235, 130])
    t_deliv.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ('PADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t_deliv)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated {pdf_filename} successfully.")

if __name__ == "__main__":
    build_pdf_report()
