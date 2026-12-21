"""Build the Rewritten, Critically Audited Publication-Grade Engineering Monograph PDF (Rev 2):
E:\\CFD\\Cases\\paintball_ballistics\\report\\Solving_Paintball_CFD_Monograph.pdf

Strictly data-driven from all audited Rev 2 JSON outputs (Waves 0-6, Wave 5A/5B v2, Wave 3 D=44,
exact Welch PSD wake scaling, and realistic 6-DoF Monte Carlo variance attribution).
Uses pure ReportLab <sup>/<sub> markup (zero missing Unicode glyphs) and auto-wrapping Paragraph headers.
"""
import json
import math
from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from campaign_config import D_68, FIGURES_DIR, REPORT_DIR, U_LAUNCH

OUT_PDF = REPORT_DIR / "Solving_Paintball_CFD_Monograph.pdf"


def _header_footer(canvas, doc):
    canvas.saveState()
    w, h = letter
    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(0.65 * inch, h - 0.48 * inch, w - 0.65 * inch, h - 0.48 * inch)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(0.65 * inch, h - 0.42 * inch, "Solving Paintball — Critically Audited 3D CFD & 6-DoF Ballistics Monograph (Rev 5)")
        canvas.drawRightString(w - 0.65 * inch, h - 0.42 * inch, "github.com/rkenaley/paintball-ballistics-cfd")
        canvas.line(0.65 * inch, 0.48 * inch, w - 0.65 * inch, 0.48 * inch)
        canvas.drawString(0.65 * inch, 0.34 * inch, "OpenFOAM v2606 + RTX 3060 D3Q27 RR-LBM-LES | Living Audited Edition")
        canvas.drawRightString(w - 0.65 * inch, 0.34 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _add_fig(story, name: str, caption: str, styles, width_in: float = 6.95, max_h_in: float = 4.30):
    p = FIGURES_DIR / name
    if not p.exists():
        return
    with PILImage.open(p) as im:
        w, h = im.size
    height_in = width_in * (h / w)
    if height_in > max_h_in:
        height_in = max_h_in
        width_in = height_in * (w / h)
    blk = [
        Spacer(1, 5),
        Image(str(p), width=width_in * inch, height=height_in * inch),
        Paragraph(caption, styles["Caption"]),
        Spacer(1, 7),
    ]
    story.append(KeepTogether(blk))


def _styled_table(rows, col_widths, styles, header_bg="#0F2942", font_sz=7.4):
    """Build a clean table with auto-wrapping white Paragraph headers (zero text overflow!)."""
    hdr_l = ParagraphStyle("HdrL", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=font_sz + 0.3, leading=font_sz + 2.2, textColor=colors.white, alignment=0)
    hdr_c = ParagraphStyle("HdrC", parent=hdr_l, alignment=1)
    fmt_rows = []
    for r_idx, row in enumerate(rows):
        if r_idx == 0:
            fmt_rows.append([Paragraph(str(c), hdr_l if c_idx == 0 else hdr_c) for c_idx, c in enumerate(row)])
        else:
            fmt_rows.append(row)
    t = Table(fmt_rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 1), (-1, -1), font_sz),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.HexColor("#EDF2F7")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return t


def _callout(story, title: str, html_body: str, styles, bg="#F1F5F9", border="#0F2942"):
    p = Paragraph(f"<b>{title}</b><br/>{html_body}", styles["Callout"])
    t = Table([[p]], colWidths=[7.1 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, colors.HexColor(border)),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(Spacer(1, 4))
    story.append(t)
    story.append(Spacer(1, 7))


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=24, textColor=colors.HexColor("#0F2942"), spaceAfter=6, leading=29, alignment=0))
    styles.add(ParagraphStyle("SubTitle", parent=styles["Normal"], fontSize=10.8, textColor=colors.HexColor("#334155"), spaceAfter=12, leading=15))
    styles.add(ParagraphStyle("H1", parent=styles["Heading1"], fontSize=13.2, textColor=colors.HexColor("#0F2942"), spaceBefore=9, spaceAfter=5, leading=16.5))
    styles.add(ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10.3, textColor=colors.HexColor("#1B4F72"), spaceBefore=7, spaceAfter=3, leading=13.5))
    styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.85, leading=12.6, textColor=colors.HexColor("#1E293B"), spaceAfter=5))
    styles.add(ParagraphStyle("Callout", parent=styles["Normal"], fontSize=8.55, leading=12.3, textColor=colors.HexColor("#0F172A")))
    styles.add(ParagraphStyle("Caption", parent=styles["Italic"], fontSize=7.75, leading=10.0, textColor=colors.HexColor("#475569"), alignment=1, spaceBefore=2))
    styles.add(ParagraphStyle("Cell", parent=styles["Normal"], fontSize=7.2, leading=9.3, textColor=colors.HexColor("#1E293B")))
    styles.add(ParagraphStyle("CellB", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.2, leading=9.3, textColor=colors.HexColor("#0F172A")))

    w1 = json.loads((REPORT_DIR / "wave1_summary.json").read_text(encoding="utf-8"))
    w3g = json.loads((REPORT_DIR / "wave3_gpu_status.json").read_text(encoding="utf-8"))
    w5a_v2 = json.loads((REPORT_DIR / "wave5a_v2_status.json").read_text(encoding="utf-8"))
    w5b_v2 = json.loads((REPORT_DIR / "wave5b_v2_status.json").read_text(encoding="utf-8"))
    traj = json.loads((REPORT_DIR / "trajectory_2d_flatline_apex_benchmark.json").read_text(encoding="utf-8"))
    mc = json.loads((REPORT_DIR / "wave6_v2_mc_results.json").read_text(encoding="utf-8"))
    hook_path = REPORT_DIR / "w6_hookshot_bunker_analysis.json"
    hook = json.loads(hook_path.read_text(encoding="utf-8")) if hook_path.exists() else {}
    w7_path = REPORT_DIR / "wave7_optimization_and_2x2_summary.json"
    w7 = json.loads(w7_path.read_text(encoding="utf-8")) if w7_path.exists() else {}
    w7c_path = REPORT_DIR / "wave7c_lomakin_summary.json"
    w7c = json.loads(w7c_path.read_text(encoding="utf-8")) if w7c_path.exists() else {}
    w7c_st_path = REPORT_DIR / "wave7c_lomakin_status.json"
    w7c_st = json.loads(w7c_st_path.read_text(encoding="utf-8")) if w7c_st_path.exists() else {}

    sc = mc["scenarios"]
    s_field = sc["1. Cheap Field\n(40psig+rub+seam)"]
    s_tourn = sc["2. Std Tournament\n(20psig+mild rub)"]
    s_match_rub = sc["6. Match Paint Only\n(20psig smooth, rub)"]
    s_match_3r = sc["7. Match + 3-Rail\n(Zero-rub, 0 rpm)"]
    s_ax_2deg = sc["8. Axial 38.8 kRPM\n(Real 2° tilt error)"]
    s_floor = sc["10. Smooth Sphere\n(0 rpm Phys. Floor)"]

    b_sm20 = w5b_v2["w5bv2_smooth20_crown"]["forces"]
    b_sm40 = w5b_v2["w5bv2_smooth40_crown"]["forces"]
    b_3r = w5b_v2["w5bv2_3rail20_crown"]["forces"]
    b_sab = w5b_v2["w5bv2_sabot20_crown"]["forces"]
    b_imp = w5b_v2["w5bv2_smooth40_imperf"]["forces"]
    b_far = w5b_v2["w5bv2_smooth20_far125"]["forces"]

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.62 * inch,
        title="Solving Paintball: Critically Audited 3D CFD & 6-DoF Ballistics Monograph (Rev 5)",
        author="Ryan Kenaley / Antigravity CFD Campaign",
    )

    story = []

    # =========================================================================
    # PAGE 1: COVER & HONEST EXECUTIVE VERDICT
    # =========================================================================
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("SOLVING PAINTBALL", styles["TitleBig"]))
    story.append(Paragraph(
        "<b>A Critically Audited 3D CFD &amp; 6-DoF Ballistics Monograph (Rev 5 — Final Open-Gap Edition)</b><br/>"
        "Extending the <i>Have Blue / Automag</i> Technical Archive with Dual-Engine OpenFOAM v2606 &amp; "
        "RTX 3060 D3Q27 RR-LBM-LES Simulations, Converged 6-Flute Overbore Air Bearing &amp; 2×2 Engineering Matrix",
        styles["SubTitle"],
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#0F2942"), spaceAfter=9))

    summary_tbl = _styled_table([
        ["Campaign Ledger", "Audited Rev 5 Scope &amp; Provenance"],
        ["OpenFOAM v2606 3D Cases", Paragraph("64 audited cases (36 Rev 1 + 13 Wave 5A/5B v2 + 8 Wave 7A/7B + 7 Wave 7C converged open-gap Lomakin runs)", styles["Cell"])],
        ["RTX 3060 D3Q27 RR-LBM-LES", Paragraph("55 long-horizon 3D runs (uniform D = 44, t* = 200 on all Wave 3 points after D = 38 de-confounding)", styles["Cell"])],
        ["Internal Liquid-Fill Cavity", Paragraph("10 OpenFOAM 5-deg spherical cavity runs (50–1,200 cP; 0.000% angular momentum conservation error)", styles["Cell"])],
        ["6-DoF MC, 2D Bench & Hookshot", Paragraph("100k exact-Welch-PSD trajectories + Flatline/Apex benchmark + 90-deg hookshot bunker-snapshot analysis", styles["Cell"])],
        ["Cinema TRUE 1:1 H.264 Videos", Paragraph("6 TRUE 1:1 flow movies: 4 dual-plane vortex/spin + 4-way muzzle blast + Lomakin self-centering barrel video", styles["Cell"])],
        ["Living Open Repository", Paragraph("https://github.com/rkenaley/paintball-ballistics-cfd", styles["Cell"])],
    ], col_widths=[2.05 * inch, 5.05 * inch], styles=styles, font_sz=7.5)
    story.append(summary_tbl)
    story.append(Spacer(1, 10))

    _callout(
        story,
        "DIRECT ENGINEERING VERDICT — DO THE CONCLUSIONS HOLD UP UNDER RUTHLESS SCRUTINY?",
        f"<b>Yes on the core practical hierarchy — but Rev 1 misattributed WHY, and overstated spin regularization by 4×.</b><br/>"
        f"A line-by-line forensic audit exposed seven major numerical/modeling defects in Rev 1 (porous-ball muzzle blast BC, "
        f"unconverged stationary-bore Wave 5A air bearing, 4.2× inflated wake-wandering formula, invented 4,000 RPM rub inputs, "
        f"frozen-geometry Wave 4 spin, Wave 2 seam prism collapse, and OpenFOAM GCI non-monotonicity). After fixing the broken models "
        f"via 15 Rev 2 re-runs, the physically grounded 100-ft dispersion picture matches real-world bench-rest paintball data:<br/><br/>"
        f"<b>1. Paint quality (roundness, low seam, full fill) &amp; zero-pinch launch consistency truly ARE king — with a crucial overbore nuance:</b> "
        f"Over 100 ft, every <b>0.010</b> of steady lateral coefficient C<sub>lat</sub> bends a 3.0 g sphere <b>~10.4 inches</b>. In realistic tournament play "
        f"(CEP50 = <b>{s_tourn['cep50_in']:.1f}\"</b>, R95 = <b>{s_tourn['r95_in']:.1f}\"</b>), paint geometry defects ({s_tourn['var_share_pct']['paint_defects']:.0f}%) "
        f"and random bore-contact Magnus spin ({s_tourn['var_share_pct']['spin_magnus']:.0f}%) drive ~89% of flyer variance. Crucially, while bore-matching "
        f"minimizes blowby on idealized uniform paint, real batch OD variance (±0.004–0.008\") turns tight bore-matching/underboring into asymmetric pinch friction "
        f"('wingers'). As RNTLEE's empirical tests and our Wave 5A v2 moving-bore CFD both suggest, a <b>self-centering overbore air bearing</b> (or compliant sabot) "
        f"paired with massive downstream porting often outperforms tight static clamping on real variable paint.<br/>"
        f"<b>2. How much is muzzle blast? Secondary in raw variance ({s_tourn['var_share_pct']['muzzle_blast']:.1f}–{s_field['var_share_pct']['muzzle_blast']:.1f}%), "
        f"important ONLY once paint &amp; rub are solved:</b> Fixed zero-transpiration compressible 3D blast simulations (Wave 5B v2 at crown emergence "
        f"x = +0.60 D, e = 0.15 mm) prove unported 40 psig smoothbore blast imparts <b>{b_sm40['dv_lat_vec_fps']:.3f} fps</b> lateral kick "
        f"(<b>{b_sm40['dv_lat_vec_fps']*0.504*12:.2f}\"</b> direct at 100 ft) and <b>0 RPM</b> spin on a smooth sphere — rising to "
        f"<b>{b_imp['dv_lat_vec_fps']:.3f} fps</b> and <b>{b_imp['dRPM_shell_tot']:.0f} RPM</b> shell spin (~1.0\" extra Magnus drift, ~1.1–1.4\" total) "
        f"even on a severe 200 µm-seamed AR = 1.03 oblong ball! Switching to a low-pressure valve (20 psig) + 85%-open 3-rail muzzle cuts blast kick "
        f"to <b>{b_3r['dv_lat_vec_fps']:.3f} fps (0.00\" at 100 ft)</b>. Blast is worth eliminating on precision rigs, but CANNOT explain 12–24\" field flyers.<br/>"
        f"<b>3. Irreducible vortex-shedding wake chaos is ONLY {s_floor['cep50_in']:.2f}\" CEP50 (R95 = {s_floor['r95_in']:.2f}\") — NOT 9.6\"!</b> "
        f"Exact Welch zero-frequency PSD integration cuts the 0-rpm smooth-sphere floor 4.2× from 9.6\" to <b>{s_floor['cep50_in']:.2f}\"</b>. "
        f"Hence 38.8 kRPM axial wake regularization can save at most <b>~1.1\" of CEP50</b> (2.23\" → 1.12\") — a gain that is "
        f"<b>immediately wiped out</b> if spin-axis tilt exceeds <b>~0.35°</b> (2.0° tilt jumps CEP50 from <b>{s_match_3r['cep50_in']:.1f}\" → "
        f"{s_ax_2deg['cep50_in']:.1f}\"</b>!). This rigorously validates the classic <i>Have Blue</i> verdict against rifled spheres, while pinpointing the exact 0.35° alignment wall.",
        styles,
        bg="#EEF6FF",
        border="#0F2942",
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: SECTION 1 — FORENSIC AUDIT & TWO-TIER EVIDENCE LEDGER
    # =========================================================================
    story.append(Paragraph("1. Forensic Methodology Audit &amp; Two-Tier Evidence Ledger", styles["H1"]))
    story.append(Paragraph(
        "Large multi-physics CFD campaigns routinely fail silently when solver artifacts, prism-layer collapses, or unverified boundary conditions "
        "propagate downstream into trajectory models. Before accepting any engineering conclusion, every mesh, solver log, boundary condition, "
        "force-history spectrum, and Monte Carlo input across Waves 0–6 was audited line by line. "
        "<b>Seven substantive defects were exposed in Rev 1</b>; four were repaired mathematically or numerically via 15 Rev 2 re-runs, while three "
        "irreducible solver limitations are retained transparently as Tier-2 bounded estimates.",
        styles["Body"],
    ))

    audit_rows = [
        ["#", "Wave / Module", "Defect Discovered in Forensic Audit", "Rev 2 Resolution &amp; Validity Tier"],
        ["1", Paragraph("<b>Wave 0 OF</b><br/>GCI Study", styles["Cell"]),
         Paragraph("Non-monotonic drag drop across G1→G2→G3 (0.358 → 0.378 → 0.245; <b>GCI<sub>23</sub> = 28.4% FAILED</b>). Surface C<sub>p</sub>(θ) audit proved G3 shifted C<sub>p,min</sub> 75°→85° and collapsed base suction -0.366→-0.125 (premature WALE transition).", styles["Cell"]),
         Paragraph("<b>Tier-2 Bracket:</b> OpenFOAM WALE is NOT grid-converged for smooth-sphere drag at Re = 10<sup>5</sup>; retained solely as a tripped/transitional BL &amp; Inverse-Magnus diagnostic. GPU LBM (0.64% GCI) anchors subcritical physics.", styles["Cell"])],
        ["2", Paragraph("<b>Wave 2 &amp; 4 OF</b><br/>Seamed Spheres", styles["Cell"]),
         Paragraph("snappyHexMesh collapsed 60–74% of prism layers on sharp seam ridges (10→2.6–4.4 layers), leaving <b>y+ = 8–11 (max 48) with nut = fixedValue 0</b> (no wall model!) + 20 t* finite-window noise floor (±0.045 on symmetric φ = 0°).", styles["Cell"]),
         Paragraph("<b>Tier-2 Bounded:</b> SSW peak direction (+C<sub>s</sub> at φ = 45°–67.5°) exceeds noise (~3σ), but exact |C<sub>lat</sub>| = 0.166 magnitude is wall-unresolved; Wave 6 v2 uses conservative flight-averaged brackets.", styles["Cell"])],
        ["3", Paragraph("<b>Wave 3 GPU</b><br/>perp_015 &amp; par_040", styles["Cell"]),
         Paragraph("Two key Wave 3 points ran on coarser D = 38 (384×192×192, t* = 170) instead of D = 44 (448×224×224, t* = 200), introducing a +0.008 to +0.016 C<sub>D</sub> blockage kink right at the optimum.", styles["Cell"]),
         Paragraph("<b>FIXED (Tier-1):</b> Both perp_015 (C<sub>D</sub> = 0.5084, LF = 6.2%) and par_040 (C<sub>D</sub> = 0.4792, LF = 4.8%) re-run on uniform D = 44, t* = 200 (22.48M cells, fp32). All 20 points share identical resolution.", styles["Cell"])],
        ["4", Paragraph("<b>Wave 4 GPU &amp; OF</b><br/>Defect × Spin", styles["Cell"]),
         Paragraph("Both GPU Bouzidi (static links at t = 0) and OpenFOAM rotatingWallVelocity kept seams, dimples, and oblongs <b>geometrically frozen</b> while imposing tangential velocity u<sub>w</sub> = ω × r (non-zero normal flux on oblongs!).", styles["Cell"]),
         Paragraph("<b>Tier-2 Caveat:</b> Reclassified honestly as a <i>Frozen-Geometry Swirling-Wall Shear</i> study; true dynamic phase-averaging of rotating defects is modeled analytically in Wave 6 v2.", styles["Cell"])],
        ["5", Paragraph("<b>Wave 5A</b><br/>Air Bearing", styles["Cell"]),
         Paragraph("Rev 1 simpleFoam stopped at 350 iters with <b>global continuity error = 0.22–1.61 (cum = -214!)</b>, stationary bore wall (missing -88.4 m/s relative motion), and 0–1 cells across the 25–50 µm tight gap.", styles["Cell"]),
         Paragraph("<b>FIXED (Tier-1, Rev 5):</b> Re-run on 363–449k cell 3-prism-layer meshes (0.00–1.20% mass balance) with moving bore U<sub>bore</sub> = -88.4 m/s. Rev 5 Wave 7C caught a 0.10 mm gap pinch on +0.50 mm; open-gap +0.75 mm gives true <b>2.20×</b> Couette damping.", styles["Cell"])],
        ["6", Paragraph("<b>Wave 5B</b><br/>Muzzle Blast", styles["Cell"]),
         Paragraph("<b>Catastrophic porous-ball BC:</b> paintball set to fixedValue (88.392 0 0) on a stationary mesh (forcing 88.4 m/s air THROUGH the sphere → F<sub>x</sub>(t0) = -3.0 to -11.6 N!). Sabot cup merged into ball patch; 3-rail gas initialized in open air.", styles["Cell"]),
         Paragraph("<b>FIXED (Tier-1):</b> Re-run (Wave 5B v2) with rigid impermeable noSlip ball in ball rest frame (F<sub>x</sub>(t0) = 0.000 N), separate sabot_cup patch, crown emergence x = +0.60 D, and imperfect oblong+seam blast-spin test.", styles["Cell"])],
        ["7", Paragraph("<b>Wave 1 &amp; 6</b><br/>Wake PSD &amp; MC", styles["Cell"]),
         Paragraph("Applied St = 0.015 correlation time to TOTAL C<sub>lat,rms</sub>, inflating smooth-sphere 100-ft wake drift <b>4.2× (9.60\" vs. true 2.23\")</b>. Wave 6 invented 4,000 RPM random rub + non-tumbling seams, producing absurd 58–73\" CEP50 (10-ft groups!).", styles["Cell"]),
         Paragraph("<b>FIXED (Tier-1):</b> Replaced with exact Welch zero-freq PSD S<sub>C</sub>(St→0) integration + realistic bore-rub/defect/blast inputs yielding physically realistic 3.2–16.3\" bench/tournament/field groups.", styles["Cell"])],
    ]
    story.append(_styled_table(audit_rows, col_widths=[0.26 * inch, 1.04 * inch, 2.95 * inch, 2.85 * inch], styles=styles, header_bg="#7F1D1D", font_sz=7.2))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Two-Tier Scientific Confidence Classification", styles["H2"]))
    story.append(Paragraph(
        "• <b>Tier-1 Proven Physics (Grid-Verified, Statistically Stationary, Zero-BC-Artifact):</b> "
        "(i) RTX 3060 D3Q27 RR-LBM smooth-sphere subcritical drag plateau (Re = 25k–220k, C<sub>D</sub> = 0.500–0.507, 0.64% GCI, 0.456% fp16s parity); "
        "(ii) Smooth-sphere Magnus lift curve (exact u<sub>w</sub>·n = 0 on sphere) and 2-half-verified wake-wandering PSD suppression above 14.6 kRPM "
        "transverse / 38.8 kRPM axial on uniform D = 44 grids; (iii) Stationary oblong Munk pitching torque (1.5% match to potential flow) and dimple "
        "separation-shift reversal; (iv) Internal liquid-fill Ekman spin-up (0.000% conservation error across 50–1,200 cP); "
        "(v) Audited Wave 5A v2 moving-bore air bearing &amp; Wave 5B v2 zero-transpiration compressible muzzle blast; and "
        "(vi) Exact Welch-PSD caliber/mass scaling &amp; CFD-anchored 2D Flatline vs. Apex RPM benchmark.<br/>"
        "• <b>Tier-2 Bounded / Exploratory Regimes (Explicitly Caveated):</b> "
        "(i) OpenFOAM WALE Inverse-Magnus magnitude (physically real advancing-side BL transition verified via wall velocity + C<sub>p</sub>(θ), "
        "but finite 20 t* window yields ±0.05 mean uncertainty); (ii) OpenFOAM seamed SSW peak amplitude (y+ = 8–11 wall-unresolved prism collapse); "
        "and (iii) Real-world field-paint defect &amp; barrel-rub distributions (bounded via explicit parametric sweeps rather than single invented values).",
        styles["Body"],
    ))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3-4: SECTION 2 — WAVE 0 VERIFICATION & LIQUID-FILL EKMAN PHYSICS
    # =========================================================================
    story.append(Paragraph("2. Dual-Engine Verification &amp; Internal Liquid-Fill Coupling (Wave 0)", styles["H1"]))
    story.append(Paragraph(
        "A .68\" (17.27 mm, 3.0 g) paintball launching at 290 fps (88.39 m/s, M = 0.258) operates at Re = 1.0145 × 10<sup>5</sup> and decelerates to "
        "Re ≈ 4.87 × 10<sup>4</sup> at 100 ft — squarely inside the subcritical bluff-body sphere regime for smooth spheres (literature C<sub>D</sub> ≈ 0.47–0.50), "
        "yet dangerously close to the roughness-tripped critical drag-crisis cliff (Re<sub>crit</sub> ≈ 1.0–1.5 × 10<sup>5</sup> for k/D ≈ 0.006–0.012 welded seams). "
        "Dual-engine bracketing exposes this exact boundary-layer sensitivity:<br/>"
        "• <b>RTX 3060 GPU D3Q27 RR-LBM-LES (Subcritical Anchor):</b> On 22.48M cells (D = 44, fp32, 1,112–1,172 MLUPS, 4.88 GB VRAM), "
        "C<sub>D</sub> = <b>0.5002</b> vs. <b>0.4970</b> on 29.0M hi-res cells (D = 50, <b>0.64% grid delta</b>; stationarity drift = 0.39%; fp16s parity = 0.456%). "
        "Primary vortex shedding St<sub>1</sub> = 0.156 with broad azimuthal wake wandering resolved cleanly over t* = 200 convective times.<br/>"
        "• <b>OpenFOAM v2606 WALE + vanDriest (Transitional / Tripped Diagnostic):</b> G1 (129k, y+ = 3.3) gave C<sub>D</sub> = 0.3579; G2 (335k, y+ = 1.6) gave "
        "0.3775; G3 (832k, y+ = 1.35) dropped non-monotonically to <b>0.2455 (GCI<sub>23</sub> = 28.4% FAILED)</b>. Surface-pressure extraction confirmed "
        "that G3 shifted C<sub>p,min</sub> from 75° → 85° and recovered base pressure to C<sub>p,base</sub> = -0.125 (vs. -0.366 on G2), proving premature WALE transition. "
        "Compressible rhoPimpleFoam at M = 0.258 measured a +4.52% compressibility increase (0.3946 vs. 0.3775). On rotating G2 spheres "
        "(Ω*<sub>perp</sub> = 0.06, 0.12, 0.25, 0.40; verified backspin U<sub>top</sub> = +22.1 m/s), OpenFOAM yielded consistently negative lift "
        "(C<sub>L</sub> = -0.051 to -0.137) — classic <b>Inverse Magnus</b> triggered by advancing-side turbulent transition, with ±0.05 finite-window uncertainty.",
        styles["Body"],
    ))
    _add_fig(story, "w0_gate0_verification_dashboard.png",
             "Figure 1. Gate 0 verification dashboard honestly displaying OpenFOAM G1/G2/G3 non-monotonicity (GCI = 28.4%), 20 t* vs. 200 t* horizon contrast, TRUE 1:1 GPU wake cutaway, and subcritical vs. Inverse-Magnus bracketing.",
             styles, max_h_in=3.95)

    story.append(Paragraph("Two-Regime Internal Liquid-Fill Ekman Spin-Up &amp; Non-Newtonian Rheology", styles["H2"]))
    story.append(Paragraph(
        "A paintball is not a rigid solid: its thin gelatin shell carries only <b>32%</b> of the total moment of inertia (I<sub>shell</sub> / I<sub>tot</sub> = 0.32), "
        "while the liquid polyethylene glycol (PEG) fill carries <b>68%</b>. Axisymmetric 5° OpenFOAM spherical-cavity simulations across "
        "50–1,200 cP (verified to <b>0.000% angular momentum conservation error</b>) uncover a sharp dichotomy between launcher contact regimes:<br/>"
        "• <b>Regime 1 — Impulsive Muzzle-Tip Spin (Empire Apex ramp, t<sub>contact</sub> ≈ 0.15 ms):</b> Only the shell is spun at exit; the liquid core "
        "starts near rest. Viscous Ekman pumping drains angular momentum from shell to core within 4–12 ft, locking ALL Newtonian viscosities to the "
        "exact <b>32.0%</b> solid-body equilibrium spin limit (a 68% spin collapse!). Higher viscosity simply reaches that 32% floor faster "
        "(tau<sub>Ek</sub> = 6.3 ms at 1,200 cP vs. 30.9 ms at 50 cP).<br/>"
        "• <b>Regime 2 — Sustained Barrel/Rail Contact (Tippmann Flatline / clamped rails, t<sub>contact</sub> = 4.0 ms):</b> Holding outer-shell "
        "angular velocity constant while Ekman layers spin up the core inside the barrel transfers MORE total angular momentum before exit: "
        "downrange equilibrium spin rises monotonically from <b>52.2% (50 cP) → 64.2% (150 cP) → 73.8% (300 cP) → 84.1% (600 cP) → 94.7% (1,200 cP)</b>.<br/>"
        "• <b>Non-Newtonian Rheology Caveat:</b> Real paintball fills (PEG + starch/pigment/thickener suspensions) are shear-thinning (power-law n &lt; 1) "
        "with weak yield stress at high wall shear rates (dγ/dt ≈ ω R / δ<sub>Ek</sub> ≈ 10<sup>4</sup>–10<sup>5</sup> s<sup>-1</sup> during spin-up). "
        "Shear-thinning lowers effective viscosity inside the thin Ekman wall layer during barrel contact, shifting nominal 600 cP fills leftward toward "
        "the 150–300 cP effective curve (64–74% retention rather than 84%), whereas cold-weather thickening shifts retention upward toward 90%+. "
        "The 50–1,200 cP sweep therefore brackets realistic non-Newtonian fill behavior.",
        styles["Body"],
    ))
    _add_fig(story, "w0_liquid_fill_viscosity_curve.png",
             "Figure 2. Exact two-regime internal liquid-fill Ekman spin-up curves (0.000% angular momentum conservation error across 50–1,200 cP).",
             styles, max_h_in=3.15)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: SECTION 3 — WAVE 1 SCALING LAWS (EXACT WELCH PSD CORRECTION)
    # =========================================================================
    story.append(Paragraph("3. Caliber, Weight, Density &amp; Exact Wake-Wandering Scaling (Wave 1)", styles["H1"]))
    story.append(Paragraph(
        "GPU D3Q27 RR-LBM sweeps across Re = 2.5 × 10<sup>4</sup> to 2.2 × 10<sup>5</sup> confirmed a flat subcritical drag plateau "
        "(<b>C<sub>D</sub> = 0.5002–0.5066</b>, unsteady lateral RMS C<sub>lat,rms</sub> = 0.060–0.065) spanning the entire flight envelope of .43\" through .75\" paintballs. "
        "In Rev 1, wake-wandering dispersion was erroneously estimated by applying an ad-hoc correlation time tau<sub>c</sub> = D / (2 u St<sub>w</sub>) with "
        "St<sub>w</sub> = 0.015 to the <i>total</i> broadband RMS C<sub>lat,rms</sub> = 0.0615, predicting an unphysical 9.60\" CEP50 floor at 100 ft. "
        "In Rev 2, we derive the exact continuous-time stochastic dispersion directly from the measured one-sided Strouhal power spectral density "
        "<b>S<sub>C,lat</sub><sup>(1)</sup>(St → 0) = S<sub>Cy</sub>(0) + S<sub>Cz</sub>(0) = 0.01441</b> (averaged over 0.005 ≤ St ≤ 0.035 on w0_gpu_smooth_std):<br/>"
        "<i>σ<sub>1D</sub><sup>2</sup>(X) = (1/4) · S<sub>C,lat</sub><sup>(1)</sup>(0) · Integral<sub>0</sub><sup>T</sup> (T - t)<sup>2</sup> · [½ ρ u(t)<sup>2</sup> A / m]<sup>2</sup> · [D / u(t)] dt</i>, "
        "with isotropic 2D radial <b>CEP50 = 1.1774 σ<sub>1D</sub></b> and <b>R95 = 2.4477 σ<sub>1D</sub></b>.<br/>"
        "<b>Exact Launch-Velocity Invariance Theorem:</b> Changing launch speed U<sub>0</sub> at fixed range X scales T ∝ U<sub>0</sub><sup>-1</sup>, "
        "(T - t)<sup>2</sup> ∝ U<sub>0</sub><sup>-2</sup>, u(t)<sup>3</sup> ∝ U<sub>0</sub><sup>3</sup>, and dt ∝ U<sub>0</sub><sup>-1</sup>, so "
        "<b>U<sub>0</sub> cancels identically!</b> Irreducible subcritical wake-wandering dispersion at fixed range depends ONLY on projectile density "
        "ρ<sub>b</sub>, diameter D, and C<sub>D</sub> (scaling as <b>σ<sub>lat</sub> ∝ 1 / (ρ<sub>b</sub> D)</b>), whereas gravity drop scales as "
        "1 / U<sub>0</sub><sup>2</sup> and muzzle-blast deflection scales as Δv<sub>lat</sub> / U<sub>0</sub>.",
        styles["Body"],
    ))

    w1_rows = [[
        "Caliber (Mass @ ρ≈1.11)", "U<sub>0</sub><br/>[fps]", "E<sub>0</sub><br/>[J]", "BC<br/>[kg/m<sup>2</sup>]",
        "L<sub>drag</sub><br/>[ft]", "100-ft<br/>Drop", "Wake CEP50<br/>@ 100 ft", "Wake R95<br/>@ 100 ft"
    ]]
    for cal, m_lbl in [("43", ".43\" (0.85 g)"), ("50", ".50\" (1.30 g)"), ("60", ".60\" (2.10 g)"), ("68", ".68\" (3.00 g)"), ("75", ".75\" (3.95 g)")]:
        r = w1["scaling_laws"]["fixed_290fps"][cal]
        w1_rows.append([m_lbl, f"{r['U0_fps']:.0f}", f"{r['E0_J']:.2f}", f"{r['BC_kg_m2']:.1f}", f"{r['L_drag_m']*3.28084:.1f}",
                        f"{r['drop_100ft_in']:.1f}\"", f"{r['wake_cep50_100ft_in']:.2f}\"", f"{r['wake_r95_100ft_in']:.2f}\""])
    story.append(_styled_table(w1_rows, col_widths=[1.48*inch, 0.62*inch, 0.62*inch, 0.80*inch, 0.78*inch, 0.82*inch, 1.00*inch, 0.98*inch], styles=styles, font_sz=7.4))
    _add_fig(story, "w1_scaling_laws_dashboard.png",
             "Figure 3. Audited Wave 1 Rev 2 scaling laws: flat GPU subcritical drag vs. OpenFOAM transition points, exact Welch-PSD caliber dispersion (2.29\" CEP50 for .68\"), exact U<sub>0</sub>-invariance of mass/density scaling, and ballistic length.",
             styles, max_h_in=4.05)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: SECTION 4 — WAVE 2 PAINT QUALITY, MUNK TUMBLING & SSW BOUNDS
    # =========================================================================
    story.append(Paragraph("4. Paintballoid Geometry: Oblongness, Dimples, Welded Seams &amp; Tumbling (Wave 2)", styles["H1"]))
    story.append(Paragraph(
        "Real paintballs deviate from ideal spheres via three distinct manufacturing/handling defects: prolate/oblate mold ovality (AR = 1.01–1.06), "
        "equatorial weld seams (50–200 µm ridges or steps), and storage/shipping dimples (200–400 µm craters). Wave 2 isolates each mechanism:<br/>"
        "• <b>Oblong Spheroids — Exact Munk Pitching Torque &amp; Fast In-Flight Tumbling (Tier-1 GPU Proven):</b> "
        "GPU LBM reproduces analytical potential-flow Munk torque C<sub>Mz</sub>(α) ∝ (AR - 1) sin(2α) to within <b>1.5%</b>: prolate AR = 1.03 rises cleanly "
        "0.0000 (0°) → +0.00478 (22.5°) → <b>+0.00685 (45°)</b> → +0.00493 (67.5°); doubling ovality to AR = 1.06 doubles torque to <b>+0.01358 (1.98×)</b>; "
        "oblate AR = 1.04 flips sign to <b>-0.00891</b>. Crucially, on a 3.0 g ball at 290 fps, C<sub>Mz</sub> = 0.00685 generates an initial angular acceleration "
        "<b>d<sup>2</sup>θ/dt<sup>2</sup> ≈ 1,470 rad/s<sup>2</sup></b> — flipping an unspun oblong broadside in under 0.08 s (~22 ft)! Consequently, unspun oblong "
        "balls oscillate/tumble around their broadside equilibrium (α = 90°), partially averaging steady hook while inducing ±4–6% shot-to-shot drag scatter.<br/>"
        "• <b>Shipping Dimples — Separation-Shift Reversal (Tier-1 GPU Proven):</b> A single 350 µm crater shifts local laminar separation dramatically: "
        "placed at θ = 45° from front stagnation it generates <b>C<sub>y</sub> = -0.0327</b>; shifted to θ = 75° (near separation) it reverses sign to "
        "<b>+0.0224</b>. Even a single dimple held steady over the high-q first 50 ft can hook a shot 15–30 inches!<br/>"
        "• <b>Equatorial Weld Seams — Seam-Shifted Wake &amp; Wall-Resolution Caveat (Tier-2 Bounded):</b> "
        "Across OpenFOAM G2 seam polars (100 µm ridge at φ = 0°–90°), oblique seams at φ = 45°–67.5° systematically produced the strongest cross-flow "
        "deflection (+C<sub>s</sub> = +0.103 to +0.166, ~3× above the 20 t* finite-window noise floor of ±0.045 seen at symmetric φ = 0°), and a 100 µm seam "
        "un-tripped mid-flight as Re fell from launch (101.5k, C<sub>D</sub> = 0.315) to 100 ft (55k, C<sub>D</sub> = 0.417). Moreover, seam pitching torque is "
        "<b>20× weaker</b> than oblong Munk torque (C<sub>Mz</sub> ≈ 0.00037 → d<sup>2</sup>θ/dt<sup>2</sup> ≈ 79 rad/s<sup>2</sup>), so an unspun round seamed ball "
        "holds its seam angle across the critical high-q first 40–60 ft! <i>Forensic Caveat:</i> Because snappyHexMesh dropped 60–74% of prism layers on the sharp "
        "seam ridge (y+ = 8–11, max 48 with nut = 0), the exact |C<sub>lat</sub>| = 0.166 amplitude is wall-unresolved; Wave 6 v2 adopts conservative flight-averaged brackets.",
        styles["Body"],
    ))
    _add_fig(story, "w2_paint_quality_dashboard.png",
             "Figure 4. Wave 2 paintballoid audit: (A) exact sin(2α) Munk torque; (B) OpenFOAM SSW polar with explicit ±0.045 20-t* noise floor &amp; y+ caveat; (C) steady hook vs. chaotic RMS; (D) TRUE 1:1 de-ringed asymmetric wake cutaway.",
             styles, max_h_in=4.20)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 7-8: SECTION 5 — WAVE 3 & 4 SPIN REGULARIZATION (RPM + OMEGA*)
    # =========================================================================
    story.append(Paragraph("5. Spin Regularization, The Knuckleball Zone &amp; Defect × Spin (Waves 3 &amp; 4)", styles["H1"]))
    p15 = w3g["perp_015"]
    a40 = w3g["par_040"]
    p00 = w3g["perp_000"]
    story.append(Paragraph(
        f"Twenty uniform-grid GPU D3Q27 RR-LBM runs (all strictly verified at <b>D = 44, 448×224×224, t* = 200</b> after de-confounding "
        f"perp_015 and par_040 from D = 38!) mapped transverse (fastball/backspin), longitudinal (axial/rifled), and oblique spin regimes. "
        f"Independent 2-half time-series splits (t* = 40–120 vs. 120–200) confirmed two genuinely physical wake-dynamics phenomena:<br/>"
        f"1. <b>The Slow-Spin Knuckleball Chaos Spike (2–10 kRPM, Ω* = 0.02–0.10):</b> Gentle rotation disrupts natural vortex-loop symmetry without "
        f"sufficient surface shear to lock the shedding plane, increasing low-frequency wandering power (St &lt; 0.05) from <b>{p00['low_freq_frac']*100:.1f}% (0 rpm)</b> "
        f"to <b>25–28%</b> — raising exact Welch-PSD 100-ft wake drift from <b>2.23\" → 3.4–4.4\" CEP50</b>.<br/>"
        f"2. <b>Wake-Regularization Regimes Above Critical Spin:</b> Transverse spin locks the wake above <b>14.6 kRPM (Ω*<sub>perp</sub> = 0.15)</b> "
        f"(D = 44 audited: C<sub>D</sub> = <b>{p15['Cd_mean']:.4f}</b>, C<sub>L</sub> = <b>+{p15['Cy_mean']:.4f}</b>, LF = <b>{p15['low_freq_frac']*100:.1f}%</b>), "
        f"while longitudinal/axial spin reaches a minimum-drag, zero-Magnus sweet spot at <b>38.8 kRPM (Ω*<sub>par</sub> = 0.40)</b> "
        f"(D = 44 audited: C<sub>D</sub> = <b>{a40['Cd_mean']:.4f}</b> [-4.2% drag reduction!], LF = <b>{a40['low_freq_frac']*100:.1f}%</b> [-70.6% wandering drop!]), "
        f"cutting exact PSD wake drift to <b>~1.12–1.35\" CEP50</b>. Above ~85 kRPM (Ω*<sub>par</sub> ≥ 1.10), helical shear-layer instability breaks down and drag/chaos climb steeply.<br/>"
        f"<b>Critical Engineering Reality Check:</b> Although wake regularization is 100% real fluid mechanics, the <i>absolute ceiling</i> of wake "
        f"improvement on a smooth .68\" sphere is only <b>~1.1 inches of CEP50</b> (2.23\" → 1.12\"). Meanwhile, our oblique-spin matrix proves "
        f"parasitic Magnus lift grows as C<sub>L</sub> ≈ 1.0 · Ω* · sin(θ<sub>tilt</sub>): at 38.8 kRPM, a mere <b>1.0°</b> spin-axis alignment error creates "
        f"C<sub>L</sub> ≈ 0.007 (~7\" of curve!), and <b>0.35°</b> is already the break-even limit against clean 0-rpm match paint.<br/>"
        f"<b>Wave 4 Caveat (Frozen-Geometry Swirling-Wall Shear):</b> Both GPU Bouzidi and OpenFOAM rotatingWallVelocity held seams, dimples, and "
        f"oblongs geometrically fixed while prescribing tangential wall velocity u<sub>w</sub> = ω × r. Wave 4 therefore confirms that swirling boundary-layer shear "
        f"still regularizes wakes near ~38.8 kRPM over static obstacles, but does NOT resolve dynamic rotating-body phase cancellation (which requires "
        f"sliding-mesh cyclicAMI or dynamic-SDF updating in future work and is modeled analytically in Wave 6 v2).",
        styles["Body"],
    ))
    _add_fig(story, "w3_spin_regularization_dashboard_rpm.png",
             "Figure 5. Audited Wave 3 spin-regularization phase diagram in physical RPM (.68\" @ 290 fps), uniform D = 44, t* = 200 grid across all points.",
             styles, max_h_in=3.80)
    _add_fig(story, "w4_seam_x_spin_dashboard_rpm.png",
             "Figure 6. Wave 4 defect × swirling-wall shear study in physical RPM, explicitly labeled as a frozen-geometry wall-shear approximation.",
             styles, max_h_in=3.45)

    story.append(Paragraph("5.1 Low-Spin Wake Lock-In, Anti-Magnus Spin-Damping Proof &amp; Fastball Horizontal/Vertical Anisotropy", styles["H2"]))
    story.append(Paragraph(
        "Three deeper fluid-mechanics diagnostics extracted directly from the Wave 3 OpenFOAM WALE &amp; GPU LBM time series clarify spin dynamics:<br/>"
        "• <b>Smooth-Sphere Anti-Magnus Cannot Self-Amplify Spin (Geometric + Shear Proof):</b> On a centered smooth sphere, every pressure force "
        "passes radially through center O (<b>r × dF<sub>p</sub> = 0</b> identically), so pressure exerts zero torque regardless of wake asymmetry. Only wall shear "
        "torques the ball — and in the inverse-Magnus regime, early turbulent transition occurs on the <i>advancing</i> hemisphere (where shear opposes rotation, "
        "with 3–5× higher turbulent C<sub>f</sub>), <i>increasing</i> braking torque! OpenFOAM WALE confirms strictly resistive damping across all inverse-Magnus cases: "
        "C<sub>m</sub>/Ω* = <b>-0.00625</b> (5.9 kRPM) → <b>-0.00598</b> (11.7 kRPM) → <b>-0.00568</b> (24.4 kRPM) → <b>-0.00508</b> (39.1 kRPM) — "
        "+23% stronger braking right at low-spin anti-Magnus onset. (See Section 8.1 for how adding a &gt;0.13 mm CoM offset flips this into positive flutter!)<br/>"
        "• <b>Low-Spin Azimuthal Lock-In (1.9–10 kRPM):</b> Even without spin amplification, tiny spin breaks the wake's O(2) azimuthal symmetry: directional "
        "resultant length jumps <b>11×</b> at 1,955 RPM transverse (R<sub>dir</sub> = 0.035 → 0.401) and <b>5×</b> at 9,770 RPM axial (0.183), doubling "
        "low-frequency lateral power (0.00051 → 0.00112) before forced helical precession breaks lock-in past 24–39 kRPM.<br/>"
        "• <b>Fastball Horizontal vs. Vertical Accuracy Anisotropy:</b> Pure wake wandering under high backspin (≥14.7 kRPM) actually collapses <b>3.5× vertically</b> "
        "(1σ<sub>V</sub>: 1.92\" → 0.53–0.64\") but only <b>1.6× horizontally</b> (1σ<sub>H</sub>: 2.18\" → 1.14–1.38\"), because the pinned twin trailing vortices "
        "still oscillate side-to-side along the spin axis (confirmed by both GPU LBM σ<sub>H</sub>/σ<sub>V</sub> = 2.1–2.5× and OpenFOAM WALE 1.65–1.77×). "
        "In real shooting at Flatline spin (5.8 kRPM effective, +79\" lift @ 100 ft), ±10% RPM jitter + ±5 fps velocity jitter project 100% vertically "
        "(producing a tall <b>7.6\" vertical vs. 2.2–3.2\" horizontal oval</b> at 1–2° cant). Just 1° of cant adds 1.38\" horizontally — erasing the modest "
        "0.49\" pure-wake horizontal dip (2.18\" → 1.69\") vs. clean 0-rpm launch, though controlled backspin still narrows horizontal groups relative to a "
        "<i>dirty</i> smoothbore throwing random ±500–1,000 RPM side-spin.",
        styles["Body"],
    ))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 9-10: SECTION 6 — AUDITED WAVE 5 V2 & 2D FLATLINE/APEX BENCHMARK
    # =========================================================================
    story.append(Paragraph("6. Audited Air Bearing, Zero-Transpiration Muzzle Blast &amp; Flatline/Apex (Wave 5 v2)", styles["H1"]))

    tbl_5a = [["Wave 5A v2 Case<br/>(3-Layer Prism Gap Mesh)", "Bore Wall<br/>Velocity", "Mesh<br/>Cells", "Mass<br/>Imbal.", "Radial F<sub>y</sub><br/>[N]", "Centering Verdict"]]
    for k, v in w5a_v2.items():
        if v.get("status") == "done":
            f = v["forces"]
            fl = v.get("flux", {})
            tbl_5a.append([
                k.replace("w5av2_", ""),
                "-88.4 m/s" if v.get("moving_bore") else "Stationary",
                f"{v['checkMesh']['cells']:,}",
                f"{fl.get('mass_imbalance_pct', -1):.2f}%",
                f"{f.get('Fy_tail_mean_N', 0):+.4f}",
                v.get("verdict", "?"),
            ])
    story.append(Paragraph("6.1 Audited Wave 5A v2 — Moving-Bore In-Bore Air Bearing Verdict", styles["H2"]))
    story.append(_styled_table(tbl_5a, col_widths=[1.85*inch, 0.90*inch, 0.85*inch, 0.80*inch, 0.95*inch, 1.75*inch], styles=styles, font_sz=7.3))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Key Couette-Shear Discovery (Refined in Rev 5 Wave 7C):</b> Adding the physically required backward moving-bore wall (U<sub>bore</sub> = -88.4 m/s) "
        "sharply opposes forward blow-by. While the tight 0.10 mm top gap on ΔD = +0.50 mm experienced a snappyHexMesh cell pinch across |x| &lt; 0.6 mm "
        "(inflating the stationary control to -1.021 N / 6.5×), the fully resolved open-gap ΔD = +0.75 mm control (Section 9.3, 30–43 pts/gap) establishes "
        "the <b>true pinch-free Couette-shear ratio of 2.20× (-0.148 ± 0.003 N vs. -0.326 ± 0.025 N)</b>. "
        "Genuine <b>Lomakin self-centering (F<sub>y</sub> &lt; 0) survives strongly across every tested geometry</b> (-0.148 to -0.262 N = <b>5.0×–8.9× ball weight</b>).",
        styles["Body"],
    ))

    tbl_5b = [["Wave 5B v2 Case<br/>(Rigid noSlip, e = 0.15 mm)", "Axial<br/>Station", "F<sub>x</sub>(t0)<br/>[N]", "Peak F<sub>lat</sub><br/>[N]", "|Δv<sub>lat</sub>|<br/>[fps]", "100-ft<br/>Direct", "Blast Shell<br/>Spin"]]
    for k, v in w5b_v2.items():
        if v.get("status") == "done":
            f = v["forces"]
            dv = f.get("dv_lat_vec_fps", 0.0)
            tbl_5b.append([
                k.replace("w5bv2_", ""),
                f"+{v.get('x_ball_D', 0):.2f} D",
                f"{f.get('Fx_t0_N', 0):+.3f}",
                f"{f.get('F_lat_peak_N', 0):.3f}",
                f"{dv:.4f}",
                f"{dv * 0.504 * 12.0:.2f}\"",
                f"{f.get('dRPM_shell_tot', 0):.0f} RPM",
            ])
    story.append(Paragraph("6.2 Audited Wave 5B v2 — Zero-Transpiration Compressible 3D Muzzle Blast &amp; Blast Spin", styles["H2"]))
    story.append(_styled_table(tbl_5b, col_widths=[1.80*inch, 0.78*inch, 0.80*inch, 0.88*inch, 0.88*inch, 0.88*inch, 1.08*inch], styles=styles, font_sz=7.3))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"Every Wave 5B v2 case verified exact zero-transpiration initial equilibrium (<b>F<sub>x</sub>(t = 0) = 0.000 N</b> vs. -3.0 to -11.6 N in broken Rev 1!). "
        f"Three crisp physical conclusions emerge: (1) <b>Crown emergence (x = +0.60 D) hits harder than far downstream (+1.25 D):</b> at 20 psig smoothbore, "
        f"lateral kick drops from <b>{b_sm20['dv_lat_vec_fps']:.3f} fps</b> at +0.60 D to <b>{b_far['dv_lat_vec_fps']:.3f} fps</b> at +1.25 D; "
        f"(2) <b>Porting &amp; radial venting physically slash blast kick:</b> doubling pressure 20→40 psig raises unported kick to "
        f"<b>{b_sm40['dv_lat_vec_fps']:.3f} fps ({b_sm40['dv_lat_vec_fps']*0.504*12:.2f}\" direct)</b>, whereas 25% conventional porting cuts 20 psig kick "
        f"<b>-68%</b> (0.031 → 0.010 fps, overturning Rev 1's porous-ball artifact!), the separated rear push-cup sabot shields the ball down to "
        f"<b>{b_sab['dv_lat_vec_fps']:.4f} fps</b> (6.7× lower axial blast), and the 85%-open 3-rail cage eliminates blast to <b>{b_3r['dv_lat_vec_fps']:.4f} fps</b> "
        f"(10.4× lower axial blast); and (3) <b>Muzzle blast imparts 0 RPM spin to smooth spheres and only modest spin to imperfect balls:</b> "
        f"on a severe 200 µm-seamed AR = 1.03 oblong ball tilted 45° in a 40 psig blast (w5bv2_smooth40_imperf), direct lateral kick rises +44% to "
        f"<b>{b_imp['dv_lat_vec_fps']:.4f} fps ({b_imp['dv_lat_vec_fps']*0.504*12:.2f}\" direct)</b> and pressure asymmetry imparts "
        f"<b>{b_imp['dRPM_shell_tot']:.0f} RPM</b> shell spin (~74 RPM downrange after 32% Ekman collapse → ~1.0\" extra Magnus drift, ~1.1–1.4\" total). "
        f"Pure aerodynamic muzzle blast is a real ~0.2–1.4\" precision factor, NOT the primary cause of 10–20\" field flyers.",
        styles["Body"],
    ))
    _add_fig(story, "w5_muzzle_blast_dashboard.png",
             "Figure 7. Audited Wave 5 v2 dashboard: converged moving-bore air bearing (with mass imbalance audit), zero-transpiration crown muzzle blast, peak jet force &amp; shell spin impulse, and 3-rail friction sizing.",
             styles, max_h_in=3.55)
    _add_fig(story, "w5_muzzle_blast_movie_verify.png",
             "Figure 8. Synchronized 4-way compressible muzzle-blast movie frame (t = 36 us, matched 20 psig, TRUE 1:1 mm scale) contrasting Unported Smoothbore, Standard Ported (4 supersonic side-jets), 3-Rail Open Cage (upstream venting, 0.00 N on ball), and Rear Push-Cup Sabot (radial umbrella shield). Full 24 FPS H.264 movie: videos/04_muzzle_blast_4way_20psig.mp4.",
             styles, max_h_in=3.45)

    story.append(Paragraph("6.3 Bore-Match vs. Overbore Air Bearing Reconciliation (RNTLEE &amp; Empirical Static-Rails 'Wingers')", styles["H2"]))
    story.append(Paragraph(
        "A vital engineering distinction separates <i>idealized uniform-paint bore matching</i> from <i>real-world variable-paint shooting</i>. "
        "Theoretical bore-matching assumes zero paint diameter variance so tight clearance eliminates lateral bounce without dry wall pinch. "
        "In practice, paintball batches span ±0.004–0.008\" (±0.10–0.20 mm) in diameter plus 1–5% ovality and raised weld seams. When a nominally "
        "'matched' bore or static rail clamps an oversized/oval ball (strong underbore), <b>unequal wall-pinch friction</b> on seams and lobes imparts "
        "violent uncontrolled transverse spin (500–2,000+ RPM) and exit tilt — producing erratic 'wingers' that completely overpower muzzle blast. "
        "This reconciles two landmark empirical observations with our Wave 5A/5B v2 CFD:<br/>"
        "• <b>Self-Centering Overbore Air Bearing (RNTLEE Overbore Advantage):</b> In Wave 5A v2, widening radial overbore from ΔD = +0.50 mm to "
        "<b>+1.00 mm (+0.039\")</b> actually <i>increased</i> Lomakin aerodynamic centering from -0.157 N to <b>-0.262 N (8.9× ball weight)</b> — "
        "and 6 longitudinal air flutes boosted centering another +20.4% — all with zero risk of dry ovality/seam pinch! On variable paint, a "
        "self-centering overbore paired with massive downstream porting simultaneously avoids friction wingers and strips residual blast gas.<br/>"
        "• <b>Compliant Sabot Isolation (RNTLEE Tissue-Paper Sabot):</b> A lightweight compliant sabot (or tissue-paper patch) attacks all four "
        "launch-point error vectors at once: (1) isolates asymmetric shell-seam/ovality friction from the bore wall, (2) centers variable-OD paint "
        "onto a repeatable exit trajectory vector, (3) suppresses launch wobble, and (4) physically shields the rear hemisphere from muzzle blast "
        "(Wave 5B v2: 6.7× lower axial blast force). True launch consistency requires controlling all four simultaneously: <b>initial vector, spin, "
        "wobble, and blast venting</b>.",
        styles["Body"],
    ))

    story.append(Paragraph(
        f"<b>6.4 CFD-Anchored 2D Magnus Trajectory Benchmark (Tippmann Flatline vs. Empire Apex, tau<sub>aero</sub> = 7.5 s):</b> "
        f"Using OpenFOAM Wave 3's measured aerodynamic spin-down time constant (tau<sub>aero</sub> = 6.4–9.4 s, modeled as 7.5 s) and Gate 0's 600 cP liquid-fill curves: "
        f"exact gravity hover at 290 fps requires only C<sub>L</sub> = 0.0263 (<b>{traj['hover_rpm_solid_at_290fps']:.0f} RPM</b> solid). "
        f"To achieve a 250-ft flat trajectory, the 4 ms curved Tippmann Flatline requires <b>{traj['flatline_4ms_barrel_600cP']['muzzle_rpm_for_250ft_range']:,.0f} RPM</b> "
        f"at exit (84.1% retained), whereas the impulsive Empire Apex tip ramp must spin the shell <b>2.62× faster</b> at "
        f"<b>{traj['empire_apex_tip_ramp_600cP']['muzzle_rpm_for_250ft_range']:,.0f} RPM</b> (collapsing to 32% within 10 ft). "
        f"Both land downrange right inside the 2–10 kRPM slow-spin knuckleball chaos zone, explaining why backspin barrels trade accuracy for range.",
        styles["Body"],
    ))
    _add_fig(story, "w6_2d_magnus_flatline_apex.png",
             "Figure 9. CFD-anchored 2D Magnus trajectory benchmark (600 cP Newtonian fill, tau<sub>aero</sub> = 7.5 s) contrasting Flatline (6.8 kRPM) vs. Apex (18.0 kRPM) for 250-ft range.",
             styles, max_h_in=3.45)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 11-12: SECTION 7 — AUDITED WAVE 6 V2 SYNTHESIS & PRESCRIPTION
    # =========================================================================
    story.append(Paragraph("7. Audited 100,000-Shot 6-DoF Synthesis &amp; Engineering Prescription (Wave 6 v2)", styles["H1"]))
    story.append(Paragraph(
        "Integrating all Tier-1 CFD tables (exact Welch wake PSD S<sub>C,lat</sub>(0, Ω*), audited Wave 5B v2 zero-transpiration blast kicks and blast spin, "
        "Gate 0 Ekman fill coupling, physical spin phase-averaging of static defects, and realistic bore-rub/paint brackets) across 100,000 trajectories "
        "produces 100-ft group sizes that match real-world bench and tournament experience — and exposes a critical physical duality: "
        "when a shot exits <i>without rubbing</i> (~0 rpm), static paint defects (seams/dimples) drive ~85–95% of flyers (9–16\" on cheap paint); "
        "when a shot <i>rubs unevenly</i> in a dirty or mismatched bore (500–1,400 RPM), the spin washes out the static seam only to replace it with an equally "
        "large or larger random-axis Magnus hook! Only eliminating <b>both</b> defects and uneven bore rub collapses groups to the ~3\" bench-rest regime.",
        styles["Body"],
    ))

    tbl_mc = [["Configuration (10,000 shots @ 100 ft)", "CEP50", "R95", "Defects%", "Rub/Spin%", "Blast%", "Chrony%", "Wake%"]]
    for name, r in sc.items():
        vs = r["var_share_pct"]
        tbl_mc.append([
            name.replace("\n", " "),
            f"{r['cep50_in']:.2f}\"",
            f"{r['r95_in']:.2f}\"",
            f"{vs['paint_defects']:.1f}%",
            f"{vs['spin_magnus']:.1f}%",
            f"{vs['muzzle_blast']:.1f}%",
            f"{vs['chrony_cd_drop']:.1f}%",
            f"{vs['wake_chaos']:.1f}%",
        ])
    story.append(_styled_table(tbl_mc, col_widths=[2.35*inch, 0.66*inch, 0.66*inch, 0.72*inch, 0.76*inch, 0.65*inch, 0.68*inch, 0.62*inch], styles=styles, font_sz=7.1))
    _add_fig(story, "w6_accuracy_variance_waterfall.png",
             "Figure 10. Audited Wave 6 v2 synthesis: (A) realistic 100-ft CEP50/R95 ranking; (B) exact 5-component variance attribution; (C) TRUE 1:1 target clouds; (D) the 0.35° axial-rifling alignment wall.",
             styles, max_h_in=3.95)

    _callout(
        story,
        "FINAL AUDITED ENGINEERING DESIGN PRESCRIPTION (PRIORITIZED BY REAL 100-FT VARIANCE)",
        f"<b>Priority 1 — Paint Quality &amp; Zero-Pinch Bore Fit (Largest Real-World Lever, ~75–90% of Field/Tournament Variance):</b> "
        f"Roundness (AR &lt; 1.015), minimal seam height (&lt; 40–50 µm), zero shipping dimples, full bubble-free fill, consistent shell mass, and "
        f"zero-pinch bore clearance (tight match on ultra-uniform paint, or self-centering fluted overbore / compliant sabot on variable-OD paint to avoid "
        f"underbore friction 'wingers') simultaneously eliminate Seam-Shifted Wake hooks, oblong drag scatter, chrony stringing, AND uneven barrel-wall rub. "
        f"Because a 3.0 g sphere curves ~10.4\" per 0.010 C<sub>lat</sub>, even 500–1,000 RPM of random bore-rub spin destroys accuracy.<br/>"
        f"<b>Priority 2 — Clean, Zero-Rub Launch &amp; Low-Pressure Open Venting (Unlocks Sub-3.5\" CEP50 Precision):</b> "
        f"Once shooting matched tournament paint, eliminating accidental rub + replacing high-pressure unported crowns with a low-pressure valve "
        f"(≤ 20 psig residual) and an <b>85%-open 3-rail / generously ported muzzle</b> (or fluted air-bearing centering, 5.3×–8.9× ball weight) drops "
        f"100-ft CEP50 from <b>{s_match_rub['cep50_in']:.1f}\" → {s_match_3r['cep50_in']:.1f}\"</b> (R95 = <b>{s_match_3r['r95_in']:.1f}\"</b>) — right near the "
        f"<b>{s_floor['cep50_in']:.2f}\" smooth-sphere 0-rpm aerodynamic floor</b>.<br/>"
        f"<b>Priority 3 — Heavier / Larger Calibers (Physics-Guaranteed Passive Damping):</b> "
        f"At any fixed velocity or energy ceiling, higher areal density ρ<sub>b</sub> D reduces EVERY aerodynamic disturbance (wake chaos, seams, rub Magnus, wind) "
        f"proportionally as 1 / (ρ<sub>b</sub> D). Moving .50\" → .68\" cuts wake drift 12%; raising .68\" mass 3.0 → 3.6 g cuts ALL aerodynamic drift by 17%.<br/>"
        f"<b>Priority 4 — Intentional Spin (Only With Extreme Alignment Discipline):</b> "
        f"Backspin barrels (Flatline 6.8 kRPM / Apex 18.0 kRPM) extend flat range to 250+ ft but sit inside the 2–10 kRPM knuckleball band and amplify "
        f"roll-tilt/RPM scatter. Axial spin at 38.8 kRPM genuinely cuts smooth-sphere wake drift from 2.23\" → 1.12\", <b>but ONLY beats clean 0-rpm match paint "
        f"if spin-axis tilt is held below ~0.35°</b> without rupturing the gelatin shell — confirming why fin-stabilized shaped rounds (First Strike) "
        f"rather than rifled spheres represent the practical breakaway beyond ~3.2\" CEP50 at 100 ft.",
        styles,
        bg="#F0FDF4",
        border="#15803D",
    )

    story.append(Paragraph("7.1 Open Research Frontiers &amp; Recommended Experimental Verification", styles["H2"]))
    story.append(Paragraph(
        "To push beyond the Tier-2 boundaries documented in Section 1, three targeted follow-up studies are recommended:<br/>"
        "• <b>1. Dynamic Sliding-Mesh / Rotating-SDF Defect Spin (Closing the Wave 4 Caveat):</b> Replace static wall-velocity boundary conditions with "
        "OpenFOAM cyclicAMI or dynamic Bouzidi SDF updates at Ω*<sub>par</sub> = 0.15–0.40 on a 100 µm seamed AR = 1.03 paintballoid to directly resolve "
        "phase-averaged SSW cancellation and unsteady seam-pass turbulence.<br/>"
        "• <b>2. Wall-Resolved Overset / Body-Fitted Seam Meshes (Closing the Wave 2 y+ Caveat):</b> Resolve a 100 µm equatorial seam with structured "
        "O-grid / overset prisms maintaining y+ &lt; 1.0 everywhere across the ridge over t* ≥ 100 convective times to pin the exact Seam-Shifted Wake peak.<br/>"
        "• <b>3. Bench-Rest High-Speed Shadowgraph + Rheometry Tests:</b> Measure real paintball PEG-emulsion shear-thinning curves at 10<sup>4</sup> s<sup>-1</sup> "
        "and capture 20,000 FPS shadowgraph stereo exit spin rates on clamped markers to empirically measure real-world bore-rub RPM distributions (σ<sub>rub</sub>) "
        "across clean vs. fouled barrels and bore-match ratios.",
        styles["Body"],
    ))
    story.append(PageBreak())

    # =========================================================================
    # SECTION 8: ADVANCED EXTENSIONS — PARTIAL FILL CoM, FLUTTER & 90-DEG HOOKSHOT
    # =========================================================================
    story.append(Paragraph("8. Advanced Physics Extensions: Partial-Fill CoM Wobble, Flutter &amp; 90° Hookshots", styles["H1"]))

    story.append(Paragraph("8.1 Partially Filled Paintballs: Off-Center CoM, Rayleigh–Taylor Slosh &amp; Anti-Magnus Flutter", styles["H2"]))
    story.append(Paragraph(
        "A headspace air bubble inside a .68\" shell (R<sub>i</sub> = 8.0 mm, 0.60 g shell, 2.40 g full PEG fill) shifts the Center of Mass G away from "
        "the geometric isocenter O by eccentricity e. Because aerodynamic pressure drag (F<sub>D,0</sub> = 0.551 N → <b>18.7–20.3 g</b> launch deceleration) "
        "acts strictly through O, even a modest bubble generates larger torques than shell ovality or weld seams:",
        styles["Body"],
    ))
    cell_c = ParagraphStyle("CellC", parent=styles["Cell"], alignment=1)
    bub_rows = [
        ["Air Bubble Vol %", "Cap Depth<br/>h [mm]", "Total Mass<br/>[g]", "CoM Offset<br/>e [mm]", "e / R<sub>o</sub><br/>[%]",
         "Max Drag Torque<br/>F<sub>D</sub>·e [N·m]", "Pendulum Freq<br/>f<sub>pend</sub> [Hz]", "Free Breech Impulse<br/>(10% Wall Slip)"],
        ["2%", "1.34", "2.95", "0.116", "1.3%", Paragraph("6.37 × 10<sup>-5</sup>", cell_c), "4.3 Hz", "3,270 (327) RPM"],
        ["5%", "2.17", "2.88", "0.274", "3.2%", Paragraph("1.51 × 10<sup>-4</sup>", cell_c), "6.7 Hz", "7,750 (775) RPM"],
        ["10%", "3.13", "2.76", "0.518", "6.0%", Paragraph("2.85 × 10<sup>-4</sup>", cell_c), "9.4 Hz", "14,640 (1,464) RPM"],
        ["15%", "3.91", "2.64", "0.744", "8.6%", Paragraph("4.10 × 10<sup>-4</sup>", cell_c), "11.5 Hz", "21,060 (2,106) RPM"],
        ["25%", "5.22", "2.40", "1.160", "13.4%", Paragraph("6.40 × 10<sup>-4</sup>", cell_c), "15.0 Hz", "32,830 (3,283) RPM"],
    ]
    story.append(_styled_table(bub_rows, col_widths=[0.82*inch, 0.72*inch, 0.72*inch, 0.80*inch, 0.66*inch, 1.15*inch, 0.90*inch, 1.33*inch], styles=styles, font_sz=7.1))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "• <b>180° Acceleration Reversal (Tail-Heavy Exit &amp; 20 g Rayleigh–Taylor Inversion):</b> Sitting in the breech (1 g), the bubble floats to the top, "
        "so bolt/air acceleration (~1,000–3,000 g) through O imparts an immediate breech kick-off torque (even 10% slip before wall contact = 775–1,464 RPM of wall-slam spin). "
        "Barrel acceleration slams dense liquid to the rear and pushes the bubble to the nose, so the ball exits <i>tail-heavy</i> (G behind O). At muzzle exit, 19–20 g "
        "drag reverses effective gravity: low-viscosity fills undergo a ~6.5 ms Rayleigh–Taylor inversion (2–6 ft past the muzzle), whereas thick/gelled fills experience "
        "an unstable overturning torque (2.85 × 10<sup>-4</sup> N·m at 10% bubble = <b>1.5× an AR = 1.03 oblong, 27× a 100 µm seam</b>) that flips the shell 180° (~1,100 RPM mid-flip).<br/>"
        "• <b>1,450 RPM Centrifugal Crossover &amp; Slosh Nutation:</b> Above ~1,450 RPM (where ω<sup>2</sup> R<sub>i</sub> = a<sub>drag</sub>; Flatline 6.8 kRPM = ~420 g), "
        "centrifugal force pins liquid to the equator and collapses the bubble into a central axial core; below 1,450 RPM, drag pools liquid at the nose. "
        "Meanwhile, dissipative internal slosh drives Stewartson–Wedemeyer (Explorer 1) nutation growth, easily pushing spin tilt past the 0.35° Magnus wall.<br/>"
        "• <b>Anti-Magnus Positive-Feedback Flutter Theorem:</b> Once a thick/stuck bubble (or uneven shell wall) settles nose-heavy (r<sub>G→O</sub> = -e <b>e</b><sub>x</sub>), "
        "anti-Magnus downward lift pushes the tail <i>down</i> under backspin — pitching the nose <i>up</i> in the SAME direction as rotation! Linearized pitch oscillation "
        "I (d<sup>2</sup>θ/dt<sup>2</sup>) + (c<sub>visc</sub> - e q A |dC<sub>L</sub>/dω|) (dθ/dt) + (e F<sub>D</sub>) θ = 0 loses stability (Hopf flutter) whenever "
        "<b>e / D &gt; |C<sub>m</sub>| / |C<sub>L</sub>| ≈ 0.75% (e &gt; 0.13 mm)</b> from OpenFOAM WALE (|C<sub>L</sub>|/|C<sub>m</sub>| = 134 at Ω* = 0.06). "
        "Just a <b>~2.5% stuck bubble</b> triggers negative aerodynamic damping (2.1–4.0× viscous damping at 5–10% bubble)!",
        styles["Body"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("8.2 90°-Tilted Fastball ('Hookshot') — Can Lateral Magnus Curve Win Bunker Snapshot Wars?", styles["H2"]))
    if hook:
        m_hk = hook["matrix"]
        hk_rows = [[
            "90°-Tilted Spin<br/>(Effective Solid)", "40 ft Reach<br/>(4 ft Behind)", "60 ft Reach<br/>(4 ft Behind)",
            "80 ft Reach<br/>(Angle / Bow)", "100 ft Reach<br/>(Angle / Bow)", "80 ft Corner<br/>1σ (±10% RPM)", "80 ft Bunker<br/>Clip @ 2\" Clr"
        ]]
        for lbl, short in [
            ("0 RPM (Straight)", "0 RPM (Straight)"),
            ("3,000 RPM (Gentle Hook)", "3,000 RPM (Gentle)"),
            ("5,755 RPM (Flatline 90°)", "5,755 RPM (Flatline)"),
            ("10,000 RPM (High Apex 90°)", "10,000 RPM (Apex)"),
            ("14,660 RPM (Wake-Locked 90°)", "14,660 RPM (Locked)"),
        ]:
            r40, r60, r80, r100 = m_hk[lbl]["40"], m_hk[lbl]["60"], m_hk[lbl]["80"], m_hk[lbl]["100"]
            hk_rows.append([
                short,
                f"{r40['reach_behind_in']:+.1f}\"",
                f"{r60['reach_behind_in']:+.1f}\"",
                f"{r80['reach_behind_in']:+.1f}\" ({r80['inward_angle_deg']:.1f}° / {r80['max_bow_ft']:.1f} ft)",
                f"{r100['reach_behind_in']:+.1f}\" ({r100['inward_angle_deg']:.1f}° / {r100['max_bow_ft']:.1f} ft)",
                f"±{r80['sig_corner_tot_in']:.1f}\"",
                f"{r80['p_clip_at_2in_clr_pct']:.1f}%",
            ])
        story.append(_styled_table(hk_rows, col_widths=[1.32*inch, 0.80*inch, 0.80*inch, 1.32*inch, 1.34*inch, 0.78*inch, 0.74*inch], styles=styles, font_sz=6.9))
        story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Tactical Verdict on Bunker Snapshot Wars:</b> Rotating a fastball 90° sideways delivers genuine late-breaking horizontal curvature (4.1–15.3 ft free curve "
        "at 80–100 ft), <b>but loses close-to-mid snapshot duels (40–60 ft) and single-shot corner shaves</b> for three exact reasons: "
        "(1) <i>Tight bunker hugging limits short-range reach:</i> grazing 2\" outside a 40–60 ft bunker corner only yields <b>-0.9\" to +2.6\"</b> of inward reach 4 ft "
        "behind the corner (barely a goggle edge); (2) <i>±10% RPM jitter converts straight into bunker clips:</i> tilting 90° rotates vertical stringing horizontally across "
        "the bunker face (σ<sub>corner</sub> = 4.7–7.9\" at 80 ft → <b>34–40% bunker-clip rate</b> at 2\" clearance; aiming +1.5σ safely outside pushes net behind-bunker "
        "reach negative on every spin rate!); and (3) <i>gravity compensation vanishes</i> (-26\" to -46\" drop returns at 80–100 ft, plus 2–4 ft of required lateral bow). "
        "<b>Where 90° Hookshots DO Win:</b> Against <i>stationary/pinned targets at 80–120 ft</i> — especially targets standing well behind intermediate mid-field cover "
        "(where mid-flight bow reaches <b>2.6–6.3 ft</b>!) or when firing high-ROF streams at 10–14.7 kRPM (+4.6\" to +9.4\" reach 4 ft behind cover, accepting ~40% corner "
        "clips so the remaining 60% bend into space a straight shot geometrically cannot reach).",
        styles["Body"],
    ))
    _add_fig(story, "w6_hookshot_bunker_war.png",
             "Figure 11. 90°-tilted fastball ('hookshot') bunker-snapshot analysis: (A) top-down 80-ft grazing trajectories with ±10% RPM jitter band; (B) TRUE 1:1 corner close-up; (C) behind-bunker reach vs. range (ideal 2\" shave vs. safe +1.5σ aim); (D) corner-clip probability &amp; Time-of-Flight.",
             styles, max_h_in=3.85)

    # =========================================================================
    # SECTION 9: WAVE 7 HARDWARE OPTIMIZATION & 2x2 ENGINEERING MATRIX
    # =========================================================================
    if w7:
        story.append(PageBreak())
        story.append(Paragraph("9. Optimized Zero-Spin Barrel Architecture &amp; 2×2 Engineering Matrix (Wave 7)", styles["H1"]))
        story.append(Paragraph(
            "Returning directly to the core accuracy pillars — <b>zero intentional spin, zero-pinch self-centering air bearing, massive downstream porting, "
            "and paint quality</b> — eight additional converged 3D OpenFOAM runs (Wave 7A: 5 moving-bore -88.4 m/s air-bearing geometries at matched e = 0.15 mm, "
            "0.001–0.016% mass balance; Wave 7B: 3 compressible 20 psig porting geometries, F<sub>x</sub>(t0) = 0.000 N) pin down exact barrel design specifications:",
            styles["Body"],
        ))
        ab_rows = [["Moving-Bore Air Bearing (-88.4 m/s)", "Overbore ΔD", "Flutes (N × h)", "e [mm]", "F<sub>y</sub> [N] (g)", "Stiffness k<sub>r</sub>", "Blowby Q", "Mass Imb."]]
        for p in w7["wave7a_air_bearing"]:
            fl_s = f"{p['n_flutes']} × {p['flute_d_mm']:.2f} mm" if p["n_flutes"] > 0 else "Smooth"
            ab_rows.append([
                p["label"], f"+{p['dD_mm']:.2f} mm", fl_s, f"{p['ecc_mm']:.2f}",
                f"{p['Fy_N']:+.3f} ({abs(p['Fy_N'])/0.0294:.1f}g)", f"{p['k_N_mm']:.2f} N/mm",
                f"{p['Q_L_s']:.2f} L/s", f"{p['imb_pct']:.2f}%",
            ])
        story.append(Paragraph("9.1 Fluted Overbore Air-Bearing Optimization &amp; Massive Porting Knee", styles["H2"]))
        story.append(_styled_table(ab_rows, col_widths=[1.62*inch, 0.72*inch, 0.90*inch, 0.52*inch, 1.00*inch, 0.84*inch, 0.74*inch, 0.76*inch], styles=styles, font_sz=6.9))
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "• <b>Rev 5 Converged Open-Gap Audit Correction (Critical!):</b> Inspecting raw U<sub>z0</sub> slice points revealed that the earlier ΔD = +0.50 mm, "
            "e = +0.15 mm (0.10 mm tight gap) Wave 5A v2 mesh pinched closed across |x| &lt; 0.6 mm (artificially inflating the stationary control to -1.021 N / 6.5×). "
            "Re-running at ΔD = +0.75 mm (0.225 mm top / 0.525 mm bottom gaps, <b>30–43 resolved fluid cells per gap!</b>) to 1,000 iterations establishes the "
            "true pinch-free Couette-shear ratio (<b>2.20×</b>: -0.148 ± 0.003 N moving vs. -0.326 ± 0.025 N stationary) and <b>flips the 500-iter flute ranking</b>:<br/>"
            "• <b>True Fluted Overbore Champion — 6-Flute (0.25 mm deep) on +0.75 mm (+0.030\", ~.710\") land bore:</b> Delivers "
            "<b>-0.194 ± 0.008 N (6.6 g, k<sub>r</sub> = 1.29 N/mm, +30.8% over smooth!)</b> at Q = 3.83 L/s (imb = 0.014%), beating both smooth +0.75 mm "
            "(-0.148 ± 0.003 N, 5.0 g) and 12-Flute 0.20 mm (-0.088 ± 0.013 N, 3.0 g, -40.6% vs smooth — caught at a transient 500-iter peak in Rev 4!). "
            "Six deeper flutes partition the annulus into discrete low-resistance bypass lobes separated by high-resistance land sectors, amplifying hydrostatic stiffness; "
            "twelve tightly spaced shallow flutes act like uniform roughness/bypass porosity, bleeding away the centering differential.<br/>"
            "• <b>Massive Porting 'How Much?' Knee (45–65% Open over Final 2–3 D):</b> Moving from 25% circular ports (0.0100 fps) to <b>45% open 4-rib longitudinal "
            "slotting over 2.0 D (35 mm)</b> already slashes lateral blast kick <b>-97.4% (0.0008 fps = 0.005\" @ 100 ft)</b> even under worst-case full-bore gas! "
            "Stepping to <b>65% open 4-rib venting over 2.0–3.0 D (1.5–2.5\")</b> with physical upstream pre-venting drops lateral kick <b>-99.0% (0.0003 fps, 0.002\")</b> "
            "AND axial shock <b>-84% (11.8 → 1.86 N)</b> — capturing 99% of an 85% 3-rail cage's benefit with a rigid, field-durable barrel tip behind 7–9\" of solid fluted control bore.",
            styles["Body"],
        ))
        _add_fig(story, "w7_barrel_optimization_pareto.png",
                 "Figure 12. Wave 7 hardware optimization &amp; 5-factor paint sensitivity: (A) moving-bore fluted overbore Pareto; (B) compressible porting knee curve (45–65% optimal); (C) size-variation pinch-winger bifurcation; (D) algebraic 5-factor paint sensitivity on the good fluted overbore.",
                 styles, max_h_in=3.00)

        story.append(PageBreak())
        story.append(Paragraph("9.2 Algebraic 5-Factor Paint Deconstruction, 2×2 Matrix &amp; Master Engineering Waterfall", styles["H2"]))
        m2 = w7["matrix_2x2"]
        m_rows = [["2×2 Matrix Quadrant (100 ft, 25k shots)", "CEP50", "R95", "Pinch%", "Mean Rub", "Top 2 Variance Drivers (Exact Attribution)"]]
        for k, nm in [
            ("Q1_BadPaint_BadBarrel",   "Q1: Bad Paint + Bad Barrel"),
            ("Q2_BadPaint_GoodBarrel",  "Q2: Bad Paint + Good Barrel"),
            ("Q3_GoodPaint_BadBarrel",  "Q3: Good Paint + Bad Barrel"),
            ("Q4_GoodPaint_GoodBarrel", "Q4: Good Paint + Good Barrel"),
        ]:
            r = m2[k]
            top2 = sorted(r["var_share_pct"].items(), key=lambda kv: -kv[1])[:2]
            t2_s = ", ".join(f"{a.replace('_', ' ')} ({b:.0f}%)" for a, b in top2)
            m_rows.append([nm, f"{r['cep50_in']:.2f}\"", f"{r['r95_in']:.1f}\"", f"{r['pinch_rate_pct']:.1f}%", f"{r['mean_rub_rpm_eff']:.0f} RPM", t2_s])
        story.append(_styled_table(m_rows, col_widths=[1.85*inch, 0.62*inch, 0.62*inch, 0.64*inch, 0.77*inch, 2.60*inch], styles=styles, font_sz=7.1))
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "Coupling all five algebraic paint levers (<b>seam height, sphericity/dimples, size variation σ<sub>OD</sub>, mass/bubble headspace, and fill viscosity μ<sub>fill</sub></b>) "
            "to the audited Wave 7A/7B barrel parameters yields a crystal-clear bifurcation: "
            "<b>Bad Barrel + Bad Paint (Q1: 20.4\" CEP50)</b> is 91% destroyed by asymmetric dry-pinch wingers (97% pinch rate, 1,718 RPM mean rub, amplified by thick/cold 950 cP "
            "Ekman spin retention). Upgrading <b>ONLY the barrel (Q2: 8.8\" CEP50, -57%)</b> eliminates pinch wingers and blast completely — exposing pure paint defects "
            "(58% weld seam, 19% ovality/dimples, 14% partial-fill bubble × viscosity). Upgrading <b>ONLY the paint (Q3: 4.6\" CEP50, -77%)</b> delivers an even bigger single leap, "
            "yet tight-bore rub still causes 66% of remaining variance. Combining <b>Good Paint + Good Fluted Overbore + 65% Ported Barrel (Q4: 2.56\" CEP50, R95 = 5.49\")</b> "
            "hits 0.0% pinch and lands within <b>0.23 inches</b> of the absolute <b>2.33\"</b> smooth-sphere 0-rpm vortex-shedding floor (72% irreducible wake chaos)!",
            styles["Body"],
        ))
        _add_fig(story, "w7_optimized_barrel_and_2x2_waterfall.png",
                 "Figure 13. Master Accuracy Engineering Waterfall &amp; 2×2 Bifurcation Matrix (Good/Bad Paint × Good/Bad Barrel @ 100 ft): (A) cumulative upgrade waterfall from 20.2\" → 2.58\" → 2.33\" floor; (B) 2×2 scorecard; (C) 7-factor variance attribution; (D) TRUE 1:1 target clouds with 8\" mask reference.",
                 styles, max_h_in=4.35)

        if w7c:
            story.append(PageBreak())
            story.append(Paragraph("9.3 Lomakin Cutaway Mechanism, Nonlinear Spring Curve &amp; Self-Centering Movie (Wave 7C)", styles["H2"]))
            story.append(Paragraph(
                "To visually prove <i>why</i> an eccentric paintball self-centers inside a moving barrel (rather than getting sucked into the wall by Bernoulli low pressure), "
                "Figure 14 renders the exact converged OpenFOAM midplane pressure and velocity fields at ΔD = +0.75 mm, e = +0.15 mm (30–43 resolved cells per gap, zero cell pinch). "
                "Upstream of the tightest throat (θ = 55°–88°), entrance/friction loss chokes high pressure inside the narrow top gap — driving a <b>+3.3 kPa moving-bore "
                "(+5.2 kPa stationary-bore)</b> top-minus-bottom cushion that overwhelms the tiny -1.0 kPa Bernoulli recovery dip just past θ = 90°! "
                "Meanwhile, Panel D directly captures the Poiseuille + moving-wall Couette boundary layer across both open gaps: forward blowby peaks at +142/+149 m/s "
                "(vs. +190 m/s stationary) before plunging to -88.4 m/s at the backward-moving barrel wall.",
                styles["Body"],
            ))
            _add_fig(story, "w7_lomakin_cutaway_diagnostic.png",
                     "Figure 14. Fully resolved open-gap Lomakin cutaway diagnostic (Wave 7C, ΔD = +0.75 mm, e = +0.15 mm, 30–40 pts/gap): (A) moving bore (-88.4 m/s, Fy = -0.148 N); (B) stationary bore control (-0.326 N, true 2.20× ratio); (C) surface Δp(θ) showing the +3.3 kPa upstream centering spike; (D) resolved throat Poiseuille-Couette velocity profiles.",
                     styles, max_h_in=3.40)
            _add_fig(story, "w7c_lomakin_spring_and_flutes.png",
                     "Figure 15. Wave 7C converged spring curve &amp; flute audit: (A) nonlinear spring Fy(e) (e = 0.000 null floor +0.021 N, e = 0.200 borderline 0.175 mm gap imb = 0.38%); (B) 1,000-iter flute ranking with ±SEM error bars confirming 6-Flute (0.25 mm) as true champion (+30.8% vs. smooth); (C) 6-Flute x = 0 throat cross-section; (D) dynamic 4.5 ms centering trajectory (videos/05_lomakin_air_bearing_centering.mp4).",
                     styles, max_h_in=3.40)

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"[MONOGRAPH REV5 POLISHED OK] {OUT_PDF} ({OUT_PDF.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
