"""Build the Final Publication-Grade Engineering Monograph PDF:
E:\\CFD\\Cases\\paintball_ballistics\\report\\Solving_Paintball_CFD_Monograph.pdf
"""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from campaign_config import FIGURES_DIR, REPORT_DIR

OUT_PDF = REPORT_DIR / "Solving_Paintball_CFD_Monograph.pdf"


def _add_fig(story, name: str, caption: str, styles, width_in: float = 6.9):
    p = FIGURES_DIR / name
    if not p.exists():
        return
    # Preserve exact native aspect ratio (TRUE 1:1!)
    from PIL import Image as PILImage
    with PILImage.open(p) as im:
        w, h = im.size
    height_in = width_in * (h / w)
    if height_in > 4.25:
        height_in = 4.25
        width_in = height_in * (w / h)
    story.append(Spacer(1, 8))
    story.append(Image(str(p), width=width_in * inch, height=height_in * inch))
    story.append(Paragraph(caption, styles["Caption"]))
    story.append(Spacer(1, 10))


def _styled_table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
        ("FONTSIZE", (0, 1), (-1, -1), 7.8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.HexColor("#EDF2F7")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=23, textColor=colors.HexColor("#0F2942"), spaceAfter=10, leading=28))
    styles.add(ParagraphStyle("SubTitle", parent=styles["Normal"], fontSize=11.5, textColor=colors.HexColor("#334155"), spaceAfter=16, leading=16))
    styles.add(ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14.5, textColor=colors.HexColor("#0F2942"), spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.2, textColor=colors.HexColor("#1B4F72"), spaceBefore=8, spaceAfter=4))
    styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.2, leading=13.2, textColor=colors.HexColor("#1E293B"), spaceAfter=6))
    styles.add(ParagraphStyle("Caption", parent=styles["Italic"], fontSize=8.0, leading=10.5, textColor=colors.HexColor("#475569"), alignment=1, spaceBefore=3))

    g0 = json.loads((REPORT_DIR / "gate0_summary.json").read_text(encoding="utf-8"))
    w5a = json.loads((REPORT_DIR / "wave5a_air_bearing_status.json").read_text(encoding="utf-8"))
    w5b = json.loads((REPORT_DIR / "wave5b_muzzle_blast_status.json").read_text(encoding="utf-8"))
    traj = json.loads((REPORT_DIR / "trajectory_2d_flatline_apex_benchmark.json").read_text(encoding="utf-8"))
    mc = json.loads((REPORT_DIR / "wave6_mc_results.json").read_text(encoding="utf-8"))

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.60 * inch,
        bottomMargin=0.60 * inch,
        title="Solving Paintball: 3D CFD & 6-DoF Ballistics Monograph",
        author="Ryan Kenaley / Antigravity CFD Campaign",
    )

    story = []
    # --- Cover Page ---
    story.append(Spacer(1, 0.9 * inch))
    story.append(Paragraph("Solving Paintball", styles["TitleBig"]))
    story.append(Paragraph(
        "<b>A Multi-Day 3D CFD &amp; 6-DoF Ballistics Campaign</b><br/>"
        "Extending the <i>Have Blue / Automag</i> Technical Archive with Dual-Engine "
        "OpenFOAM v2606 &amp; RTX 3060 D3Q27 RR-LBM-LES Simulations",
        styles["SubTitle"],
    ))
    story.append(Spacer(1, 0.2 * inch))
    summary_tbl = _styled_table([
        ["Campaign Metric", "Measured Value"],
        ["OpenFOAM v2606 3D Cases Completed", "36 body-fitted + cavity cases (G1/G2/G3, seams, spin, 5A/5B, fill)"],
        ["RTX 3060 GPU D3Q27 RR-LBM-LES Runs", "53 long-horizon 3D cases (t* = 170-220, 1,058-1,172 MLUPS, fp32)"],
        ["Monte Carlo Flight Trajectories", "100,000 coupled 6-DoF shots across 10 real-world setups"],
        ["Cinema TRUE 1:1 H.264 CFD Videos", "4 dual-plane 30 FPS renders (599 frames each, 4.5-5.0 MB)"],
        ["Living GitHub Repository", "https://github.com/rkenaley/paintball-ballistics-cfd"],
    ], col_widths=[2.8 * inch, 4.1 * inch])
    story.append(summary_tbl)
    story.append(Spacer(1, 0.35 * inch))
    story.append(Paragraph(
        "<b>Executive Summary — Five Definitive Answers:</b><br/>"
        "<b>1. Elimination of accidental barrel rub is the #1 accuracy lever on Earth:</b> Slow, sloppy spin "
        "(2-10 kRPM) sits directly on a knuckleball chaos spike (27-29% low-freq wake wandering vs. 16.3% at 0 rpm). "
        "Removing rub drops 100-ft CEP50 from <b>57.9\" → 29.5\" (-28.4\")</b>.<br/>"
        "<b>2. Round, low-seam paint is #2:</b> A 100 µm weld seam at φ = 45°-67.5° generates a peak Seam-Shifted Wake "
        "side force of <b>|C_⊥| = 0.166</b> and un-trips mid-flight (Cd jumps 0.315 → 0.417 at 100 ft). Upgrading to match "
        "paint drops CEP50 from <b>29.5\" → 12.3\" (-17.2\")</b>.<br/>"
        "<b>3. Open-ported 3-rail muzzle crushes blast kick by 15×:</b> At 0.15 mm eccentricity, an 85%-open generic "
        "3-rail cage reduces lateral blast kick from <b>0.108 fps → 0.007 fps (-93.5%)</b> vs. smoothbore 20 psig "
        "(and <b>26× less</b> than a conventional 25%-ported barrel at 0.180 fps).<br/>"
        "<b>4. Air-bearing centering is real above ΔD = 0.50 mm:</b> A 6-flute straight air-channel bore delivers "
        "<b>-2.74 N</b> Lomakin self-centering force (93× ball weight) at e = 0.20 mm (+73% stronger than smooth overbore).<br/>"
        "<b>5. Universal axial spin sweet spot at Ω*_∥ = 0.40 (~38.8 kRPM):</b> Independently confirmed by OpenFOAM WALE, "
        "GPU LBM, and EVERY tested defect (smooth, 200 µm seam, 350 µm dimple, AR = 1.03/1.06 oblongs) — cutting "
        "low-freq chaos up to <b>-68%</b>, lowering drag <b>-1.2% to -5.5%</b>, and hitting the theoretical 100-ft floor "
        "of <b>8.4\" CEP50</b> (only if spin-axis tilt is held &lt; 0.5° without shell burst).",
        styles["Body"],
    ))
    story.append(PageBreak())

    # --- Section 1: Gate 0 Verification & Dual-Engine Bracketing ---
    story.append(Paragraph("1. Verification, Mesh Study &amp; Dual-Engine Physics Bracketing (Wave 0)", styles["H1"]))
    story.append(Paragraph(
        "Every OpenFOAM v2606 case passed checkMesh with zero failed checks and zero negative volumes. "
        "On smooth .68\" spheres at Re = 1.0145 × 10⁵ (290 fps), GPU D3Q27 RR-LBM-LES (fp32, 1,112-1,172 MLUPS, 4.88 GB VRAM) "
        "remained cleanly subcritical (Cd = 0.5002 std vs. 0.4970 hi-res, <b>0.64% grid delta</b>; fp16s vs. fp32 = 0.456%). "
        "OpenFOAM WALE + vanDriest on snappyHexMesh prisms (y+ ≈ 1.6) sat right on the laminar-to-turbulent transition cliff, "
        "producing genuine <b>Inverse Magnus negative lift (Cl = -0.1367 at Ω*_⊥ = 0.25)</b> that brackets rough/seamed paintballs. "
        "Compressible rhoPimpleFoam at M = 0.258 measured +4.52% compressibility delta (Cd = 0.3946 vs. 0.3775).",
        styles["Body"],
    ))
    _add_fig(story, "w0_gate0_verification_dashboard.png", "Figure 1. Gate 0 verification: OpenFOAM G1/G2/G3, turbulence/compressibility audit, GPU LBM parity, and Inverse Magnus capture.", styles)
    story.append(Paragraph(
        "<b>Two-Regime Internal Liquid-Fill Coupling (5° Spherical Cavity, 0.000% Conservation Error):</b> "
        "An impulsive muzzle-tip kick (Empire Apex, t_contact → 0) locks all viscosities to the same 32.0% solid-body spin limit "
        "within 4-12 ft. By contrast, 4.0 ms full-length barrel/rail contact (Tippmann Flatline) spins up the liquid core before exit, "
        "retaining <b>52.2% (50 cP) → 84.1% (600 cP) → 94.7% (1200 cP)</b> downrange spin.",
        styles["Body"],
    ))
    _add_fig(story, "w0_liquid_fill_viscosity_curve.png", "Figure 2. Two-regime internal PEG liquid-fill Ekman spin coupling (4 ms barrel contact vs. impulsive muzzle-tip kick).", styles)
    story.append(PageBreak())

    # --- Section 2: Scaling Laws & Paint Quality (Waves 1 & 2) ---
    story.append(Paragraph("2. Caliber/Weight Scaling &amp; Paintballoid Defects (Waves 1 &amp; 2)", styles["H1"]))
    story.append(Paragraph(
        "GPU Reynolds sweeps across Re = 25k-220k confirmed flat subcritical Cd = 0.500-0.507. Physics-based integration "
        "shows irreducible 100-ft wake-wandering dispersion grows sharply for smaller calibers: "
        "<b>.43\" = 12.0\" CEP50</b>, <b>.50\" = 10.9\"</b>, <b>.68\" = 9.6\"</b>, and <b>.75\" = 8.9\"</b>.",
        styles["Body"],
    ))
    _add_fig(story, "w1_scaling_laws_dashboard.png", "Figure 3. Wave 1 (Pillar 1): Reynolds sweep, caliber accuracy scaling, mass/density scaling, and ballistic length.", styles)
    story.append(Paragraph(
        "In Wave 2, 3D GPU LBM captured the exact analytical Munk pitching torque C_Mz(α) ∝ (AR-1)sin(2α) within 1.5% "
        "(prolate AR = 1.03 peaks at +0.00685; AR = 1.06 doubles to +0.01358 [1.98×]; oblate 1.04 flips sign to -0.00891). "
        "OpenFOAM G2 seam polars resolved a massive <b>Seam-Shifted Wake peak of |C_⊥| = 0.166</b> at φ = 45°-67.5° and "
        "proved mid-flight seam un-tripping: Cd jumps from <b>0.3147 (launch, Re=101.5k) → 0.4165 (100 ft, Re=55k)</b>.",
        styles["Body"],
    ))
    _add_fig(story, "w2_paint_quality_dashboard.png", "Figure 4. Wave 2 (Pillar 2): Munk torque polar, OpenFOAM Seam-Shifted Wake polar, defect RMS, and TRUE 1:1 wake cutaway.", styles)
    story.append(PageBreak())

    # --- Section 3: Spin Regularization & Seam x Spin (Waves 3 & 4) ---
    story.append(Paragraph("3. Spin Regularization &amp; Defect × Spin Coupling (Waves 3 &amp; 4)", styles["H1"]))
    story.append(Paragraph(
        "Wave 3 revealed a sharp knuckleball chaos spike at <b>2-10 kRPM</b> (27-29% low-freq wandering power vs. 16.3% at 0 rpm). "
        "Above <b>14.6 kRPM (Ω*_⊥ = 0.15)</b>, transverse spin locks the wake (-61% wandering) but generates large Magnus lift "
        "(C_L = +0.172) and Inverse Magnus risk. Longitudinal/axial spin reaches a sweet spot at <b>38.8 kRPM (Ω*_∥ = 0.40)</b> — "
        "cutting wandering <b>-68% (to 5.3%)</b> with zero hop, zero Magnus curve, and -3.1% drag (confirmed independently by "
        "OpenFOAM WALE: lowest Cd = 0.3603 and Clat_rms = 0.1277 at Ω*_∥ = 0.40). Wave 4 confirmed this exact 38.8 kRPM minimum "
        "across 200 µm seams (-8.9% chaos), 350 µm dimples (-22% chaos, -63% hook), and AR = 1.03/1.06 oblongs (-11% to -14% chaos).",
        styles["Body"],
    ))
    _add_fig(story, "w3_spin_regularization_dashboard_rpm.png", "Figure 5. Wave 3 spin-regularization phase diagram in physical RPM (.68\" @ 290 fps).", styles)
    _add_fig(story, "w4_seam_x_spin_dashboard_rpm.png", "Figure 6. Wave 4 defect × spin coupling in physical RPM: universal V-shaped optimum at ~38.8 kRPM.", styles)
    story.append(PageBreak())

    # --- Section 4: Air Bearing, Muzzle Blast & Flatline/Apex (Wave 5 & 2D Bench) ---
    story.append(Paragraph("4. Air Bearing, 3D Compressible Muzzle Blast &amp; Flatline/Apex Benchmark", styles["H1"]))
    tbl_5b = [["Muzzle Concept (e = 0.15 mm)", "Residual Gas", "Peak F_lat [N]", "dv_lat [fps]"]]
    for k, v in w5b.items():
        if v.get("status") == "done":
            f = v["forces"]
            tbl_5b.append([k.replace("w5b_", ""), f"{v['p_res_psig']:.0f} psig", f"{f['F_lat_peak_N']:.3f}", f"{f['dv_lat_fps']:.3f}"])
    story.append(_styled_table(tbl_5b, col_widths=[2.6 * inch, 1.3 * inch, 1.4 * inch, 1.4 * inch]))
    _add_fig(story, "w5_muzzle_blast_dashboard.png", "Figure 7. Wave 5: In-bore air-bearing radial force verdict, 5-way compressible muzzle-blast kick, and 3-rail clamp sizing.", styles)
    story.append(Paragraph(
        f"<b>Tippmann Flatline vs. Empire Apex RPM Benchmark (600 cP fill, 250 ft range):</b> "
        f"Gravity balance at 290 fps requires only C_L = 0.0263 ({traj['hover_rpm_solid_at_290fps']:.0f} RPM). "
        f"Because the Apex's tip ramp kicks only the shell (32% retained), it must spin at "
        f"<b>{traj['empire_apex_tip_ramp_600cP']['muzzle_rpm_for_250ft_range']:,.0f} RPM</b> vs. "
        f"<b>{traj['flatline_4ms_barrel_600cP']['muzzle_rpm_for_250ft_range']:,.0f} RPM</b> for the 4 ms Flatline (2.63× fill-lag penalty). "
        f"Both operate squarely inside the 2-10 kRPM downrange knuckleball spike.",
        styles["Body"],
    ))
    _add_fig(story, "w6_2d_magnus_flatline_apex.png", "Figure 8. 2D Magnus trajectory modeller & Flatline vs. Apex muzzle-RPM benchmark (0-30 kRPM).", styles)
    story.append(PageBreak())

    # --- Section 5: Wave 6 100,000-Shot Synthesis ---
    story.append(Paragraph("5. Wave 6: 100,000-Shot Coupled 6-DoF Monte Carlo Synthesis", styles["H1"]))
    tbl_mc = [["Configuration (10,000 shots each)", "CEP50 [in]", "R95 [in]", "Y_MPI [in]"]]
    for name, r in mc.items():
        tbl_mc.append([name.replace("\n", " "), f"{r['cep50_in']:.2f}\"", f"{r['r95_in']:.2f}\"", f"{r['mpi_y_in']:+.1f}\""])
    story.append(_styled_table(tbl_mc, col_widths=[3.1 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch]))
    _add_fig(story, "w6_accuracy_variance_waterfall.png", "Figure 9. Definitive 100,000-shot 100-ft paintball accuracy comparison, TRUE 1:1 target clouds, and marginal lever gains.", styles)
    story.append(Paragraph(
        "<b>Final Engineering Design Prescription:</b><br/>"
        "• <b>Launcher / Barrel Side:</b> (1) Prioritize ultra-low residual muzzle pressure (~20 psig or lower), "
        "(2) replace standard 25%-ported tips with an <b>85%-open generic 3-rail cage</b> (cuts blast kick 15× vs. smoothbore, 26× vs. ported), "
        "(3) adopt a <b>0.50 mm fluted air-bearing control section</b> to hydrostatically center the ball without wall rub (-2.74 N Lomakin force), "
        "and (4) avoid any accidental barrel rub that puts balls in the 2-10 kRPM knuckleball spike.<br/>"
        "• <b>Paintball Side:</b> Minimize equatorial seam height (&lt; 50 µm) and out-of-roundness (AR &lt; 1.015), and favor higher mass/caliber "
        "for lateral disturbance damping.<br/>"
        "• <b>High-Spin Future Frontier:</b> Only pursue 38.8 kRPM axial spin if you can maintain spin-axis alignment &lt; 0.5° and prevent "
        "gelatin shell rupture (otherwise parasitic tilt Magnus erases the -68% wake-regularization benefit).",
        styles["Body"],
    ))

    doc.build(story)
    print(f"[MONOGRAPH PDF OK] {OUT_PDF} ({OUT_PDF.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
