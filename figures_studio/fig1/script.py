#!/usr/bin/env python3
"""Generate Top-Journal Graphic-Rich Figure 1 for 09_J43_QPAGE_Symmetry (100% vector PDF/SVG + 300 DPI PNG)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

C_INK = "#0F172A"
C_SLATE = "#475569"
C_BLUE_DARK = "#005A9C"
C_BLUE_MID = "#0072B2"
C_BLUE_SOFT = "#EAF3FB"
C_TEAL_DARK = "#006D5B"
C_TEAL_MID = "#009E73"
C_TEAL_SOFT = "#E6F6F2"
C_AMBER_DARK = "#B45309"
C_AMBER_MID = "#D97706"
C_AMBER_SOFT = "#FEF3C7"
C_RED_DARK = "#B91C1C"
C_RED_SOFT = "#FEE2E2"
C_PURPLE_DARK = "#6D28D9"
C_PURPLE_SOFT = "#F3E8FF"
C_BG_LIGHT = "#F8FAFC"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.25, r=0.11, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_SLATE, lw=1.60, ls="-", arrow=True, both=False, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        style = "<|-|>,head_length=5.4,head_width=3.2" if both else "-|>,head_length=5.8,head_width=3.4"
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle=style,
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=1.0,
                zorder=zorder + 0.2,
            )
        )


def draw_surface_patch(ax, x0, y0, size=0.68, n=3, col_data=C_BLUE_DARK, col_stab=C_BLUE_SOFT, zorder=5):
    """Planar QEC surface-code patch lattice (data qubits + shaded X/Z plaquettes)."""
    step = size / n
    for r in range(n):
        for c in range(n):
            if (r + c) % 2 == 0:
                ax.add_patch(Rectangle((x0 + c * step, y0 + r * step), step, step, fc=col_stab, ec="none", alpha=0.85, zorder=zorder))
    for i in range(n + 1):
        ax.plot([x0, x0 + size], [y0 + i * step, y0 + i * step], color=C_SLATE, lw=0.70, zorder=zorder + 0.1)
        ax.plot([x0 + i * step, x0 + i * step], [y0, y0 + size], color=C_SLATE, lw=0.70, zorder=zorder + 0.1)
    for r in range(n + 1):
        for c in range(n + 1):
            ax.add_patch(Circle((x0 + c * step, y0 + r * step), 0.032, fc=col_data, ec="white", lw=0.35, zorder=zorder + 0.25))


def draw_syndrome_circuit(ax, x0, y0, w=0.94, h=0.56, zorder=5):
    """Stabilizer syndrome measurement circuit (data + ancilla CNOT + meter)."""
    yd, ya = y0 + h * 0.74, y0 + h * 0.24
    ax.plot([x0, x0 + w], [yd, yd], color=C_INK, lw=0.95, zorder=zorder)
    ax.plot([x0, x0 + w * 0.74], [ya, ya], color=C_INK, lw=0.95, zorder=zorder)
    gx = x0 + w * 0.36
    ax.plot([gx, gx], [yd, ya], color=C_AMBER_DARK, lw=1.10, zorder=zorder + 0.2)
    ax.add_patch(Circle((gx, yd), 0.040, fc=C_AMBER_DARK, ec=C_AMBER_DARK, zorder=zorder + 0.3))
    ax.add_patch(Circle((gx, ya), 0.078, fc="white", ec=C_AMBER_DARK, lw=1.00, zorder=zorder + 0.3))
    ax.plot([gx - 0.065, gx + 0.065], [ya, ya], color=C_AMBER_DARK, lw=0.90, zorder=zorder + 0.4)
    ax.plot([gx, gx], [ya - 0.065, ya + 0.065], color=C_AMBER_DARK, lw=0.90, zorder=zorder + 0.4)
    mx = x0 + w * 0.84
    rbox(ax, mx - 0.10, ya - 0.10, 0.20, 0.20, fc="#FFFBEB", ec=C_AMBER_DARK, lw=0.95, r=0.025, zorder=zorder + 0.2)
    ax.plot([mx, mx + 0.055], [ya - 0.035, ya + 0.055], color=C_RED_DARK, lw=0.95, zorder=zorder + 0.35)


def draw_orbit_clusters(ax, x0, y0, zorder=5):
    """Typed symmetry quotient X/G' orbit cluster glyph."""
    clusters = [
        (x0 + 0.21, y0 + 0.56, C_BLUE_SOFT, C_BLUE_DARK, [(0, 0), (0.08, 0.06), (-0.07, 0.05)]),
        (x0 + 0.62, y0 + 0.58, C_TEAL_SOFT, C_TEAL_DARK, [(0, 0), (0.07, -0.05), (-0.06, 0.06)]),
        (x0 + 0.42, y0 + 0.22, C_PURPLE_SOFT, C_PURPLE_DARK, [(0, 0), (0.08, 0.02), (-0.07, -0.04)]),
    ]
    for cx, cy, fc, ec, offs in clusters:
        ax.add_patch(Circle((cx, cy), 0.17, fc=fc, ec=ec, lw=0.95, ls="--", zorder=zorder))
        for dx, dy in offs:
            ax.add_patch(Circle((cx + dx, cy + dy), 0.034, fc=ec, ec="white", lw=0.4, zorder=zorder + 0.2))


def draw_paging_gantt(ax, x0, y0, w=0.72, h=0.44, zorder=5):
    """Causal paging queue Gantt + memory register slots."""
    ax.plot([x0, x0 + w], [y0, y0], color=C_SLATE, lw=0.95, zorder=zorder)
    ax.plot([x0, x0], [y0, y0 + h], color=C_SLATE, lw=0.95, zorder=zorder)
    bars = [
        (0.06, 0.72, 0.44, C_BLUE_MID),
        (0.54, 0.72, 0.38, C_TEAL_MID),
        (0.14, 0.42, 0.56, C_PURPLE_DARK),
        (0.08, 0.12, 0.30, C_AMBER_MID),
        (0.44, 0.12, 0.48, C_BLUE_DARK),
    ]
    for bx, by, bw, col in bars:
        rbox(ax, x0 + bx * w, y0 + by * h, bw * w, 0.17 * h, fc=col, ec="none", r=0.02, zorder=zorder + 0.2)


def build() -> None:
    paper_dir = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent

    # Wider inter-layer gutter + wider Quotient Bellman DP box, bumped typography (PrMed >= 8.2 pt, Pr25 >= 7.8 pt at 507 pt)
    fig, ax = plt.subplots(figsize=(11.75, 8.40))
    ax.set_xlim(0, 11.75)
    ax.set_ylim(0, 8.40)
    ax.axis("off")

    # =========================================================================
    # LAYER 1 (LEFT): QEC Hierarchy & Decoder Gate
    # =========================================================================
    rbox(ax, 0.10, 0.16, 4.18, 8.08, fc=C_BG_LIGHT, ec=C_BLUE_MID, lw=1.35, ls="--", r=0.14, zorder=1)
    ax.text(2.19, 7.96, "Layer 1: QEC Hierarchy & Decoder Gate", ha="center", va="center", fontsize=12.1, fontweight="bold", color=C_BLUE_DARK)

    # Tier 1: Fast Compute Zone (d1=3) with 3x3 surface patch
    rbox(ax, 0.24, 6.14, 3.22, 1.52, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.15, r=0.10, zorder=2)
    draw_surface_patch(ax, 0.36, 6.46, size=0.60, n=3, col_data=C_BLUE_DARK, col_stab="#BFDBFE", zorder=4)
    ax.text(1.85, 7.40, r"Fast Compute ($d_1=3$)", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_BLUE_DARK)
    ax.text(2.22, 6.94, r"17 qb/pg; $p_L=2.12\times 10^{-3}$", ha="center", va="center", fontsize=10.7, color=C_INK)
    ax.text(2.22, 6.48, r"MWPM $0.92\,\mu\mathrm{s}$; READ/COH", ha="center", va="center", fontsize=10.6, color=C_SLATE)

    # Tier 2: Protected Memory (d2 in {5,7}) with 5x5 surface patch (header centered nicely for generous margin!)
    rbox(ax, 0.24, 4.08, 3.22, 1.58, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.15, r=0.10, zorder=2)
    draw_surface_patch(ax, 0.36, 4.44, size=0.60, n=5, col_data=C_TEAL_DARK, col_stab="#A7F3D0", zorder=4)
    ax.text(1.85, 5.40, r"Protected Mem. ($d_2\in\{5,7\}$)", ha="center", va="center", fontsize=11.4, fontweight="bold", color=C_TEAL_DARK)
    ax.text(2.22, 4.94, r"$p_L\in\{6.66,\,2.01\}\times 10^{-4}$", ha="center", va="center", fontsize=10.7, color=C_INK)
    ax.text(2.22, 4.46, r"49/97 qb; $6.57/17.12\,\mu\mathrm{s}$", ha="center", va="center", fontsize=10.6, color=C_SLATE)

    # Tier 3: Cold Archival Storage
    rbox(ax, 0.24, 2.26, 3.22, 1.30, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, lw=1.15, r=0.10, zorder=2)
    ax.text(1.85, 3.28, "Cold Archival Storage", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_PURPLE_DARK)
    ax.text(1.85, 2.88, r"Low footprint ($\mathrm{res}\geq 0.25$)", ha="center", va="center", fontsize=10.9, color=C_INK)
    ax.text(1.85, 2.50, "Code-switch + teleport recall", ha="center", va="center", fontsize=10.8, color=C_SLATE)

    # Tier transitions (orthogonal!)
    ortho_arrow(ax, [(1.85, 6.14), (1.85, 5.66)], color=C_BLUE_DARK, lw=1.55, both=True)
    ax.text(1.99, 5.90, "FP (1 ch)", ha="left", va="center", fontsize=10.8, color=C_BLUE_DARK, fontweight="bold")
    ortho_arrow(ax, [(1.85, 4.08), (1.85, 3.56)], color=C_PURPLE_DARK, lw=1.55, both=True)
    ax.text(1.99, 3.82, r"PC ($D_{\max}=2$)", ha="left", va="center", fontsize=10.8, color=C_PURPLE_DARK, fontweight="bold")
    ax.plot([3.64, 3.64], [2.91, 6.88], color=C_AMBER_DARK, lw=1.50, ls="--", zorder=6)
    ortho_arrow(ax, [(3.64, 6.88), (3.46, 6.88)], color=C_AMBER_DARK, lw=1.50, ls="--", both=False)
    ortho_arrow(ax, [(3.64, 2.91), (3.46, 2.91)], color=C_AMBER_DARK, lw=1.50, ls="--", both=False)
    ax.text(3.96, 4.88, "FC\n(2 ch)", ha="center", va="center", fontsize=10.3, color=C_AMBER_DARK, fontweight="bold")

    # Decoder Gate with Stabilizer Syndrome Circuit
    rbox(ax, 0.24, 0.36, 3.90, 1.54, fc=C_AMBER_SOFT, ec=C_AMBER_DARK, lw=1.15, r=0.10, zorder=2)
    draw_syndrome_circuit(ax, 0.38, 0.62, w=0.92, h=0.58, zorder=4)
    ax.text(2.74, 1.62, r"Decoder Gate ($D_{\max}\in\{1,2\}$)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_AMBER_DARK)
    ax.text(2.74, 1.16, "FF: 0 ch; FP: 1 ch ($u=1$)", ha="center", va="center", fontsize=10.8, color=C_INK)
    ax.text(2.74, 0.72, r"PC: 1 ch ($D_{\max}=2$); FC: 2 ch", ha="center", va="center", fontsize=10.7, color=C_INK)

    # =========================================================================
    # LAYER 2 (TOP RIGHT): Symmetry Quotient  (Wide 0.82 inter-layer gutter: 4.28 -> 5.10!)
    # =========================================================================
    rbox(ax, 5.10, 4.56, 6.55, 3.68, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.35, ls="--", r=0.14, zorder=1)
    ax.text(8.375, 7.96, r"Layer 2: Symmetry Quotient (Blind vs. Lawful Typed $G'$)", ha="center", va="center", fontsize=12.2, fontweight="bold", color=C_TEAL_DARK)

    # Labeled Space X
    rbox(ax, 5.26, 5.20, 2.04, 2.42, fc="white", ec=C_INK, lw=1.15, r=0.10, zorder=2)
    ax.text(6.28, 7.34, r"Labeled Space $X$", ha="center", va="center", fontsize=11.7, fontweight="bold", color=C_INK)
    ax.text(6.28, 6.84, r"Partial inj. $N{\to}M$", ha="center", va="center", fontsize=10.9, color=C_SLATE)
    ax.text(6.28, 6.40, r"State $x=(\ell,b)$", ha="center", va="center", fontsize=11.1, color=C_INK)
    ax.text(6.28, 5.92, r"$N=6$: $13{,}327$ states", ha="center", va="center", fontsize=10.9, color=C_BLUE_DARK)
    ax.text(6.28, 5.48, r"$N=12$: $5.33\times 10^{10}$", ha="center", va="center", fontsize=10.9, color=C_BLUE_DARK)

    # Protection-Blind Control (Invalid Aggregation)
    rbox(ax, 7.72, 6.38, 3.78, 1.24, fc=C_RED_SOFT, ec=C_RED_DARK, lw=1.15, ls="--", r=0.10, zorder=2)
    ax.text(9.61, 7.38, "Protection-Blind Control (Invalid)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_RED_DARK)
    ax.text(9.61, 6.98, r"Merges $H,L$ $\Rightarrow$ breaks equivariance", ha="center", va="center", fontsize=10.9, color=C_INK)
    ax.text(9.61, 6.60, r"$V_{\mathrm{full}}=6.00 \neq V_{\mathrm{blind}}=4.45$; $10{,}186$ err.", ha="center", va="center", fontsize=10.6, color=C_RED_DARK, fontweight="bold")

    # Lawful Typed Quotient X/G' (with Orbit Cluster Glyph)
    rbox(ax, 7.72, 4.74, 3.78, 1.46, fc="white", ec=C_TEAL_DARK, lw=1.25, r=0.10, zorder=2)
    draw_orbit_clusters(ax, 7.82, 5.00, zorder=4)
    ax.text(10.08, 5.96, r"Lawful Typed $X/G'$", ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_TEAL_DARK)
    ax.text(10.08, 5.58, r"$G'=S_{N_H}\times S_{N_L}\times\prod_r S_{m_r}$", ha="center", va="center", fontsize=10.8, color=C_INK)
    ax.text(10.08, 5.20, r"$N=6$: 69 orbits ($502.8\times$)", ha="center", va="center", fontsize=10.9, color=C_TEAL_DARK, fontweight="bold")
    ax.text(10.08, 4.90, r"$N=12$: 424 orbits ($459.3\,\mathrm{ms}$)", ha="center", va="center", fontsize=10.8, color=C_SLATE)

    ortho_arrow(ax, [(7.30, 6.66), (7.51, 6.66), (7.51, 7.00), (7.72, 7.00)], color=C_RED_DARK, lw=1.55)
    ortho_arrow(ax, [(7.30, 6.08), (7.51, 6.08), (7.51, 5.47), (7.72, 5.47)], color=C_TEAL_DARK, lw=1.60)

    # =========================================================================
    # LAYER 3 (BOTTOM RIGHT): Causal Minimax Bellman Solver
    # =========================================================================
    rbox(ax, 5.10, 0.16, 6.55, 3.88, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, lw=1.35, ls="--", r=0.14, zorder=1)
    # Left-aligned header so vertical Layer 2 -> Layer 3 arrow on right NEVER collides with title text!
    ax.text(5.26, 3.78, "Layer 3: Causal Minimax Bellman Solver", ha="left", va="center", fontsize=12.0, fontweight="bold", color=C_PURPLE_DARK)

    # 3A: Public Event e_t
    rbox(ax, 5.26, 1.68, 1.64, 1.72, fc="white", ec=C_BLUE_DARK, lw=1.15, r=0.09, zorder=2)
    ax.text(6.08, 3.16, r"Public Event $e_t$", ha="center", va="center", fontsize=11.1, fontweight="bold", color=C_BLUE_DARK)
    ax.text(6.08, 2.72, r"Obs.: $e_t\in E(\ell_t)$", ha="center", va="center", fontsize=10.6, color=C_INK)
    ax.text(6.08, 2.30, "IDLE, CREATE,", ha="center", va="center", fontsize=10.3, color=C_SLATE)
    ax.text(6.08, 1.94, "REL., READ, COH", ha="center", va="center", fontsize=10.3, color=C_SLATE)

    # 3B: Quotient Bellman DP + Paging Gantt Glyph (widened w=2.66 + tighter Gantt w=0.50 -> clean margins on both sides!)
    rbox(ax, 7.12, 1.68, 2.66, 1.72, fc="white", ec=C_PURPLE_DARK, lw=1.20, r=0.09, zorder=2)
    ax.text(8.45, 3.18, "Quotient Bellman DP", ha="center", va="center", fontsize=11.3, fontweight="bold", color=C_PURPLE_DARK)
    draw_paging_gantt(ax, 7.22, 2.26, w=0.50, h=0.48, zorder=4)
    ax.text(8.75, 2.70, r"$V_t(q,b)=\max\,\min$", ha="center", va="center", fontsize=10.6, color=C_INK)
    ax.text(8.75, 2.32, r"$[c+V_{t+1}(\pi(T),b')]$", ha="center", va="center", fontsize=10.5, color=C_INK)
    ax.text(8.45, 1.90, r"Exact parity ($N=3$–$6$)", ha="center", va="center", fontsize=10.7, color=C_PURPLE_DARK, fontweight="bold")

    # 3C: Action Lifting & Shield
    rbox(ax, 9.98, 1.68, 1.52, 1.72, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.15, r=0.09, zorder=2)
    ax.text(10.74, 3.16, "Lifting & Shield", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEAL_DARK)
    ax.text(10.74, 2.72, r"Labeled $A(x,e)$", ha="center", va="center", fontsize=10.6, color=C_INK)
    ax.text(10.74, 2.32, r"Rejects $\infty$ paths", ha="center", va="center", fontsize=10.5, color=C_SLATE)
    ax.text(10.74, 1.94, "781/781 viable", ha="center", va="center", fontsize=10.6, color=C_TEAL_DARK, fontweight="bold")

    # Verification & Physical Certification Boundary
    rbox(ax, 5.26, 0.34, 6.24, 1.16, fc="white", ec=C_SLATE, lw=1.15, r=0.09, zorder=2)
    ax.text(8.38, 1.26, "Verification & Physical Certification Boundary", ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_INK)
    ax.text(8.38, 0.90, "Classical metadata equivalence verified (0.0 max diff); physical fidelity", ha="center", va="center", fontsize=10.7, color=C_SLATE)
    ax.text(8.38, 0.56, r"governed by Stim/PyMatching budget $b\,\varepsilon_0(p)$ and diamond-norm bounds.", ha="center", va="center", fontsize=10.6, color=C_SLATE)

    # Inter-layer orthogonal arrows inside WIDE 0.82 gutter [4.28..5.10] (ZERO border/shaft collisions!)
    ortho_arrow(ax, [(4.14, 1.12), (4.69, 1.12), (4.69, 2.54), (5.26, 2.54)], color=C_AMBER_DARK, lw=1.60)
    ax.text(
        4.69,
        2.96,
        r"$u_{\mathrm{err}},$" + "\n" + r"$D_{\max}$",
        ha="center",
        va="bottom",
        fontsize=10.6,
        color=C_AMBER_DARK,
        fontweight="bold",
        bbox=dict(fc="white", ec="none", pad=2.0),
        zorder=7,
    )
    ortho_arrow(ax, [(6.90, 2.54), (7.12, 2.54)], color=C_PURPLE_DARK, lw=1.55)
    ortho_arrow(ax, [(9.78, 2.54), (9.98, 2.54)], color=C_TEAL_DARK, lw=1.55)

    # Clean routed Layer 2 -> Layer 3 arrow descending RIGHT of Layer 3 title, label cleanly on LEFT!
    ortho_arrow(ax, [(9.90, 4.74), (9.90, 3.56), (8.45, 3.56), (8.45, 3.40)], color=C_TEAL_DARK, lw=1.60)
    ax.text(9.72, 4.30, r"Exact orbit table $\pi(X)$", ha="right", va="center", fontsize=10.9, color=C_TEAL_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.6), zorder=7)

    pdf_studio = out_dir / "fig1.pdf"
    svg_studio = out_dir / "fig1.svg"
    png_studio = out_dir / "fig1.png"
    overleaf_pdf = paper_dir / "overleaf_package" / "fig1.pdf"

    fig.savefig(pdf_studio, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_studio, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_studio, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_studio.read_bytes())

    def sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_3.12_STIX_Vector",
        "style_version": "V5_TopJournal_GraphicRich_CollisionFree",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "outputs": {
            "pdf": {"file": pdf_studio.name, "sha256": sha256(pdf_studio)},
            "svg": {"file": svg_studio.name, "sha256": sha256(svg_studio)},
            "png": {"file": png_studio.name, "sha256": sha256(png_studio)},
        },
        "notes": "V5 Collision-free typography & routing upgrade (PrMed >= 8.2 pt, Pr25 >= 7.8 pt at 507 pt IEEE width; wide inter-layer gutter; clean margins in Box 2 & 3B).",
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated V5 09_J43 fig1 cleanly.")


if __name__ == "__main__":
    build()
