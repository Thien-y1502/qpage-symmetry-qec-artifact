import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SHARED_V2 = HERE.parent.parent.parent / "_SHARED_Q1_STUDIO_V2"
if (HERE.parent / "q1_figure_kit.py").exists():
    sys.path.insert(0, str(HERE.parent))
elif SHARED_V2.exists():
    sys.path.insert(0, str(SHARED_V2))

from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, style_axes, place_panel_top_legend, export_figure

apply_style("ieee_journal", base_font=9.8, title_font=10.1, tick_font=9.2, legend_font=8.6)

CSV_PATH = HERE / "plot_data.csv"
OVERLEAF_PDF = HERE.parent.parent / "overleaf_package" / "fig7.pdf"

df = pd.read_csv(CSV_PATH)
df["completed_bool"] = df["completed"].astype(str).str.lower() == "true"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 4.00), constrained_layout=True)

ctrls = [
    ("QPAGE_Typed_Minimax", "QPAGE\nTyped"),
    ("Blind_Quotient_Ctrl", "Blind\nQuotient"),
    ("Greedy_Myopic", "Greedy\nMyopic"),
    ("LRU_Tier_Mgr", "LRU\nTier"),
]
x = np.arange(len(ctrls))
w = 0.36

d1_counts = [int(df[(df["decoder_budget"] == 1) & (df["controller"] == c)]["completed_bool"].sum()) for c, _ in ctrls]
d2_counts = [int(df[(df["decoder_budget"] == 2) & (df["controller"] == c)]["completed_bool"].sum()) for c, _ in ctrls]

ax1.bar(x - w / 2, d1_counts, width=w, color=OI["orange"], edgecolor=OI["slate"], linewidth=0.8,
        label=r"$D_{\max}=1$ (FC/PC blocked)")
ax1.bar(x + w / 2, d2_counts, width=w, color=OI["blue"], edgecolor=OI["slate"], linewidth=0.8,
        label=r"$D_{\max}=2$ (FC/PC unlocked)")

for xi, (c1, c2) in enumerate(zip(d1_counts, d2_counts)):
    lbl1 = f"{c1}/12*" if xi == 3 else f"{c1}/12"
    x_shift = -0.05 if xi == 3 else 0.0
    ax1.text(xi - w / 2 + x_shift, c1 + 0.35, lbl1, ha="center", va="bottom",
             fontsize=8.8, fontweight="bold", color=OI["orange"])
    ax1.text(xi + w / 2, c2 + 0.35, f"{c2}/12", ha="center", va="bottom",
             fontsize=8.8, fontweight="bold", color=OI["blue"])

ax1.text(1.5, 17.5, "At $D_{\\max}=1$: QFT & QAOA deadlock ($0/4$);\n*LRU violates minimax window bound ($0/4$)",
         ha="center", va="center", fontsize=8.5, color=OI["slate"],
         bbox=dict(boxstyle="round,pad=0.25", facecolor=OI["orange_bg"], edgecolor=OI["orange"], lw=0.75))

ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in ctrls])
ax1.set_ylim(0, 21.0)
ax1.set_yticks([0, 3, 6, 9, 12])
ax1.set_ylabel("Completed traces (out of 12)")
style_axes(ax1, grid="major")

msd = df[(df["decoder_budget"] == 2) & (df["circuit"] == "MagicStateDistillation")].copy()
n_vals = sorted(msd["n_pages"].unique())
ctrl_styles = [
    ("QPAGE_Typed_Minimax", "QPAGE Typed", OI["blue"], "o", "-"),
    ("Blind_Quotient_Ctrl", "Blind Quotient", OI["purple"], "s", "--"),
    ("Greedy_Myopic", "Greedy Myopic", OI["green"], "^", "-."),
    ("LRU_Tier_Mgr", "LRU (violates bound)", OI["orange"], "D", ":"),
]
for c_key, lab, col, mk, ls in ctrl_styles:
    sub = msd[msd["controller"] == c_key].sort_values("n_pages")
    ax2.plot(sub["n_pages"], sub["total_cost"], color=col, marker=mk, linestyle=ls, label=lab)

ax2.set_xticks(n_vals)
ax2.set_xlim(5.6, 12.4)
ax2.set_ylim(185, 680)
ax2.set_xlabel(r"Logical pages $N$ (MSD, $D_{\max}=2$)")
ax2.set_ylabel("Realized circuit trace cost")
style_axes(ax2, grid="major")

y_qpage_n10 = float(msd[(msd["controller"] == "QPAGE_Typed_Minimax") & (msd["n_pages"] == 10)]["total_cost"].iloc[0])
y_lru_n10 = float(msd[(msd["controller"] == "LRU_Tier_Mgr") & (msd["n_pages"] == 10)]["total_cost"].iloc[0])
pct_save = 100.0 * (1.0 - y_qpage_n10 / y_lru_n10)
add_clean_lateral_callout(
    ax2,
    xy=(10, y_qpage_n10),
    xytext=(10.35, 236.0),
    text=rf"${pct_save:.1f}\%$ lower cost vs. LRU" + "\n" + r"($N=10$, minimax-compliant)",
    color=OI["blue"], side="left", ha="center", va="center", shrinkB=6.5, fontsize=8.5, bold=False,
    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=OI["blue"], lw=0.80, alpha=0.96),
)

place_panel_top_legend(ax1, ncol=1, fontsize=8.5, pad=6.0, title_above=True)
place_panel_top_legend(ax2, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
ax1.set_title(r"(a) Circuit Completion ($N=6$" + "\u2013" + r"$12$)", loc="left", pad=38)
ax2.set_title(r"(b) MSD Cost ($D_{\max}=2$)", loc="left", pad=38)

export_figure(
    fig,
    HERE,
    "fig7",
    overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[CSV_PATH],
    preset="ieee_journal",
    dpi=600,
    notes="Stim-backed QFT, QAOA, and Magic-State Distillation circuit workload traces N=6..12.",
)
