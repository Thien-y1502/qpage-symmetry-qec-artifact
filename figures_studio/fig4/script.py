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
OVERLEAF_PDF = HERE.parent.parent / "overleaf_package" / "fig4.pdf"

df = pd.read_csv(CSV_PATH)
qec = df[df["source"] == "qec_blind_horizon"].copy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.85), constrained_layout=True)

styles = {
    3: (OI["orange"], "o", "-", r"$N=3$, $(2,1,1)$: $71$" + "\u2013" + r"$320$"),
    4: (OI["blue"], "s", "--", r"$N=4$, $(2,1,1)$: $187$" + "\u2013" + r"$388$"),
    5: (OI["green"], "^", "-.", r"$N=5$, $(2,2,1)$: $454$" + "\u2013" + r"$938$"),
}
for n_p, (col, mk, ls, lab) in styles.items():
    sub = qec[qec["n_pages"] == n_p].sort_values("horizon")
    ax1.plot(sub["horizon"], sub["blind_mismatches"], color=col, marker=mk, linestyle=ls, label=lab)

ax1.set_xticks([1, 2, 3, 4])
ax1.set_xlim(0.8, 4.2)
ax1.set_ylim(0, 1420)
ax1.set_xlabel(r"Planning horizon $H$")
ax1.set_ylabel("Protection-blind Bellman mismatches")
style_axes(ax1, grid="major")

y_n5_h2 = float(qec[(qec["n_pages"] == 5) & (qec["horizon"] == 2)]["blind_mismatches"].iloc[0])
add_clean_lateral_callout(
    ax1,
    xy=(2, y_n5_h2),
    xytext=(2.15, 1140),
    text=r"$N=5, H=2$: $858$ errors" + "\n" + r"($N=6, H=2$: $10{,}186$ / $5.10\%$)",
    color=OI["slate"], side="left", ha="center", va="center", shrinkB=7.0, fontsize=8.6, bold=False,
)

froz = df[df["source"] == "frozen_3page_pilot"].sort_values("horizon")
H = froz["horizon"].to_numpy()
x = np.arange(len(H))
w = 0.36
ax2.bar(x - w / 2, froz["blind_mismatches"], width=w, color=OI["orange"], edgecolor=OI["slate"],
        linewidth=0.8, label="Protection-blind quotient errors")
ax2.bar(x + w / 2, np.zeros_like(H), width=w, color=OI["blue"], edgecolor=OI["slate"], linewidth=0.8,
        label=r"Typed quotient errors ($0$ across $H$)")

for xi, val in zip(x, froz["blind_mismatches"]):
    ax2.text(xi - w / 2, val + 3.5, f"{int(val)}", ha="center", va="bottom",
             fontsize=9.0, fontweight="bold", color=OI["orange"])
    ax2.text(xi + w / 2, 3.5, "0", ha="center", va="bottom",
             fontsize=9.0, fontweight="bold", color=OI["blue"])

ax2.set_xticks(x)
ax2.set_xticklabels([f"$H={int(h)}$" for h in H])
ax2.set_ylim(0, 245)
ax2.set_xlabel(r"Planning horizon $H$ (3-page validation case)")
ax2.set_ylabel("Bellman value mismatches")
style_axes(ax2, grid="major")

ax2.text(1.05, 178, r"Counterexample ($H=1, b=0$):" + "\n" + r"$V_{\mathrm{full}}=6.00 \neq V_{\mathrm{blind}}=4.45$",
         fontsize=8.6, color=OI["slate"], ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.28", facecolor=OI["orange_bg"], edgecolor=OI["orange"], lw=0.8))

place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
place_panel_top_legend(ax2, ncol=1, fontsize=8.5, pad=6.0, title_above=True)
ax1.set_title(r"(a) Blind Failures Across $N$ and $H$", loc="left", pad=46)
ax2.set_title("(b) Typed Exactness vs. Blind Failure", loc="left", pad=46)

export_figure(
    fig,
    HERE,
    "fig4",
    overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[CSV_PATH],
    preset="ieee_journal",
    dpi=600,
    notes="Protection-blind negative control mismatches across N and H plus 3-page validation case.",
)
