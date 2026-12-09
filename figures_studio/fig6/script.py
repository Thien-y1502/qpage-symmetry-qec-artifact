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

from q1_figure_kit import OI, apply_style, style_axes, ortho_callout, place_top_legend, export_figure

apply_style("ieee_journal", base_font=10.0, title_font=10.2, tick_font=9.5, legend_font=9.0)

CSV_PATH = HERE / "plot_data.csv"
OVERLEAF_PDF = HERE.parent.parent / "overleaf_package" / "fig6.pdf"

df = pd.read_csv(CSV_PATH)
life = df[df["panel"] == "lifecycle_781"].copy()
sat = df[df["panel"] == "viability_saturation"].copy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.90), constrained_layout=True)

x = np.arange(len(life))
colors = [OI["blue"], OI["green"], OI["orange"]]
ax1.bar(x, life["success_pct"], width=0.58, color=colors, edgecolor=OI["slate"], linewidth=0.8)

for xi, row in enumerate(life.itertuples()):
    ax1.text(xi, row.success_pct - 1.35,
             f"{int(row.n_success)}/781\n({row.success_pct:.2f}%)",
             ha="center", va="top", fontsize=9.0, fontweight="bold", color="white")
    ax1.text(xi, row.success_pct + 0.35, f"cost={row.mean_cost:.2f}",
             ha="center", va="bottom", fontsize=9.0, color=OI["slate"])

ax1.text(2.0, 94.2, "9 failures\n(budget)", ha="center", va="center",
         fontsize=9.0, fontweight="bold", color="white")

ax1.set_xticks(x)
ax1.set_xticklabels(["Exact DP", "Viability\nShield", "Greedy"])
ax1.set_ylim(92.0, 102.8)
ax1.set_ylabel("Completed lifecycle histories (%)")
ax1.set_title("(a) 781 Legal Histories: Viability vs. Greedy")
style_axes(ax1, grid="major")

styles = [
    (3, 1, OI["blue"], "o", "--", r"$N=3, D_{\max}=1$"),
    (3, 2, OI["blue"], "o", "-", r"$N=3, D_{\max}=2$"),
    (5, 1, OI["green"], "s", "--", r"$N=5, D_{\max}=1$"),
    (5, 2, OI["green"], "s", "-", r"$N=5, D_{\max}=2$"),
    (6, 1, OI["orange"], "^", "--", r"$N=6, D_{\max}=1$"),
    (6, 2, OI["orange"], "^", "-", r"$N=6, D_{\max}=2$"),
]
for n_p, d_b, col, mk, ls, lab in styles:
    sub = sat[(sat["n_pages"] == n_p) & (sat["decoder_budget"] == d_b)].sort_values("error_budget_b")
    ax2.plot(sub["error_budget_b"], sub["viable_orbit_pct"], color=col, marker=mk, linestyle=ls, label=lab)

ax2.set_xticks([0, 1, 2, 3, 4, 5, 6])
ax2.set_ylim(0, 95)
ax2.set_xlabel(r"Error-budget quanta $b$ ($p=0.003$, $d_2=5$, $H=3$)")
ax2.set_ylabel("Viable typed orbits (%)")
ax2.set_title("(b) Decoder-Capacity Saturation")
style_axes(ax2, grid="major")
place_top_legend(fig, ncol=3, y=0.82, top_margin=0.77, fontsize=9.0, columnspacing=0.9, handlelength=1.8)

ortho_callout(
    ax2,
    r"$N=6$: $+50\%$ viable" + "\n" + r"($14.5\% \to 21.7\%$)",
    xy=(3, 21.74),
    xytext=(1.35, 51.0),
    color=OI["orange"],
    mode="hv",
    fontsize=9.0,
)

export_figure(
    fig,
    HERE,
    "fig6",
    overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[CSV_PATH],
    preset="ieee_journal",
    dpi=600,
    notes="Lifecycle viability on 781 histories and multi-scale decoder capacity saturation.",
)
