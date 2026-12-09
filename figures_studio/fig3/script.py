import sys
from pathlib import Path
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
OVERLEAF_PDF = HERE.parent.parent / "overleaf_package" / "fig3.pdf"

df = pd.read_csv(CSV_PATH).sort_values("n_pages")
N = df["n_pages"].to_numpy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.85), constrained_layout=True)

ax1.plot(N, df["labeled_placements"], color=OI["orange"], marker="o", linestyle="-",
         label=r"Full placements $N_{\mathrm{label}}$")
ax1.plot(N, df["typed_orbits"], color=OI["blue"], marker="s", linestyle="--",
         label=r"Typed orbits ($N_H = 1$)")
ax1.plot(N, df["blind_orbits"], color=OI["green"], marker="^", linestyle=":",
         label=r"Blind orbits (invalid $H\neq L$)")

ax1.set_yscale("log")
ax1.set_xticks(N)
ax1.set_xlim(2.5, 12.5)
ax1.set_ylim(5, 1.5e12)
ax1.set_xlabel(r"Logical pages $N$ ($M = 4$" + "\u2013" + r"$12$ slots)")
ax1.set_ylabel("Placement states / orbit classes")
style_axes(ax1, grid="major")

y_n12_full = float(df[df["n_pages"] == 12]["labeled_placements"].iloc[0])
add_clean_lateral_callout(
    ax1,
    xy=(12, y_n12_full),
    xytext=(5.8, 3.0e8),
    text=r"$N=12$: $5.33\times 10^{10} \to 424$" + "\n" + r"($1.26\times 10^{8}$-fold reduction)",
    color=OI["orange"], side="left", ha="center", va="center", shrinkB=7.0, fontsize=8.5, bold=False,
)

full_df = df[df["full_dp_executed"] == True]
ax2.plot(full_df["n_pages"], full_df["full_median_ms"], color=OI["orange"], marker="o", linestyle="-",
         label=r"Full-state DP ($N=3$" + "\u2013" + r"$6$)")
y_q = df["typed_median_ms"].to_numpy()
ylo = (y_q - df["typed_q1_ms"].to_numpy()).clip(min=0.0)
yhi = (df["typed_q3_ms"].to_numpy() - y_q).clip(min=0.0)
ax2.errorbar(N, y_q, yerr=[ylo, yhi], color=OI["blue"], marker="s", linestyle="--", capsize=3.2,
             label=r"Typed-quotient ($N=3$" + "\u2013" + r"$12$)")

ax2.axvspan(6.8, 12.5, color=OI["slate_bg"], alpha=0.92, zorder=0)
ax2.text(9.65, 1.4e4, "Full-state DP\nintractable locally\n" + r"($1.44\times 10^6$" + "\u2013" + r"$5.33\times 10^{10}$ states)",
         ha="center", va="center", fontsize=8.5, color=OI["slate"],
         bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=OI["grey"], lw=0.75))

ax2.set_yscale("log")
ax2.set_xticks(N)
ax2.set_xlim(2.5, 12.5)
ax2.set_ylim(2.2, 5.5e5)
ax2.set_xlabel(r"Logical pages $N$ ($H=2$, $B_{\max}=4$)")
ax2.set_ylabel("Median CPU solve time (ms)")
style_axes(ax2, grid="major")

y_n6_full = float(full_df[full_df["n_pages"] == 6]["full_median_ms"].iloc[0])
add_clean_lateral_callout(
    ax2,
    xy=(6, y_n6_full),
    xytext=(4.6, 8.8e4),
    text=r"$N=6$: $11{,}962 \to 23.8\;\mathrm{ms}$" + "\n" + r"($502.8\times$ CPU speedup)",
    color=OI["blue"], side="left", ha="center", va="center", shrinkB=7.5, fontsize=8.5, bold=False,
)

place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
place_panel_top_legend(ax2, ncol=1, fontsize=8.5, pad=6.0, title_above=True)
ax1.set_title("(a) State-Space Compression", loc="left", pad=38)
ax2.set_title("(b) Exact Crossover & Scaling", loc="left", pad=38)

export_figure(
    fig,
    HERE,
    "fig3",
    overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[CSV_PATH],
    preset="ieee_journal",
    dpi=600,
    notes="Combinatorial state compression and CPU solve-time scaling N=3..12.",
)
