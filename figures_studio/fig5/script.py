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
OVERLEAF_PDF = HERE.parent.parent / "overleaf_package" / "fig5.pdf"

df = pd.read_csv(CSV_PATH)
sub = df[df["decoder_budget"] == 2].copy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.90), constrained_layout=True)

cases = [
    (0.001, 5, OI["green"], "o", "-", r"$p=0.001,\; d_2=5$"),
    (0.003, 5, OI["blue"], "s", "--", r"$p=0.003,\; d_2=5$ (base)"),
    (0.003, 7, OI["purple"], "D", ":", r"$p=0.003,\; d_2=7$ (high QEC)"),
    (0.005, 5, OI["orange"], "^", "-.", r"$p=0.005,\; d_2=5$ (thresh.)"),
]
for p_val, d2, col, mk, ls, lab in cases:
    csub = sub[(sub["physical_p"] == p_val) & (sub["d_prot"] == d2)].sort_values("error_budget_b")
    ax1.plot(csub["error_budget_b"], csub["val_empty"], color=col, marker=mk, linestyle=ls, label=lab)

ax1.set_xticks([0, 1, 2, 3, 4, 6])
ax1.set_xlim(-0.35, 6.35)
ax1.set_ylim(12, 46)
ax1.set_xlabel(r"Error-budget quanta $b$ (cap $b\,\varepsilon_0(p)$)")
ax1.set_ylabel(r"Optimal minimax cost $V_0(\ell_{\bot}, b)$")
style_axes(ax1, grid="major")

y_d7_b4 = float(sub[(sub["physical_p"] == 0.003) & (sub["d_prot"] == 7) & (sub["error_budget_b"] == 4)]["val_empty"].iloc[0])
add_clean_lateral_callout(
    ax1,
    xy=(4, y_d7_b4),
    xytext=(3.55, 36.8),
    text=r"$d_2=7$: $3.3\times$ lower $\widehat{p}_L$," + "\n" + r"$+2.41$ MWPM cost",
    color=OI["purple"], side="left", ha="center", va="center", shrinkB=7.0, fontsize=8.5, bold=False,
)

b_df = df[(df["physical_p"] == 0.003) & (df["d_prot"] == 5)].copy()
r1 = b_df[b_df["decoder_budget"] == 1].sort_values("error_budget_b")
r2 = b_df[b_df["decoder_budget"] == 2].sort_values("error_budget_b")

ax2.plot(r1["error_budget_b"], r1["viable_orbits"], color=OI["orange"], marker="o", linestyle="--",
         label=r"Restricted ($D_{\max}=1$)")
ax2.plot(r2["error_budget_b"], r2["viable_orbits"], color=OI["blue"], marker="s", linestyle="-",
         label=r"Full-Tier ($D_{\max}=2$)")
ax2.fill_between(r1["error_budget_b"], r1["viable_orbits"], r2["viable_orbits"],
                 color=OI["blue"], alpha=0.14, label="Cold-tier unlock")

ax2.set_xticks([0, 1, 2, 3, 4, 6])
ax2.set_xlim(-0.35, 6.35)
ax2.set_ylim(0, 9.6)
ax2.set_xlabel(r"Error-budget quanta $b$ ($N=5$, $(2,2,1)$, $H=3$)")
ax2.set_ylabel("Viable typed orbits (out of 50)")
style_axes(ax2, grid="major")

add_clean_lateral_callout(
    ax2,
    xy=(3, 7),
    xytext=(1.75, 8.0),
    text=r"$+40\%$ viable orbits" + "\n" + r"($5 \to 7$ via FC/PC)",
    color=OI["blue"], side="left", ha="center", va="center", shrinkB=7.0, fontsize=8.5, bold=False,
)

place_panel_top_legend(ax1, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
place_panel_top_legend(ax2, ncol=2, fontsize=8.5, pad=6.0, title_above=True)
ax1.set_title("(a) Cost vs. Budget Across QEC", loc="left", pad=38)
ax2.set_title("(b) Cold-Tier Viability Unlock", loc="left", pad=38)

export_figure(
    fig,
    HERE,
    "fig5",
    overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[CSV_PATH],
    preset="ieee_journal",
    dpi=600,
    notes="QEC noise regime trade-offs and FC/PC Cold-tier viability unlock.",
)
