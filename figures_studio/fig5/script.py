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

from q1_figure_kit import OI, apply_style, style_axes, ortho_callout, place_top_legend, export_figure

apply_style("ieee_journal", base_font=10.0, title_font=10.2, tick_font=9.5, legend_font=9.0)

CSV_PATH = HERE / "plot_data.csv"
OVERLEAF_PDF = HERE.parent.parent / "overleaf_package" / "fig5.pdf"

df = pd.read_csv(CSV_PATH)
sub = df[df["decoder_budget"] == 2].copy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.95), constrained_layout=True)

cases = [
    (0.001, 5, OI["green"], "o", "-", r"$p=0.001,\; d_2=5$"),
    (0.003, 5, OI["blue"], "s", "--", r"$p=0.003,\; d_2=5$ (baseline)"),
    (0.003, 7, OI["purple"], "D", ":", r"$p=0.003,\; d_2=7$ (high QEC)"),
    (0.005, 5, OI["orange"], "^", "-.", r"$p=0.005,\; d_2=5$ (near thresh.)"),
]
for p_val, d2, col, mk, ls, lab in cases:
    csub = sub[(sub["physical_p"] == p_val) & (sub["d_prot"] == d2)].sort_values("error_budget_b")
    ax1.plot(csub["error_budget_b"], csub["val_empty"], color=col, marker=mk, linestyle=ls, label=lab)

ax1.set_xticks([0, 1, 2, 3, 4, 6])
ax1.set_ylim(12, 41)
ax1.set_xlabel(r"Error-budget quanta $b$ (cap $b\,\varepsilon_0(p)$)")
ax1.set_ylabel(r"Optimal minimax cost $V_0(\ell_{\bot}, b)$")
ax1.set_title("(a) Cost vs. Budget Across QEC Regimes")
style_axes(ax1, grid="major")

y_d7_b4 = float(sub[(sub["physical_p"] == 0.003) & (sub["d_prot"] == 7) & (sub["error_budget_b"] == 4)]["val_empty"].iloc[0])
ortho_callout(
    ax1,
    r"$d_2=7$: $3.3\times$ lower $\widehat{p}_L$," + "\n" + r"$+2.41$ MWPM cost",
    xy=(4, y_d7_b4),
    xytext=(2.1, 25.0),
    color=OI["purple"],
    mode="hv",
    fontsize=9.0,
)

b_df = df[(df["physical_p"] == 0.003) & (df["d_prot"] == 5)].copy()
r1 = b_df[b_df["decoder_budget"] == 1].sort_values("error_budget_b")
r2 = b_df[b_df["decoder_budget"] == 2].sort_values("error_budget_b")

ax2.plot(r1["error_budget_b"], r1["viable_orbits"], color=OI["orange"], marker="o", linestyle="--",
         label=r"Restricted ($D_{\max}=1$, FC/PC off)")
ax2.plot(r2["error_budget_b"], r2["viable_orbits"], color=OI["blue"], marker="s", linestyle="-",
         label=r"Full-Tier ($D_{\max}=2$, FC/PC on)")
ax2.fill_between(r1["error_budget_b"], r1["viable_orbits"], r2["viable_orbits"],
                 color=OI["blue"], alpha=0.14, label="Cold-tier deadlock resolved")

ax2.set_xticks([0, 1, 2, 3, 4, 6])
ax2.set_ylim(0, 9.5)
ax2.set_xlabel(r"Error-budget quanta $b$ ($N=5$, $(2,2,1)$, $H=3$)")
ax2.set_ylabel("Viable typed orbits (out of 50)")
ax2.set_title("(b) Cold-Tier Viability From FC/PC Unlock")
style_axes(ax2, grid="major")
place_top_legend(fig, ncol=4, y=0.81, top_margin=0.76, fontsize=9.0, columnspacing=0.8, handletextpad=0.3)

ortho_callout(
    ax2,
    r"$+40\%$ viable orbits" + "\n" + r"($5 \to 7$ via FC/PC)",
    xy=(3, 7),
    xytext=(1.45, 7.9),
    color=OI["blue"],
    mode="hv",
    fontsize=9.0,
)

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
