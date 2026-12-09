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
OVERLEAF_PDF = HERE.parent.parent / "overleaf_package" / "fig2.pdf"

df = pd.read_csv(CSV_PATH)
p_vals = sorted(df["physical_p"].unique())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.85), constrained_layout=True)

d_specs = [
    (3, r"Fast tier ($d_1=3$, $17$ qubits)", OI["orange"], "o", "-"),
    (5, r"Protected ($d_2=5$, $49$ qubits)", OI["blue"], "s", "--"),
    (7, r"High-Protected ($d_2=7$, $97$ qubits)", OI["green"], "^", "-."),
]

for d, lbl, col, mk, ls in d_specs:
    sub = df[df["distance"] == d].sort_values("physical_p")
    xs = sub["physical_p"].to_numpy()
    ys = sub["p_L_per_cycle"].to_numpy()
    lo = (ys - sub["p_L_cycle_ci95_lo"].to_numpy()).clip(min=1e-7)
    hi = (sub["p_L_cycle_ci95_hi"].to_numpy() - ys).clip(min=0.0)
    ax1.errorbar(xs, ys, yerr=[lo, hi], label=lbl, color=col, marker=mk, linestyle=ls, capsize=3.5)

ax1.set_yscale("log")
ax1.set_xticks(p_vals)
ax1.set_xticklabels([f"{p:.3f}" for p in p_vals])
ax1.set_xlim(0.0007, 0.0053)
ax1.set_ylim(1.2e-6, 2.2e-1)
ax1.set_xlabel(r"Physical depolarizing error rate $p$")
ax1.set_ylabel(r"Per-cycle logical error rate $\widehat{p}_L$")
ax1.set_title(r"(a) Stim Rotated Surface-Code Error Rate")
style_axes(ax1, grid="major")

y_d3_p1 = float(df[(df["distance"] == 3) & (df["physical_p"] == 0.001)]["p_L_per_cycle"].iloc[0])
y_d7_p1 = float(df[(df["distance"] == 7) & (df["physical_p"] == 0.001)]["p_L_per_cycle"].iloc[0])
ratio_a = y_d3_p1 / y_d7_p1
ortho_callout(
    ax1,
    rf"${ratio_a:.0f}\times$ suppression" + "\n" + r"($d=3 \to 7$, $p=0.001$)",
    xy=(0.001, y_d7_p1),
    xytext=(0.0029, 3.6e-6),
    color=OI["green"],
    mode="hv",
    fontsize=9.2,
)

p_specs = [
    (0.001, r"$p = 0.001$", OI["green"], "o", "-."),
    (0.003, r"$p = 0.003$ (baseline)", OI["blue"], "s", "-"),
    (0.005, r"$p = 0.005$", OI["orange"], "^", "--"),
]
q_ticks = [17, 49, 97]
for pval, lbl, col, mk, ls in p_specs:
    sub = df[df["physical_p"] == pval].sort_values("active_qubits")
    xs = sub["active_qubits"].to_numpy()
    ys = sub["mwpm_us_per_shot_median"].to_numpy()
    lo = (ys - sub["mwpm_us_per_shot_q1"].to_numpy()).clip(min=0.0)
    hi = (sub["mwpm_us_per_shot_q3"].to_numpy() - ys).clip(min=0.0)
    ax2.errorbar(xs, ys, yerr=[lo, hi], label=lbl, color=col, marker=mk, linestyle=ls, capsize=3.2)

ax2.set_yscale("log")
ax2.set_xticks(q_ticks)
ax2.set_xticklabels(["17\n($d=3$)", "49\n($d=5$)", "97\n($d=7$)"])
ax2.set_xlim(11, 104)
ax2.set_ylim(0.12, 115.0)
ax2.set_xlabel(r"Active physical qubits per logical page ($2d^2 - 1$)")
ax2.set_ylabel(r"MWPM decode latency ($\mu\mathrm{s}$/shot)")
ax2.set_title("(b) PyMatching Latency vs. Qubit Footprint")
style_axes(ax2, grid="major")
place_top_legend(fig, ncol=3, y=0.82, top_margin=0.77, fontsize=9.0)

sub_p3 = df[df["physical_p"] == 0.003].sort_values("active_qubits")
lat_d3 = float(sub_p3["mwpm_us_per_shot_median"].iloc[0])
lat_d7 = float(sub_p3["mwpm_us_per_shot_median"].iloc[-1])
ratio_b = lat_d7 / lat_d3
ortho_callout(
    ax2,
    rf"${ratio_b:.1f}\times$ latency jump" + "\n" + r"($d=3 \to 7$, $p=0.003$)",
    xy=(97, lat_d7),
    xytext=(50, 0.55),
    color=OI["blue"],
    mode="hv",
    fontsize=9.2,
)

export_figure(
    fig,
    HERE,
    "fig2",
    overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[CSV_PATH],
    preset="ieee_journal",
    dpi=600,
    notes="Stim and PyMatching QEC calibration matching V2 demo standard.",
)
