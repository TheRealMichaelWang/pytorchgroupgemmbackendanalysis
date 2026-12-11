"""Saturation line chart, group size 24: measured 16-group grouped GEMM vs
1-group grouped GEMM x 16. Linear latency axis, log size axis.

Data: mi355x_saturation_b24.csv. Output: chart_saturation_lines_b24.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).parent

INK = "#1a1a1a"; SEC = "#52514e"; MUT = "#898781"
GRID = "#e1e0d9"; AXIS = "#c3c2b7"
GREEN = "#4caf7d"; GREEN_SOFT = "#b9e6c9"
BLUE = "#5b9bd5"

plt.rcParams.update({"font.family": "Segoe UI", "svg.fonttype": "none",
                     "text.color": INK})

rows = []
for r in csv.DictReader(open(BASE / "mi355x_saturation_b24.csv")):
    rows.append({"mnk": float(r["avg_MNK"]),
                 "lat24": float(r["latency_24_gemms_us"]),
                 "lat1x24": 24 * float(r["latency_1_gemm_us"])})
rows.sort(key=lambda r: r["mnk"])
xs = np.array([r["mnk"] for r in rows])
lat24 = np.array([r["lat24"] for r in rows])
lat1x24 = np.array([r["lat1x24"] for r in rows])

fig, ax = plt.subplots(figsize=(9.2, 5.4))
fig.subplots_adjust(left=0.095, right=0.97, top=0.86, bottom=0.12)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
ax.tick_params(colors=MUT, labelsize=8.5)
ax.grid(True, color=GRID, lw=0.7, zorder=0)
ax.set_axisbelow(True)
ax.set_xscale("log")
ax.set_yscale("log")

ax.fill_between(xs, lat24, lat1x24, color=GREEN_SOFT, alpha=0.45, zorder=1)
ax.plot(xs, lat1x24, color=BLUE, lw=2.0, marker="o", ms=5.5, zorder=3,
        markeredgecolor="white", markeredgewidth=0.6,
        label="grouped GEMM · 1 group × 24")
ax.plot(xs, lat24, color=GREEN, lw=2.0, marker="o", ms=5.5, zorder=3,
        markeredgecolor="white", markeredgewidth=0.6,
        label="grouped GEMM · 24 groups (measured)")

ax.text(1.6e10, 4600,
        "gap = idle GPU capacity that\ngrouped dispatch reclaims",
        fontsize=8.5, color="#2e7d54", ha="left", va="top", linespacing=1.4,
        zorder=4)
ax.text(xs[-1], 3500,
        "lines converge — a single GEMM\nalready saturates the GPU",
        fontsize=8.5, color=SEC, ha="right", va="top", linespacing=1.4,
        zorder=4)

ax.set_ylim(560, 18500)
ax.set_xlabel("per-GEMM size — average M·N·K across the group (log scale)",
              fontsize=9.5, color=SEC)
ax.set_ylabel("latency (µs, log scale)", fontsize=9.5, color=SEC)
ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=SEC)

fig.text(0.095, 0.95,
         "As GEMMs grow, 24 grouped GEMMs approach the cost of 24 serial ones",
         fontsize=13.5, weight="bold", color=INK)
fig.text(0.095, 0.90,
         "torch._grouped_mm · MI355X · bf16 · real MoE expert shapes · "
         "group size 24 · CK-tile backend for both series",
         fontsize=9, color=SEC)
fig.savefig(BASE / "chart_saturation_lines_b24.png", dpi=200,
            facecolor="white")
ratios = lat24 / lat1x24
print("saved chart_saturation_lines_b24.png | ratios: "
      + ", ".join(f"{r:.2f}" for r in ratios))
