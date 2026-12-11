"""Saturation line chart, group size 16: measured 16-group grouped GEMM vs
1-group grouped GEMM x 16. Linear latency axis, log size axis.

Data: mi355x_saturation_b16.csv. Output: chart_saturation_lines_b16.png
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
for r in csv.DictReader(open(BASE / "mi355x_saturation_b16.csv")):
    rows.append({"mnk": float(r["avg_MNK"]),
                 "lat16": float(r["latency_16_gemms_us"]),
                 "lat1x16": 16 * float(r["latency_1_gemm_us"])})
rows.sort(key=lambda r: r["mnk"])
xs = np.array([r["mnk"] for r in rows])
lat16 = np.array([r["lat16"] for r in rows])
lat1x16 = np.array([r["lat1x16"] for r in rows])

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

ax.fill_between(xs, lat16, lat1x16, color=GREEN_SOFT, alpha=0.45, zorder=1)
ax.plot(xs, lat1x16, color=BLUE, lw=2.0, marker="o", ms=5.5, zorder=3,
        markeredgecolor="white", markeredgewidth=0.6,
        label="grouped GEMM · 1 group × 16")
ax.plot(xs, lat16, color=GREEN, lw=2.0, marker="o", ms=5.5, zorder=3,
        markeredgecolor="white", markeredgewidth=0.6,
        label="grouped GEMM · 16 groups (measured)")

ax.text(8.5e9, 1900,
        "gap = idle GPU capacity that\ngrouped dispatch reclaims",
        fontsize=8.5, color="#2e7d54", ha="left", va="top", linespacing=1.4,
        zorder=4)
ax.text(xs[-1], 2050,
        "lines converge — a single GEMM\nalready saturates the GPU",
        fontsize=8.5, color=SEC, ha="right", va="top", linespacing=1.4,
        zorder=4)

ax.set_ylim(240, 8800)
ax.set_xlabel("per-GEMM size — average M·N·K across the group (log scale)",
              fontsize=9.5, color=SEC)
ax.set_ylabel("latency (µs, log scale)", fontsize=9.5, color=SEC)
ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=SEC)

fig.text(0.095, 0.95,
         "As GEMMs grow, 16 grouped GEMMs approach the cost of 16 serial ones",
         fontsize=13.5, weight="bold", color=INK)
fig.text(0.095, 0.90,
         "torch._grouped_mm · MI355X · bf16 · real MoE expert shapes · "
         "group size 16 · CK-tile backend for both series",
         fontsize=9, color=SEC)
fig.savefig(BASE / "chart_saturation_lines_b16.png", dpi=200,
            facecolor="white")
ratios = lat16 / lat1x16
print("saved chart_saturation_lines_b16.png | ratios: "
      + ", ".join(f"{r:.2f}" for r in ratios))
