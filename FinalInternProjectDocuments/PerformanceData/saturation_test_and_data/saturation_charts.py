"""Saturation charts: why CK-tile loses its edge on big GEMMs.

Data: mi355x_saturation.csv — per MoE shape (group size 8):
  latency_8_gemms_us : measured grouped-GEMM op, 8 groups
  latency_1_gemm_us  : grouped-GEMM op with group size 1, same shape

Chart 1 (bars): per shape, measured 8-group op vs (1-group op x 8).
Chart 2 (points): ratio = lat8 / (8 * lat1) vs average M*N*K.

Outputs: chart_saturation_bars.png, chart_saturation_ratio.png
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
GREEN = "#4caf7d"          # measured grouped op (8 groups)
BLUE = "#5b9bd5"           # single-group op x 8
GREEN_SOFT = "#b9e6c9"

plt.rcParams.update({"font.family": "Segoe UI", "svg.fonttype": "none",
                     "text.color": INK})

SHORT = {"DeepSeek-V3": "DSv3", "DeepSeek-V2-Lite": "DSv2-Lite",
         "MiniMax-M3": "MiniMax", "Qwen3-30B-A3B": "Qwen3-30B",
         "Qwen3-235B-A22B": "Qwen3-235B"}

rows = []
for r in csv.DictReader(open(BASE / "mi355x_saturation.csv")):
    model, proj, _, mtag = r["case"].split("_")[0], None, None, None
    parts = r["case"].split("_")
    model = parts[0]
    proj = parts[1]
    mnk = float(r["avg_MNK"])
    mant, exp = f"{mnk:.1e}".split("e")
    rows.append({
        "label": f"{SHORT[model]} {proj} M{r['M']} · {mant}e{int(exp)}",
        "mnk": mnk,
        "lat8": float(r["latency_8_gemms_us"]),
        "lat1x8": 8 * float(r["latency_1_gemm_us"]),
    })
rows.sort(key=lambda r: r["mnk"])

def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUT, labelsize=8.5)
    ax.set_axisbelow(True)

# ============================ chart 1: paired bars ===========================
fig, ax = plt.subplots(figsize=(13.0, 5.6))
fig.subplots_adjust(left=0.065, right=0.985, top=0.84, bottom=0.24)
style(ax)
ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)

ix = np.arange(len(rows))
w = 0.38
lat8 = np.array([r["lat8"] for r in rows])
lat1x8 = np.array([r["lat1x8"] for r in rows])

ax.bar(ix - w / 2, lat8, w, color=GREEN, zorder=3,
       label="grouped GEMM · 8 groups (measured)")
ax.bar(ix + w / 2, lat1x8, w, color=BLUE, zorder=3,
       label="grouped GEMM · 1 group × 8")
ax.set_yscale("log")
ax.set_ylim(40, 9000)

for i, r in enumerate(rows):
    ratio = r["lat8"] / r["lat1x8"]
    ax.text(i, max(r["lat8"], r["lat1x8"]) * 1.12, f"{ratio:.2f}",
            ha="center", va="bottom", fontsize=7.5, weight="bold",
            color=SEC, zorder=4)

ax.set_xticks(ix)
ax.set_xticklabels([r["label"] for r in rows], rotation=45, ha="right",
                   fontsize=7.5, color=SEC)
ax.set_ylabel("latency (µs, log scale)", fontsize=9.5, color=SEC)
ax.set_xlabel("MoE grouped-GEMM shapes, sorted by average M·N·K →",
              fontsize=9.5, color=SEC, labelpad=6)
ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=SEC)
ax.text(0.012, 0.70,
        "pair label = ratio of the two bars\n(1.00 = 8 groups cost exactly "
        "8× one group)",
        fontsize=8, color=MUT, ha="left", va="top", linespacing=1.4,
        transform=ax.transAxes)

fig.text(0.065, 0.945,
         "Small GEMMs: 8 groups cost much less than 8× one — big GEMMs: "
         "almost exactly 8×",
         fontsize=13.5, weight="bold", color=INK)
fig.text(0.065, 0.895,
         "torch._grouped_mm · MI355X · bf16 · real MoE expert shapes, group "
         "size 8 — a single large GEMM already saturates the GPU",
         fontsize=9, color=SEC)
fig.savefig(BASE / "chart_saturation_bars.png", dpi=200, facecolor="white")
plt.close(fig)

# ============================ chart 2: ratio vs size =========================
fig, ax = plt.subplots(figsize=(9.0, 5.2))
fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.13)
style(ax)
ax.grid(True, color=GRID, lw=0.7, zorder=0)

x = np.array([r["mnk"] for r in rows])
y = lat8 / lat1x8
ax.set_xscale("log")
ax.axhline(1.0, color=MUT, lw=1.1, ls="--", zorder=2)
ax.axhspan(0.4, 1.0, facecolor=GREEN_SOFT, alpha=0.18, zorder=0)
ax.plot(x, y, color=GREEN, lw=1.2, alpha=0.55, zorder=2)
ax.scatter(x, y, s=42, color=GREEN, edgecolors="white", linewidths=0.6,
           zorder=3)

ax.text(x.min(), 1.015, "1.0 = full saturation: 8 groups cost exactly 8× one",
        fontsize=8, color=SEC, va="bottom", zorder=4)
ax.text(x.min(), 0.52,
        "below 1.0 = a single GEMM leaves the GPU\npartly idle — grouping "
        "reclaims that capacity",
        fontsize=8, color="#2e7d54", va="bottom", zorder=4, linespacing=1.4)

ax.set_ylim(0.45, 1.08)
ax.set_xlabel("per-GEMM size — average M·N·K across the group (log scale)",
              fontsize=9.5, color=SEC)
ax.set_ylabel("8-group latency ÷ (1-group latency × 8)", fontsize=9.5,
              color=SEC)

fig.text(0.09, 0.945, "GPU saturation: why the CK-tile advantage fades as "
         "GEMMs grow", fontsize=13.5, weight="bold", color=INK)
fig.text(0.09, 0.895,
         "torch._grouped_mm · MI355X · bf16 · real MoE expert shapes, group "
         "size 8 vs group size 1",
         fontsize=9, color=SEC)
fig.savefig(BASE / "chart_saturation_ratio.png", dpi=200, facecolor="white")
plt.close(fig)

# ==================== chart 3: latency lines converging ======================
fig, ax = plt.subplots(figsize=(9.2, 5.4))
fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.12)
style(ax)
ax.grid(True, color=GRID, lw=0.7, zorder=0)
ax.set_xscale("log")

xs = np.array([r["mnk"] for r in rows])
ax.fill_between(xs, lat8, lat1x8, color=GREEN_SOFT, alpha=0.45, zorder=1)
ax.plot(xs, lat1x8, color=BLUE, lw=2.0, marker="o", ms=5.5, zorder=3,
        markeredgecolor="white", markeredgewidth=0.6,
        label="grouped GEMM · 1 group × 8")
ax.plot(xs, lat8, color=GREEN, lw=2.0, marker="o", ms=5.5, zorder=3,
        markeredgecolor="white", markeredgewidth=0.6,
        label="grouped GEMM · 8 groups (measured)")

ax.text(5e9, 1450,
        "gap = idle GPU capacity that\ngrouped dispatch reclaims",
        fontsize=8.5, color="#2e7d54", ha="left", va="top", linespacing=1.4,
        zorder=4)
ax.text(xs[-1], lat8[-1] * 0.36,
        "lines meet — a single GEMM\nalready saturates the GPU",
        fontsize=8.5, color=SEC, ha="right", va="top", linespacing=1.4,
        zorder=4)

ax.set_ylim(0, 4700)
ax.set_xlabel("per-GEMM size — average M·N·K across the group (log scale)",
              fontsize=9.5, color=SEC)
ax.set_ylabel("latency (µs)", fontsize=9.5, color=SEC)
ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=SEC)

fig.text(0.09, 0.95,
         "As GEMMs grow, 8 grouped GEMMs approach the cost of 8 serial ones",
         fontsize=13.5, weight="bold", color=INK)
fig.text(0.09, 0.90,
         "torch._grouped_mm · MI355X · bf16 · real MoE expert shapes · "
         "CK-tile backend for both series",
         fontsize=9, color=SEC)
fig.savefig(BASE / "chart_saturation_lines.png", dpi=200, facecolor="white")
plt.close(fig)
print("saved chart_saturation_bars.png, chart_saturation_ratio.png, "
      "chart_saturation_lines.png")
