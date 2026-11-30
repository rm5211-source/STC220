"""
Draft v2: "Pure Consensus vs. Our Board" slope chart.

Replaces the bar chart with a two-column slope chart: left column ranks
players by pure RAR (no team context, "what a generic consensus board would
say"), right column ranks the same pool by our own need-adjusted targetScore
("where we actually have them"). A line connects each player's position in
both columns -- players who jump up are undervalued by pure RAR but a
priority for our specific needs; players who fall are good players we're
just not prioritizing right now. This is the single most direct visual
answer to "are these our targets or targets in general."

This is a SEPARATE experiment from build_target_charts.py / the submitted
Draft Plan -- does not touch the original chart or data files.
"""
import json

import numpy as np
import matplotlib.pyplot as plt

INK = "#23262b"
MUTED = "#83817a"
HITTER_ACCENT = "#8a2e2e"
PITCHER_ACCENT = "#2a4a6b"
GOLD = "#866D4B"
CARD_BG = "#ffffff"

HIT_TARGETS = {"C": 3, "1B": 2, "2B": 2, "3B": 2, "SS": 2, "OF": 6, "DH": 2}
HIT_CURRENT = {"C": 1, "1B": 0, "2B": 1, "3B": 1, "SS": 1, "OF": 3, "DH": 1}
PIT_TARGETS = {"Starter": 5, "Reliever": 10}
PIT_CURRENT = {"Starter": 3, "Reliever": 7}
NEED_SCALE = 1.0
TOP_N = 10  # top N by EACH ranking; shown set = union, so usually 10-18 total


def need_frac(current, target):
    if target <= 0:
        return 0
    return max(0, min(1, (target - current) / target))


def load_pool(json_path, current_map, target_map, group):
    data = json.load(open("var_model/" + json_path))
    pool = [p for p in data if p.get("source") == "pool"]
    for p in pool:
        nf = need_frac(current_map.get(p["role"], 0), target_map.get(p["role"], 1))
        p["needFrac"] = nf
        p["targetScore"] = p["zRar"] + nf * NEED_SCALE
        p["group"] = group
    return pool


pool = (load_pool("draft_board_hitters_data.json", HIT_CURRENT, HIT_TARGETS, "HITTER")
        + load_pool("draft_board_data.json", PIT_CURRENT, PIT_TARGETS, "PITCHER"))

by_rar = sorted(pool, key=lambda p: -p["rar"])
by_board = sorted(pool, key=lambda p: -p["targetScore"])

top_consensus = {p["name"] for p in by_rar[:TOP_N]}
top_board = {p["name"] for p in by_board[:TOP_N]}
shown_names = top_consensus | top_board
shown = [p for p in pool if p["name"] in shown_names]

# re-rank LOCALLY within the shown set only, so the chart's two columns are
# a clean 1..N instead of spanning the full ~300-player pool
shown_by_rar = sorted(shown, key=lambda p: -p["rar"])
shown_by_board = sorted(shown, key=lambda p: -p["targetScore"])
for i, p in enumerate(shown_by_rar):
    p["consensusRank"] = i + 1
for i, p in enumerate(shown_by_board):
    p["boardRank"] = i + 1

n = len(shown)
print(f"Showing {n} players ({len(top_consensus & top_board)} overlap between the two top-{TOP_N} lists)")

fig, ax = plt.subplots(figsize=(13.2, 4.6))
fig.patch.set_facecolor(CARD_BG)
ax.set_facecolor(CARD_BG)

X_LEFT, X_RIGHT = 0.0, 1.0

for p in shown:
    color = HITTER_ACCENT if p["group"] == "HITTER" else PITCHER_ACCENT
    y0 = n - p["consensusRank"] + 1
    y1 = n - p["boardRank"] + 1
    moved = p["consensusRank"] - p["boardRank"]  # positive = moved UP onto our board
    lw = 1.1 if abs(moved) <= 1 else min(1.1 + abs(moved) * 0.35, 4.5)
    alpha = 0.45 if abs(moved) <= 1 else 0.9
    ax.plot([X_LEFT, X_RIGHT], [y0, y1], color=color, linewidth=lw, alpha=alpha, zorder=2,
            solid_capstyle="round")
    ax.scatter([X_LEFT, X_RIGHT], [y0, y1], s=38, color=color, zorder=3, edgecolors=CARD_BG, linewidths=1.0)

    label = f"{p['name']}"
    ax.text(X_LEFT - 0.025, y0, label, ha="right", va="center", fontsize=9.3, color=INK)
    tag = ""
    if moved >= 4:
        tag = "  ▲ need"
    elif moved <= -4:
        tag = "  ▽"
    ax.text(X_RIGHT + 0.025, y1, f"{p['name']}{tag}", ha="left", va="center", fontsize=9.3,
            color=INK, fontweight=("bold" if moved >= 4 else "normal"))

ax.set_xlim(-0.65, 1.65)
ax.set_ylim(0.3, n + 1.0)
ax.set_xticks([])
ax.text(X_LEFT, n + 1.55, "Pure RAR", ha="center", va="bottom", fontsize=12, color=INK, fontweight="bold")
ax.text(X_LEFT, n + 1.15, "(no team context)", ha="center", va="bottom", fontsize=9.5, color=MUTED)
ax.text(X_RIGHT, n + 1.55, "Our Draft Board", ha="center", va="bottom", fontsize=12, color=INK, fontweight="bold")
ax.text(X_RIGHT, n + 1.15, "(value + need)", ha="center", va="bottom", fontsize=9.5, color=MUTED)
ax.get_yaxis().set_visible(False)
for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_title("Pure Consensus vs. Our Draft Board", fontsize=14.5, color=INK, pad=16, loc="left")

from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], color=HITTER_ACCENT, lw=2.5, label="Hitter"),
    Line2D([0], [0], color=PITCHER_ACCENT, lw=2.5, label="Pitcher"),
    Line2D([0], [0], color=MUTED, lw=3.5, label="Bigger jump = need moved them up our board"),
]
ax.legend(handles=legend_handles, loc="upper center", fontsize=9.2, frameon=False,
          bbox_to_anchor=(0.5, -0.06), ncol=3, columnspacing=1.4, handletextpad=0.5)
ax.set_ylim(-0.6, n + 2.0)

plt.savefig("targets_slope.png", dpi=200, facecolor=CARD_BG, bbox_inches="tight")
plt.close()
print("Saved targets_slope.png")
