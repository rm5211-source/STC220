"""
Builds THREE candidate visualizations of "our top targets vs. pure consensus"
for side-by-side comparison, all from the same underlying data prep:
  1. targets_dumbbell.png   -- dumbbell plot, one row per player
  2. targets_barflags.png   -- original RAR+-SE bar chart, with NEED tags added
  3. targets_rankscatter.png -- consensus rank vs. board rank scatter + diagonal

Pure exploration script -- doesn't touch the submitted deliverable or its data.
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
VALUE_WEIGHT = 0.2  # share of "talent" given to value for the NIL price (zValue); user-set Nov 30, NOT 50%
TOP_N = 10
N_SHOW_ORIG = 7
N_CIRCLE_ORIG = 3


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
        p["targetScore"] = (1 - VALUE_WEIGHT) * p["zRar"] + VALUE_WEIGHT * p["zValue"] + nf * NEED_SCALE
        p["group"] = group
    return pool


pool = (load_pool("draft_board_hitters_data.json", HIT_CURRENT, HIT_TARGETS, "HITTER")
        + load_pool("draft_board_data.json", PIT_CURRENT, PIT_TARGETS, "PITCHER"))

by_rar = sorted(pool, key=lambda p: -p["rar"])
by_board = sorted(pool, key=lambda p: -p["targetScore"])
# key on (group, name): a two-way player has a hitter AND a pitcher entry with the same
# name, and only the side that actually made the top-N should be drawn
top_consensus = {(p["group"], p["name"]) for p in by_rar[:TOP_N]}
top_board = {(p["group"], p["name"]) for p in by_board[:TOP_N]}
shown_keys = top_consensus | top_board
shown = [p for p in pool if (p["group"], p["name"]) in shown_keys]

shown_by_rar = sorted(shown, key=lambda p: -p["rar"])
shown_by_board = sorted(shown, key=lambda p: -p["targetScore"])
for i, p in enumerate(shown_by_rar):
    p["consensusRank"] = i + 1
for i, p in enumerate(shown_by_board):
    p["boardRank"] = i + 1
n = len(shown)


# ---------------------------------------------------------------------
# 1. DUMBBELL PLOT
# ---------------------------------------------------------------------
ordered = sorted(shown, key=lambda p: p["boardRank"])
fig, ax = plt.subplots(figsize=(10.5, 5.6))
fig.patch.set_facecolor(CARD_BG)
ax.set_facecolor(CARD_BG)

max_sharpe_shown = max(p["sharpe"] for p in shown)


def sharpe_to_size(sh):
    return 36 + (max(sh, 0.1) / max_sharpe_shown) * 110


for row, p in enumerate(ordered):
    y = n - row
    color = HITTER_ACCENT if p["group"] == "HITTER" else PITCHER_ACCENT
    x_cons, x_board = p["consensusRank"], p["boardRank"]
    msize = sharpe_to_size(p["sharpe"])
    ax.plot([x_cons, x_board], [y, y], color=color, linewidth=2.2, alpha=0.55, zorder=1,
            solid_capstyle="round")
    ax.scatter([x_cons], [y], s=msize, facecolors="none", edgecolors=MUTED, linewidths=1.6, zorder=2)
    ax.scatter([x_board], [y], s=msize, facecolors=color, edgecolors=color, zorder=3)
    tag = ""
    if x_cons - x_board >= 4:
        tag = "  ▲ need"
    label_x = max(x_cons, x_board) + 0.4
    ax.text(label_x, y, f"{p['name']}{tag}", va="center", fontsize=9.6, color=INK,
            fontweight=("bold" if tag else "normal"))

ax.set_xlim(0.3, n + 3.3)
ax.set_ylim(0.3, n + 0.8)
ax.set_xlabel("Rank (1 = best)  —  hollow = pure RAR, filled = our board  —  bigger dot = more confidence (Sharpe)",
              fontsize=10, color=MUTED)
ax.get_yaxis().set_visible(False)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.set_title("Our Draft Board vs. Pure RAR", fontsize=14.5, color=INK, pad=14, loc="left")
legend_handles = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=MUTED,
           markersize=9, markeredgewidth=1.6, label="Pure RAR rank"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=HITTER_ACCENT, markeredgecolor=HITTER_ACCENT,
           markersize=9, label="Our board (hitter)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=PITCHER_ACCENT, markeredgecolor=PITCHER_ACCENT,
           markersize=9, label="Our board (pitcher)"),
]
ax.legend(handles=legend_handles, loc="upper center", fontsize=9, frameon=False,
          bbox_to_anchor=(0.5, -0.1), ncol=3, columnspacing=1.3, handletextpad=0.4)
plt.savefig("targets_dumbbell.png", dpi=200, facecolor=CARD_BG, bbox_inches="tight")
plt.close()


# ---------------------------------------------------------------------
# 2. ENHANCED ORIGINAL BAR CHART (with NEED tags)
# ---------------------------------------------------------------------
def top_targets_orig(json_path, current_map, target_map):
    data = json.load(open("var_model/" + json_path))
    p2 = [p for p in data if p.get("source") == "pool"]
    for p in p2:
        nf = need_frac(current_map.get(p["role"], 0), target_map.get(p["role"], 1))
        p["needFrac"] = nf
        p["targetScore"] = (1 - VALUE_WEIGHT) * p["zRar"] + VALUE_WEIGHT * p["zValue"] + nf * NEED_SCALE
    top_show = sorted(p2, key=lambda p: -p["rar"])[:N_SHOW_ORIG]
    circled = sorted(p2, key=lambda p: -p["targetScore"])[:N_CIRCLE_ORIG]
    shown_n = {p["name"] for p in top_show}
    for p in circled:
        if p["name"] not in shown_n:
            top_show.append(p)
    return sorted(top_show, key=lambda p: -p["rar"]), {p["name"] for p in circled}


hit_show, hit_need = top_targets_orig("draft_board_hitters_data.json", HIT_CURRENT, HIT_TARGETS)
pit_show, pit_need = top_targets_orig("draft_board_data.json", PIT_CURRENT, PIT_TARGETS)

groups2 = [("HITTERS", hit_show, HITTER_ACCENT, hit_need), ("PITCHERS", pit_show, PITCHER_ACCENT, pit_need)]
gap = 1.0
all_x, all_names, all_rar, all_se, all_sharpe, all_need = [], [], [], [], [], []
x0 = 0.0
group_bounds = []
for label, players, color, need_set in groups2:
    start = x0
    for p in players:
        all_x.append(x0)
        all_names.append(p["name"])
        all_rar.append(p["rar"])
        all_se.append(p["se"])
        all_sharpe.append(max(p["sharpe"], 0.1))
        all_need.append(p["name"] in need_set)
        x0 += 1
    group_bounds.append((label, start, x0 - 1, color))
    x0 += gap

all_x = np.array(all_x)
all_rar = np.array(all_rar)
all_se = np.array(all_se)
all_sharpe = np.array(all_sharpe)


def sharpe_to_lw(sh):
    return 1.0 + (sh / all_sharpe.max()) * 4.5


fig, ax = plt.subplots(figsize=(12.6, 3.2))
fig.patch.set_facecolor(CARD_BG)
ax.set_facecolor(CARD_BG)
ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.2, zorder=1)

for label, start, end, color in group_bounds:
    mask = (all_x >= start - 0.001) & (all_x <= end + 0.001)
    for xi, yi, sei, shi, needi in zip(all_x[mask], all_rar[mask], all_se[mask], all_sharpe[mask], np.array(all_need)[mask]):
        ax.plot([xi, xi], [yi - sei, yi + sei], color=color, linewidth=sharpe_to_lw(shi),
                solid_capstyle="round", alpha=0.8, zorder=2)
        ax.scatter([xi], [yi], s=90, facecolors="none", edgecolors=color, linewidths=1.6, zorder=3)
        if needi:
            ax.annotate("NEED", (xi, yi + sei), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7.3, color=GOLD, fontweight="bold")

divider_x = group_bounds[0][2] + gap / 2
ax.axvline(divider_x, color="#e4e2d9", linewidth=1.2, zorder=0)
ax.set_xticks(all_x)
ax.set_xticklabels(all_names, rotation=28, ha="right", fontsize=9.6, color=INK)
ax.set_ylabel("RAR  (runs above replacement)", fontsize=10.5, color=INK, labelpad=12)
ax.set_title("Top Targets — RAR by Player (gold = elevated by our need)", fontsize=13, color=INK, pad=14, loc="left")
ax.tick_params(axis="y", labelsize=9, colors=MUTED)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color(MUTED)
ax.spines["bottom"].set_color(MUTED)
ax.set_xlim(-0.7, x0 - gap + 0.3)
ymin, ymax = ax.get_ylim()
ax.set_ylim(ymin, ymax * 1.22)
for label, start, end, color in group_bounds:
    mid = (start + end) / 2
    ax.text(mid, ymax * 1.14, label, ha="center", va="bottom", fontsize=9.8, color=color, fontweight="bold")
plt.savefig("targets_barflags.png", dpi=200, facecolor=CARD_BG, bbox_inches="tight")
plt.close()


# ---------------------------------------------------------------------
# 3. RANK SCATTER WITH DIAGONAL
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 7.2))
fig.patch.set_facecolor(CARD_BG)
ax.set_facecolor(CARD_BG)
ax.plot([0.5, n + 0.5], [0.5, n + 0.5], color=MUTED, linestyle="--", linewidth=1.2, zorder=1)

for p in shown:
    color = HITTER_ACCENT if p["group"] == "HITTER" else PITCHER_ACCENT
    ax.scatter([p["consensusRank"]], [p["boardRank"]], s=100, color=color, zorder=3,
               edgecolors=CARD_BG, linewidths=1.0)
    dx = 0.25
    ax.text(p["consensusRank"] + dx, p["boardRank"], p["name"], fontsize=9, color=INK, va="center")

ax.set_xlim(0.3, n + 2.8)
ax.set_ylim(n + 0.8, 0.2)
ax.set_xlabel("Pure RAR Rank (1 = best)", fontsize=11, color=INK)
ax.set_ylabel("Our Board Rank (1 = best)", fontsize=11, color=INK)
ax.set_title("Where Need Moves Players Off Pure Consensus", fontsize=13.5, color=INK, pad=14, loc="left")
ax.text(n * 0.72, n * 0.18, "Need moved\nthem UP ↑", fontsize=10, color=GOLD, fontweight="bold", ha="center")
ax.text(n * 0.22, n * 0.82, "Consensus favorite,\nnot prioritized", fontsize=10, color=MUTED, ha="center")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color(MUTED)
ax.spines["bottom"].set_color(MUTED)
legend_handles = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=HITTER_ACCENT, markersize=9, label="Hitter"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=PITCHER_ACCENT, markersize=9, label="Pitcher"),
]
ax.legend(handles=legend_handles, loc="lower right", fontsize=9, frameon=False)
plt.savefig("targets_rankscatter.png", dpi=200, facecolor=CARD_BG, bbox_inches="tight")
plt.close()

print("Saved targets_dumbbell.png, targets_barflags.png, targets_rankscatter.png")
