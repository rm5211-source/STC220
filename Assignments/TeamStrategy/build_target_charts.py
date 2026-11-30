import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK = "#23262b"
MUTED = "#83817a"
HITTER_ACCENT = "#8a2e2e"
PITCHER_ACCENT = "#2a4a6b"
CARD_BG = "#ffffff"

HIT_TARGETS = {"C": 3, "1B": 2, "2B": 2, "3B": 2, "SS": 2, "OF": 6, "DH": 2}
HIT_CURRENT = {"C": 1, "1B": 0, "2B": 1, "3B": 1, "SS": 1, "OF": 3, "DH": 1}
PIT_TARGETS = {"Starter": 5, "Reliever": 10}
PIT_CURRENT = {"Starter": 3, "Reliever": 7}
NEED_SCALE = 2.2
VALUE_WEIGHT = 0.2  # share of "talent" given to value for the NIL price (zValue); user-set Nov 30, NOT 50%
N_SHOW = 7
N_CIRCLE = 3


def need_frac(current, target):
    if target <= 0:
        return 0
    return max(0, min(1, (target - current) / target))


def top_targets(json_path, current_map, target_map):
    data = json.load(open("var_model/" + json_path))
    pool = [p for p in data if p.get("source") == "pool"]
    for p in pool:
        nf = need_frac(current_map.get(p["role"], 0), target_map.get(p["role"], 1))
        p["needFrac"] = nf
        p["targetScore"] = (1 - VALUE_WEIGHT) * p["zRar"] + VALUE_WEIGHT * p["zValue"] + nf * NEED_SCALE
    return sorted(pool, key=lambda p: -p["targetScore"])[:N_SHOW]


hit_show = top_targets("draft_board_hitters_data.json", HIT_CURRENT, HIT_TARGETS)
pit_show = top_targets("draft_board_data.json", PIT_CURRENT, PIT_TARGETS)

groups = [("HITTERS", hit_show, HITTER_ACCENT),
          ("PITCHERS", pit_show, PITCHER_ACCENT)]
gap = 1.0
all_x, all_names, all_teams, all_rar, all_se, all_sharpe = [], [], [], [], [], []
x0 = 0.0
group_bounds = []
for label, players, color in groups:
    start = x0
    for p in players:
        all_x.append(x0)
        all_names.append(p["name"])
        all_teams.append(p.get("team", ""))
        all_rar.append(p["rar"])
        all_se.append(p["se"])
        all_sharpe.append(max(p["sharpe"], 0.1))
        x0 += 1
    group_bounds.append((label, start, x0 - 1, color))
    x0 += gap

all_x = np.array(all_x)
all_rar = np.array(all_rar)
all_se = np.array(all_se)
all_sharpe = np.array(all_sharpe)
MARKER_SIZE = 90


def sharpe_to_linewidth(sh):
    return 1.0 + (sh / all_sharpe.max()) * 4.5


fig, ax = plt.subplots(figsize=(12.4, 2.5))
fig.patch.set_facecolor(CARD_BG)
ax.set_facecolor(CARD_BG)
ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.2, zorder=1)

for label, start, end, color in group_bounds:
    mask = (all_x >= start - 0.001) & (all_x <= end + 0.001)
    for xi, yi, sei, shi in zip(all_x[mask], all_rar[mask], all_se[mask], all_sharpe[mask]):
        ax.plot([xi, xi], [yi - sei, yi + sei], color=color, linewidth=sharpe_to_linewidth(shi),
                solid_capstyle="round", alpha=0.8, zorder=2)
    ax.scatter(all_x[mask], all_rar[mask], s=MARKER_SIZE, facecolors="none", edgecolors=color,
               linewidths=1.6, zorder=3)

divider_x = group_bounds[0][2] + gap / 2
ax.axvline(divider_x, color="#e4e2d9", linewidth=1.2, zorder=0)

ax.set_xticks(all_x)
ax.set_xticklabels(all_names, rotation=28, ha="right", fontsize=9.6, color=INK)
ax.set_ylabel("RAR  (runs above replacement)", fontsize=10.5, color=INK, labelpad=12)
ax.set_title("Top Targets, Hitters & Pitchers — RAR by Player",
             fontsize=13, color=INK, pad=14, loc="left")
ax.tick_params(axis="y", labelsize=9, colors=MUTED)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color(MUTED)
ax.spines["bottom"].set_color(MUTED)
ax.set_xlim(-0.7, x0 - gap + 0.3)

ymin, ymax = ax.get_ylim()
ax.set_ylim(ymin, ymax * 1.14)
for label, start, end, color in group_bounds:
    mid = (start + end) / 2
    ax.text(mid, ymax * 1.05, label, ha="center", va="bottom", fontsize=9.8,
            color=color, fontweight="bold")

legend_handles = [
    Line2D([0], [0], color=MUTED, linewidth=sharpe_to_linewidth(sh), label=f"RAR ± 1 SE, Sharpe = {sh}")
    for sh in (1, 5, 10)
]
ax.legend(handles=legend_handles, loc="upper center", fontsize=9, frameon=False,
          bbox_to_anchor=(0.5, -0.38), bbox_transform=ax.transAxes,
          ncol=3, columnspacing=1.6, handletextpad=0.5)

plt.savefig("targets_combined.png", dpi=200, facecolor=CARD_BG, bbox_inches="tight")
plt.close()
print("Saved targets_combined.png")
print("hitters shown:", [p["name"] for p in hit_show])
print("pitchers shown:", [p["name"] for p in pit_show])
