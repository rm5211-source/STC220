import textwrap

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

OUTPUT_PDF = "rm5211_dgemmo_DRAFT_DraftPlan.pdf"

SLIDE_SIZE = (13.33, 7.5)
GOLD = "#866D4B"
INK = "#23262b"
MUTED = "#83817a"
WHITE = "#ffffff"
PAGE_BG = "#f4f3ef"
CARD_BG = "#ffffff"
CARD_BORDER = "#e4e2d9"
HITTER_ACCENT = "#8a2e2e"
PITCHER_ACCENT = "#2a4a6b"


def wrap(text, width_in, fontsize, char_width_factor=0.52):
    avg_char_width_in = fontsize * char_width_factor / 72
    max_chars = max(int(width_in / avg_char_width_in), 10)
    return textwrap.fill(text, width=max_chars)


def card_axes(fig, x0, y0, width, height):
    ax = fig.add_axes([x0, y0, width, height])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0,rounding_size=0.06",
        transform=ax.transAxes, facecolor=CARD_BG, edgecolor=CARD_BORDER,
        linewidth=1.2, zorder=0, clip_on=False,
    ))
    return ax


def new_slide():
    fig = plt.figure(figsize=SLIDE_SIZE)
    fig.patch.set_facecolor(PAGE_BG)
    return fig


def header(fig, title):
    fig.text(0.045, 0.945, "VANDERBILT TEAM STRATEGY", fontsize=11, color=GOLD, fontweight="bold")
    fig.text(0.045, 0.875, title, fontsize=24, color=INK, fontweight="bold")
    fig.add_artist(plt.Line2D([0.045, 0.955], [0.835, 0.835], color=GOLD, linewidth=2.0,
                               transform=fig.transFigure))


def callout_card(fig, x0, y0, w, h, number, number_color, caption, numsize=40):
    ax = card_axes(fig, x0, y0, w, h)
    ax.text(0.08, 0.55, number, fontsize=numsize, fontweight="bold", color=number_color, transform=ax.transAxes)
    ax.text(0.08, 0.15, caption, fontsize=10.5, color=MUTED, transform=ax.transAxes, linespacing=1.3)
    return ax


def footnote_text(fig, text, y=0.1):
    fig.text(0.045, y, wrap(text, 0.91 * SLIDE_SIZE[0], 9.5), fontsize=9.5, color=MUTED,
              style="italic", va="top", linespacing=1.3)


# =========================================================================
# Slide 1: real attrition vs. the plan
# =========================================================================
fig1 = new_slide()
header(fig1, "How We Grade Every Player")

LEFT_X = 0.045
NAME_X = 0.06
row_h = 0.052

# Figure 1: methodology trust flowchart, centered on the slide
FLOW_X, FLOW_W = 0.25, 0.50

flow_ax = fig1.add_axes([FLOW_X, 0.08, FLOW_W, 0.735])
flow_ax.set_xlim(0, 1)
flow_ax.set_ylim(0, 1)
flow_ax.axis("off")

FLOW_STEPS = [
    ("1. RAW PERFORMANCE", "Every PA, pitch, or tracked play from the season.", MUTED),
    ("2. SHRINK TO LEAGUE MEAN", "Pulled in by how reliable that sample size actually is.", HITTER_ACCENT),
    ("3. CONVERT TO RAR", "Converted to runs above or below a real replacement level.", PITCHER_ACCENT),
    ("4. STANDARDIZE (Z-SCORE)", "RAR and Sharpe (RAR÷SE, a confidence signal) both standardized, then blended by an upside/confidence dial.", MUTED),
    ("5. RANK WITHIN DOMAIN", "Compared within positions — a two-way player's bat and glove still show side by side on the same row, never summed into one score.", HITTER_ACCENT),
    ("6. VALUE VS. NIL COST", "That rank is checked against price — a cheap riser can outrank a pricier name just meeting expectations.", GOLD),
]
n_steps = len(FLOW_STEPS)
box_h, gap, top0 = 0.13, 0.03, 0.955
for i, (title, desc, color) in enumerate(FLOW_STEPS):
    y_top = top0 - i * (box_h + gap)
    y_bot = y_top - box_h
    flow_ax.add_patch(mpatches.FancyBboxPatch(
        (0.0, y_bot), 1.0, box_h, boxstyle="round,pad=0,rounding_size=0.035",
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.1, clip_on=False))
    flow_ax.add_patch(mpatches.Rectangle((0.0, y_bot), 0.014, box_h, facecolor=color, edgecolor="none", clip_on=False))
    flow_ax.text(0.045, y_bot + box_h - 0.032, title, fontsize=10.5, color=color, fontweight="bold", va="top")
    flow_ax.text(0.045, y_bot + box_h - 0.068,
                 wrap(desc, FLOW_W * 13.33 * 0.86, 9.2, char_width_factor=0.5),
                 fontsize=9.2, color=INK, va="top", linespacing=1.22)
    if i < n_steps - 1:
        flow_ax.annotate("", xy=(0.5, y_bot - gap * 0.85), xytext=(0.5, y_bot - gap * 0.15),
                          arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5), annotation_clip=False)

# =========================================================================
# Slide 2: top targets, valued our way
# =========================================================================
hit = pd.read_csv("pool_combined_hitters_value.csv").sort_values("ShrunkJOPS+", ascending=False)
pit = pd.read_csv("pool_combined_pitchers_value.csv").sort_values("ShrunkTBIP-")

fig2 = new_slide()
header(fig2, "Top Targets, Valued Against What They Cost")

POS_X, TEAM_X, PA_X, NIL_X, METRIC_X = 0.22, 0.26, 0.435, 0.435, 0.52
y = 0.80
fig2.text(LEFT_X, y, "TOP HITTERS — FULL POOL (by ShrunkJOPS+)", fontsize=11, color=MUTED, fontweight="bold")
y -= row_h
for _, r in hit.head(5).iterrows():
    fig2.text(NAME_X, y, r["NCAAName"], fontsize=12.5, color=INK, fontweight="bold")
    fig2.text(POS_X, y, r["RosterPosition"], fontsize=10.5, color=HITTER_ACCENT, fontweight="bold")
    fig2.text(TEAM_X, y, str(r["Team"]).replace(" University", ""), fontsize=10, color=MUTED)
    fig2.text(NIL_X, y, f"${int(r['NIL']/1000)}K", fontsize=10.5, color=MUTED)
    fig2.text(METRIC_X, y, f"{r['ShrunkJOPS+']:.1f}", fontsize=12, color=HITTER_ACCENT, fontweight="bold")
    y -= row_h * 0.95

def pitcher_role_tag(pos_str):
    if not isinstance(pos_str, str) or not pos_str:
        return ""
    first = pos_str.split("/")[0].strip().split(" ")[0]
    return "S" if first == "SP" else "R"

y -= row_h * 1.3
fig2.text(LEFT_X, y, "TOP PITCHERS — FULL POOL (by ShrunkTBIP-)", fontsize=11, color=MUTED, fontweight="bold")
y -= row_h
for _, r in pit.head(5).iterrows():
    fig2.text(NAME_X, y, r["NCAAName"], fontsize=12.5, color=INK, fontweight="bold")
    fig2.text(POS_X, y, pitcher_role_tag(r["PositionsPlayed"]), fontsize=10.5, color=PITCHER_ACCENT, fontweight="bold")
    fig2.text(TEAM_X, y, str(r["Team"]).replace(" University", ""), fontsize=10, color=MUTED)
    fig2.text(NIL_X, y, f"${int(r['NIL']/1000)}K", fontsize=10.5, color=MUTED)
    fig2.text(METRIC_X, y, f"{r['ShrunkTBIP-']:.1f}", fontsize=12, color=PITCHER_ACCENT, fontweight="bold")
    y -= row_h * 0.95

RIGHT2_X, RIGHT2_W = 0.60, 0.355

fig2.text(RIGHT2_X, 0.805, "Value vs. NIL cost — hitters & pitchers", fontsize=11, color=INK, fontweight="bold", va="top")

legend_ax = fig2.add_axes([RIGHT2_X, 0.755, RIGHT2_W, 0.025])
legend_ax.set_xlim(0, 1)
legend_ax.set_ylim(0, 1)
legend_ax.axis("off")
legend_ax.scatter([0.02], [0.5], s=36, color=HITTER_ACCENT, alpha=0.8, linewidths=0)
legend_ax.text(0.06, 0.5, "Hitters", fontsize=9, color=INK, va="center")
legend_ax.scatter([0.34], [0.5], s=36, color=PITCHER_ACCENT, alpha=0.8, linewidths=0)
legend_ax.text(0.38, 0.5, "Pitchers", fontsize=9, color=INK, va="center")

ax2 = fig2.add_axes([RIGHT2_X + 0.045, 0.23, RIGHT2_W - 0.06, 0.50])
ax2.set_facecolor(CARD_BG)
for spine in ax2.spines.values():
    spine.set_visible(False)
ax2.axhline(0, color=MUTED, linewidth=1.5, linestyle="--")
ax2.scatter(hit["NIL"].values, hit["ValueResidual"].values, s=14, color=HITTER_ACCENT, alpha=0.55, linewidths=0)
ax2.scatter(pit["NIL"].values, pit["ValueResidual"].values, s=14, color=PITCHER_ACCENT, alpha=0.55, linewidths=0)
top_hit = hit.sort_values("ValueResidual", ascending=False).head(1)
for _, r in top_hit.iterrows():
    ax2.annotate(r["NCAAName"].split()[-1], (r["NIL"], r["ValueResidual"]),
                 xytext=(-28, 6), textcoords="offset points", fontsize=8.5, color=INK, fontweight="bold")
top_pit = pit.sort_values("ValueResidual", ascending=False).head(1)
for _, r in top_pit.iterrows():
    ax2.annotate(r["NCAAName"].split()[-1], (r["NIL"], r["ValueResidual"]),
                 xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=INK, fontweight="bold")
ax2.set_xscale("symlog", linthresh=1000)
ax2.set_xticks([0, 1000, 10000, 100000, 1000000])
ax2.set_xticklabels(["$0", "$1K", "$10K", "$100K", "$1M"])
ax2.tick_params(labelsize=7.5, colors=MUTED)
ax2.set_xlabel("NIL ($)", fontsize=8.5, color=MUTED, labelpad=7)
ax2.set_ylabel("ValueResidual", fontsize=8.5, color=MUTED, labelpad=6)

fig2.text(RIGHT2_X, 0.13, wrap(
    "Figure 2. ValueResidual is each player's performance above or below what their own NIL predicts, on a "
    "shared scale — points above zero outperform their cost, whether hitter or pitcher.",
    RIGHT2_W * 13.33, 8.5, char_width_factor=0.5),
    fontsize=8.5, color=MUTED, style="italic", va="top")

with PdfPages(OUTPUT_PDF) as pdf:
    for fig in (fig1, fig2):
        pdf.savefig(fig)
        plt.close(fig)
print(f"Saved: {OUTPUT_PDF} (2 pages)")
