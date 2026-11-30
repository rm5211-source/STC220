import textwrap

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages

OUTPUT_PDF = "rm5211_TeamStrategy.pdf"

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

HITTERS = [
    ("Carson Quillen", "UT", "0 PA", "No 2026 playing time at all; $0 NIL"),
    ("Cade Sears", "OF", "4 AB", "JOPS+ 61 → ~99 shrunk; unproven. Upg: Moerman/Gasparino"),
    ("Aukai Kea", "C", "18 AB", "JOPS+ 71 → ~98 shrunk; unproven. Upg: White/Guscette"),
]
PITCHERS = [
    ("Deegan Cordova", "P", "0 IP", "No 2026 playing time at all; $0 NIL"),
    ("Hudson Barton", "P", "1.7 IP", "TBIP- 441, shrinks to ~101; unproven, not bad"),
    ("Nate Teague", "P", "3 IP", "TBIP- 127, shrinks to ~101; unproven, not bad"),
    ("Tristan Bristow", "P", "8.3 IP", "TBIP- 138, shrinks to ~102; unproven, not bad"),
    ("Aiden Stillman", "P", "14 IP", "TBIP- 148, shrinks to ~104; less sample than Guth (33 IP)"),
]

ENTRANT_HITTERS = [
    ("Cade Belyeu", "OF", "Auburn", "123 PA", "14.5%"),
    ("Carson Hansen", "OF", "Kentucky", "128 PA", "14.5%"),
    ("Sawyer Farr", "INF", "Texas A&M", "50 PA", "14.5%"),
]
ENTRANT_PITCHERS = [
    ("Hudson Lee", "P", "South Carolina", "9.0 IP", "13.0%"),
    ("Ethan Harden", "P", "Auburn", "6.7 IP", "13.0%"),
    ("Bryce Navarre", "P", "South Carolina", "1.7 IP", "13.0%"),
]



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


def callout_card(fig, x0, y0, w, h, number, number_color, caption):
    ax = card_axes(fig, x0, y0, w, h)
    ax.text(0.08, 0.55, number, fontsize=40, fontweight="bold", color=number_color, transform=ax.transAxes)
    ax.text(0.08, 0.15, caption, fontsize=10.5, color=MUTED, transform=ax.transAxes, linespacing=1.3)
    return ax


def footnote_text(fig, text, y=0.1):
    fig.text(0.045, y, wrap(text, 0.91 * SLIDE_SIZE[0], 9.5), fontsize=9.5, color=MUTED,
              style="italic", va="top", linespacing=1.3)


# =========================================================================
# Slide 1: 8 Player Cuts
# =========================================================================
fig1 = new_slide()
header(fig1, "8 Player Cuts")

LEFT_X = 0.045
NAME_X, POS_X, USAGE_X, NOTE_X = 0.06, 0.225, 0.275, 0.325
row_h = 0.057
y = 0.78

fig1.text(LEFT_X, y, "HITTERS", fontsize=11, color=MUTED, fontweight="bold")
y -= row_h
for name, pos, usage, note in HITTERS:
    fig1.text(NAME_X, y, name, fontsize=13, color=INK, fontweight="bold")
    fig1.text(POS_X, y, pos, fontsize=11, color=HITTER_ACCENT, fontweight="bold")
    fig1.text(USAGE_X, y, usage, fontsize=11, color=MUTED)
    fig1.text(NOTE_X, y, wrap(note, 5.6, 10.5), fontsize=10.5, color=INK)
    y -= row_h

y -= row_h * 0.3
fig1.text(LEFT_X, y, "PITCHERS", fontsize=11, color=MUTED, fontweight="bold")
y -= row_h
for name, pos, usage, note in PITCHERS:
    fig1.text(NAME_X, y, name, fontsize=13, color=INK, fontweight="bold")
    fig1.text(POS_X, y, pos, fontsize=11, color=PITCHER_ACCENT, fontweight="bold")
    fig1.text(USAGE_X, y, usage, fontsize=11, color=MUTED)
    fig1.text(NOTE_X, y, wrap(note, 5.2, 10.5), fontsize=10.5, color=INK)
    y -= row_h

RIGHT_X, RIGHT_W = 0.675, 0.285
callout_card(fig1, RIGHT_X, 0.59, RIGHT_W, 0.165, "$0", INK,
             "total NIL across all 8 — frees roster\nspots, not budget")
callout_card(fig1, RIGHT_X, 0.39, RIGHT_W, 0.165, "3", HITTER_ACCENT,
             "hitters cut — free D1-proven\nreplacements confirmed at C and OF")
callout_card(fig1, RIGHT_X, 0.19, RIGHT_W, 0.165, "5", PITCHER_ACCENT,
             "pitchers cut — free replacement\narms confirmed in the pool")

footnote_text(fig1,
    "JOPS = 3×OBP + SLG (weight regression-tested on D1 runs/game, not assumed). JOPS+ = 100 × "
    "player JOPS ÷ D1 qualified-hitter mean JOPS, park-adjusted; 100 = average, higher is better. "
    "TBIP = (BB + HBP + total bases allowed) ÷ IP. TBIP- = 100 × player TBIP ÷ D1 qualified-pitcher "
    "mean TBIP, park-adjusted; 100 = average, lower is better. \"Shrinks to\" = regression to the D1 "
    "mean using this season's own year-to-year reliability (k≈277 AB for hitters, k≈164 IP for "
    "pitchers). \"Free upgrade\" = a $0 NIL pool candidate with a larger, already-proven sample.")

# =========================================================================
# Slide 2: Who We Think Will Enter the Portal
# =========================================================================
fig2 = new_slide()
header(fig2, "Who We Think Will Enter the Portal")

TEAM_X, PROB_X = 0.26, 0.47
y = 0.80
fig2.text(LEFT_X, y, "HITTERS (examples)", fontsize=11, color=MUTED, fontweight="bold")
y -= row_h
for name, pos, team, usage, prob in ENTRANT_HITTERS:
    fig2.text(NAME_X, y, name, fontsize=13, color=INK, fontweight="bold")
    fig2.text(POS_X, y, pos, fontsize=11, color=HITTER_ACCENT, fontweight="bold")
    fig2.text(TEAM_X, y, team, fontsize=11, color=MUTED)
    fig2.text(PROB_X, y, usage, fontsize=11, color=MUTED)
    fig2.text(PROB_X + 0.08, y, prob, fontsize=12.5, color=HITTER_ACCENT, fontweight="bold")
    y -= row_h

y -= row_h * 0.3
fig2.text(LEFT_X, y, "PITCHERS (examples)", fontsize=11, color=MUTED, fontweight="bold")
y -= row_h
for name, pos, team, usage, prob in ENTRANT_PITCHERS:
    fig2.text(NAME_X, y, name, fontsize=13, color=INK, fontweight="bold")
    fig2.text(POS_X, y, pos, fontsize=11, color=PITCHER_ACCENT, fontweight="bold")
    fig2.text(TEAM_X, y, team, fontsize=11, color=MUTED)
    fig2.text(PROB_X, y, usage, fontsize=11, color=MUTED)
    fig2.text(PROB_X + 0.08, y, prob, fontsize=12.5, color=PITCHER_ACCENT, fontweight="bold")
    y -= row_h

y -= row_h * 0.4
fig2.text(LEFT_X, y, "HOW WE BUILT THIS", fontsize=11, color=MUTED, fontweight="bold")
y -= row_h * 0.9
method_text = (
    "Base rate: empirical transfer probability (resurfacing on a different team, not "
    "draft/grad/vanishing) from our own 2023-2026 D1 history, by experience-year × usage tier. "
    "Logjam: +5 pts if clearly blocked behind a teammate with 2x+ usage. A third factor (NIL "
    "gap) was tested and dropped — it never triggered in this league."
)
fig2.text(NAME_X, y, wrap(method_text, 6.3, 10.5), fontsize=10.5, color=INK, va="top", linespacing=1.35)

callout_card(fig2, RIGHT_X, 0.59, RIGHT_W, 0.165, "9.5%", HITTER_ACCENT,
             "peak transfer rate — sophomore-like,\npart-time role")
callout_card(fig2, RIGHT_X, 0.39, RIGHT_W, 0.165, "1.2%", INK,
             "lowest rate — established junior-like\neveryday starters almost never leave")
callout_card(fig2, RIGHT_X, 0.19, RIGHT_W, 0.165, "+5pt", PITCHER_ACCENT,
             "logjam bump — blocked behind a\nclear starter at the same spot")

footnote_text(fig2,
    "\"Transferred\" isolates players who resurface on a different team the next year from those "
    "who vanish entirely (draft/graduation/unknown) — built from 2023-2026 D1 TrackMan history, "
    "the earliest clean seasons in our database. Probabilities are intentionally modest (most "
    "players, even blocked ones, don't transfer in a given year) — read this as relative risk, "
    "not a guarantee.")


with PdfPages(OUTPUT_PDF) as pdf:
    for fig in (fig1, fig2):
        pdf.savefig(fig)
        plt.close(fig)
print(f"Saved: {OUTPUT_PDF} (2 pages)")
