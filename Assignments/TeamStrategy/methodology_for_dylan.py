import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUTPUT_PDF = "rm5211_dgemmo_Methodology_ForDylan.pdf"

PAGE_SIZE = (8.5, 11)
GOLD = "#866D4B"
INK = "#23262b"
MUTED = "#6b6960"

LEFT = 0.08
RIGHT = 0.95
TOP = 0.95


def new_page():
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.patch.set_facecolor("#ffffff")
    return fig


def header(fig, title, subtitle=None):
    fig.text(LEFT, TOP, title, fontsize=15, color=INK, fontweight="bold")
    y = TOP - 0.028
    if subtitle:
        fig.text(LEFT, y, subtitle, fontsize=9.5, color=MUTED, style="italic")
        y -= 0.02
    fig.add_artist(plt.Line2D([LEFT, RIGHT], [y - 0.005, y - 0.005], color=GOLD, linewidth=1.3,
                               transform=fig.transFigure))
    return y - 0.035


def section(fig, y, num, title):
    fig.text(LEFT, y, f"{num}. {title}", fontsize=12, color=GOLD, fontweight="bold")
    return y - 0.028


def eq(fig, y, text, fontsize=10.5):
    fig.text(LEFT + 0.02, y, text, fontsize=fontsize, color=INK, family="monospace")
    return y - 0.024


def note(fig, y, text, fontsize=9.3, width_chars=98):
    import textwrap
    wrapped = textwrap.fill(text, width=width_chars)
    n_lines = wrapped.count("\n") + 1
    fig.text(LEFT + 0.02, y, wrapped, fontsize=fontsize, color=MUTED, linespacing=1.35, va="top")
    return y - (n_lines * 0.0175) - 0.02


def gap(y, amt=0.018):
    return y - amt


# =========================================================================
# Page 1
# =========================================================================
fig1 = new_page()
y = header(fig1, "Vanderbilt Draft Valuation — Methodology",
           "Every formula actually used, exact constants included.")

y = section(fig1, y, 1, "HITTERS — Runs Above Replacement (RAR)")
y = note(fig1, y, "OBP and SLG are each shrunk toward the league mean by a weight based on sample size (PA for OBP, AB for SLG), then converted to runs above a replacement-level baseline.")
y = eq(fig1, y, "w_PA = PA / (PA + 277)")
y = eq(fig1, y, "ShrunkOBP = w_PA * OBP + (1 - w_PA) * 0.3777        [0.3777 = league mean OBP]")
y = eq(fig1, y, "w_AB = AB / (AB + 277)")
y = eq(fig1, y, "ShrunkSLG = w_AB * SLG + (1 - w_AB) * 0.4515        [0.4515 = league mean SLG]")
y = eq(fig1, y, "RAR = 0.6605 * (ShrunkOBP - 0.4297) * PA  +  0.2782 * (ShrunkSLG - 0.5495) * AB")
y = note(fig1, y, "0.4297 / 0.5495 = replacement-level OBP/SLG. 0.6605 / 0.2782 = runs produced per point of OBP per PA / per point of SLG per AB (linear weights).")
y = gap(y, 0.02)

y = section(fig1, y, 2, "PITCHERS — Runs Above Replacement (RAR)")
y = note(fig1, y, "TBIP- (total bases allowed + walks, per inning, lower = better) is shrunk the same way, by innings pitched.")
y = eq(fig1, y, "w_IP = IP / (IP + 164)")
y = eq(fig1, y, "ShrunkTBIP = w_IP * TBIP + (1 - w_IP) * 2.338       [2.338 = league mean TBIP]")
y = eq(fig1, y, "RAR = 0.3960 * (2.778 - ShrunkTBIP) * IP   [2.778 = repl.-level TBIP]")
y = gap(y, 0.02)

y = section(fig1, y, 3, "OUTFIELD / INFIELD DEFENSE (OAA)")
y = note(fig1, y, "Per batted-ball chance, compute catch probability from Adjusted Speed Needed (ASN) = distance from the fielder's real tracked position (outfield) or a fixed typical position (infield) to the ball's landing spot, divided by time available. Fit separately for wall-adjacent vs. open-field plays.")
y = eq(fig1, y, "p(catch) = logistic(b0 + b1*ASN + b2*ASN^2)   [fit separately for wall-balls]")
y = eq(fig1, y, "OAA = sum over all chances of (Actual_caught_i - p_i)")
y = eq(fig1, y, "RAR = OAA * 0.0610   (outfield)     RAR = OAA * 0.0617   (infield)")
y = note(fig1, y, "Outfield uses real per-play tracked fielder position at release (Trackman). Infield uses real play-by-play fielder attribution but a FIXED typical position per spot (1B/2B/3B/SS) — noisier, since no per-play infielder tracking exists in the data.")

with PdfPages(OUTPUT_PDF) as pdf:
    pdf.savefig(fig1)
    plt.close(fig1)

    # =====================================================================
    # Page 2
    # =====================================================================
    fig2 = new_page()
    y = header(fig2, "Vanderbilt Draft Valuation — Methodology (cont.)")

    y = section(fig2, y, 4, "CATCHING — Framing + Throwing")
    y = note(fig2, y, "Framing: logistic regression of called-strike vs. ball on pitch location, normalized to each batter's own strike zone (px, pz_norm = (pz - sz_bot)/(sz_top - sz_bot)).")
    y = eq(fig2, y, "p(strike) = logistic(b0 + b1*px + b2*px^2 + b3*pz_norm + b4*pz_norm^2)")
    y = eq(fig2, y, "ExtraStrikes = sum(Actual_strike_i - p_i);   RAR_framing = ExtraStrikes * 0.02088")
    y = note(fig2, y, "Throwing: actual caught-stealing rate vs. league rate (24.2%), on steal attempts only.")
    y = eq(fig2, y, "RAR_throwing = (ActualCS - ExpectedCS) * 0.08623")
    y = note(fig2, y, "Both shrunk toward 0 by sample size before summing (K_framing = 500 pitches, K_throwing = 50 attempts, same w = n/(n+K) form as hitters/pitchers). Pickoff runs were requested but NOT built — the raw pickoff-attempt result codes have no codebook anywhere in the database, so we didn't guess.")
    y = eq(fig2, y, "TotalRAR = RAR_framing_shrunk + RAR_throwing_shrunk")
    y = gap(y, 0.02)

    y = section(fig2, y, 5, "CONFIDENCE, STANDARDIZATION & RANKING")
    y = note(fig2, y, "Sharpe is RAR per unit of uncertainty — a small, hot sample scores high on RAR but low on Sharpe.")
    y = eq(fig2, y, "Sharpe = RAR / SE(RAR)")
    y = note(fig2, y, "Both RAR and Sharpe are z-scored using ONLY that domain's own pool mean/std (a catcher is never compared to a pitcher's distribution). The live dashboard then blends them with a user-controlled dial:")
    y = eq(fig2, y, "z = (x - domain_mean) / domain_std")
    y = eq(fig2, y, "Score = dial*zRAR + (1-dial)*zSharpe + need_boost   [dial: 0-100]")
    y = note(fig2, y, "Five separate boards (Pitching / Hitting / Infield D / Outfield D / Catching D) — never blended into one cross-domain number. A two-way player's bat and glove show as two separate rows, cross-referenced but not summed.")
    y = gap(y, 0.02)

    y = section(fig2, y, 6, "VALUE VS. NIL COST")
    y = note(fig2, y, "A simple OLS line is fit per domain: metric as a function of log(NIL + 1). ValueResidual is the gap between what a player's price predicts and what they actually deliver — oriented so positive always means 'outperforming cost,' regardless of whether the underlying metric is higher-is-better (hitters) or lower-is-better (pitchers).")
    y = eq(fig2, y, "Predicted = slope * log(NIL + 1) + intercept")
    y = eq(fig2, y, "ValueResidual = Predicted - Actual   (sign chosen per metric so + = good value)")
    y = note(fig2, y, "This residual, not raw rank, is what the Draft Plan's targets are sorted by on the cost-adjusted board.")

    pdf.savefig(fig2)
    plt.close(fig2)

print(f"Saved: {OUTPUT_PDF} (2 pages)")
