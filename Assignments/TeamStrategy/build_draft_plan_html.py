import base64

import numpy as np
import pandas as pd


def img_data_uri(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"

GOLD = "#866D4B"
INK = "#23262b"
MUTED = "#83817a"
PAGE_BG = "#f4f3ef"
CARD_BG = "#ffffff"
CARD_BORDER = "#e4e2d9"
HITTER_ACCENT = "#8a2e2e"
PITCHER_ACCENT = "#2a4a6b"

hit = pd.read_csv("pool_combined_hitters_value.csv").sort_values("ShrunkJOPS+", ascending=False)
pit = pd.read_csv("pool_combined_pitchers_value.csv").sort_values("ShrunkTBIP-")


def pitcher_role_tag(pos_str):
    if not isinstance(pos_str, str) or not pos_str:
        return ""
    first = pos_str.split("/")[0].strip().split(" ")[0]
    return "S" if first == "SP" else "R"


# Figures: hitters_targets.png / pitchers_targets.png, built separately
# by build_target_charts.py from the real RAR/SE pool data (var_model/).
# Circled players there = top targets by zRAR + positional need boost.

# ---------------------------------------------------------------------
# Flow steps (page 1) -- step 3 fixed per comment: "RAR vs. Replacement"
# is redundant since RAR already means Runs Above Replacement.
# ---------------------------------------------------------------------
FLOW_STEPS = [
    ("1", "RAW PERFORMANCE", "Use every PA, pitch, or tracked play.", MUTED),
    ("2", "REGRESS TO LEAGUE MEAN", "More playing time = less regression and vice versa.", HITTER_ACCENT),
    ("3", "CONVERT TO RAR", "Converted to runs above or below a real replacement level.", PITCHER_ACCENT),
    ("4", "STANDARDIZE (Z-SCORE)", "Sharpe measures confidence in a player's RAR. Both Sharpe and RAR get standardized so they can be combined into one ranking.", MUTED),
    ("5", "RANK WITHIN DOMAIN", "Compared within positions (a two-way player's bat and glove show side by side).", HITTER_ACCENT),
    ("6", "VALUE VS. NIL COST", "Rank is checked against price: a less expensive player who's outperforming can rank above a pricier one who's merely meeting expectations.", GOLD),
]
flow_html = "".join(f'''<div class="flowcard" style="border-top-color:{color}">
<div class="badge" style="background:{color}">{num}</div>
<div class="flowtitle">{title}</div>
<div class="flowdesc">{desc}</div>
</div>''' for num, title, desc, color in FLOW_STEPS)

# ---------------------------------------------------------------------
# Methodology sections (page 2)
# ---------------------------------------------------------------------
def eq(tex, note=""):
    note_html = f'<span class="eqnote">{note}</span>' if note else ""
    return f'<div class="eqline"><span class="eqtex">\\({tex}\\)</span>{note_html}</div>'


METH_SECTIONS = [
    ("1", "Hitters — Runs Above Replacement (RAR)", MUTED,
     "We used true per-event linear weights from a run-expectancy matrix built on our own base-out state transitions. A HR is only 2.56x a single, not SLG's assumed 4x. We also made each player's numbers park-neutral, adjusting for their home field using real fence distances so no one is rewarded or penalized for where they play.",
     [(r"\text{RunValue} = \textstyle\sum_{\text{event}} n_{\text{event}}\cdot w_{\text{event}} - \text{ParkAdj}", ""),
      (r"\text{RAR} = (\text{ShrunkRate} - (-0.0274))\cdot PA", "")],
     None),
    ("2", "Pitchers — Runs Above Replacement (RAR)", HITTER_ACCENT,
     "TBIP (total bases allowed + walks, per inning) is adjusted for innings pitched, pulling it toward the league average based on how much playing time a team has. Lower TBIP is better. It is also set to park-neutral, the same way hitters are.",
     [(r"\text{TBIP} = \text{TBIP}_{\text{raw}} - \text{ParkAdj}_{\text{bases}}/IP", ""),
      (r"\text{RAR} = 0.3960(2.778-\text{ShrunkTBIP})\,IP", "")],
     None),
    ("3", "Outfield Defense (OAA)", PITCHER_ACCENT,
     "Catch probability = distance (real tracked TrackMan position to landing spot) ÷ time available. Wall-adjacent plays are modeled separately from open-field plays.",
     [(r"OAA = \textstyle\sum_i \left(\text{Caught}_i - p_i\right)", ""),
      (r"\text{RAR}_{OF} = OAA\cdot 0.0610", "")],
     None),
    ("4", "Catching — Framing + Throwing", MUTED,
     "Framing measures how many extra strikes a catcher gets beyond what an average catcher would in the same spot. The catcher is credited for every pitch called a strike when an average catcher would've gotten a ball, and docked for the reverse.",
     [(r"\text{ExtraStrikes} = \textstyle\sum_i(\text{Strike}_i-p_i),\quad \text{RAR}_{\text{framing}} = \text{ExtraStrikes}\cdot 0.02088", "")],
     None),
    ("5", "Confidence, Standardization &amp; Ranking", HITTER_ACCENT,
     "Sharpe is RAR per unit of uncertainty: a small, hot sample scores high on RAR but low on Sharpe. Both RAR and Sharpe are z-scored using only that domain's own pool mean/std (a catcher is never compared to a pitcher's distribution). Our live dashboard will have five separate boards (Pitching / Hitting / Infield D / Outfield D / Catching D).",
     [(r"z = \dfrac{x-\mu_{\text{domain}}}{\sigma_{\text{domain}}}", ""),
      (r"\text{Score} = d\cdot z_{\text{talent}} + (1-d)\,z_{\text{Sharpe}} + \text{needBoost}", "[d = dial, 0 to 1]"),
      (r"z_{\text{talent}} = 0.8\,z_{\text{RAR}} + 0.2\,z_{\text{Value}}", "[20% weight on value for the NIL price]")],
     None),
    ("6", "Value vs. NIL Cost", PITCHER_ACCENT,
     "ValueResidual is the gap between what a player's price predicts and what they actually deliver, so positive always means \"outperforming cost.\"",
     [(r"\widehat{\text{RAR}} = a + b\cdot\text{NIL}", "[fit per domain: about 6 RAR per $100k]"),
      (r"\text{ValueResidual} = \text{RAR} - \widehat{\text{RAR}}", "[positive = outperforming cost]")],
     None),
]

# section 2 needs its throwing sub-block + note (special-cased, matches original content)
meth_html_parts = []
for i, (num, title, color, body, eqlines, note) in enumerate(METH_SECTIONS):
    eq_block = "".join(eq(tex, n) for tex, n in eqlines)
    extra = ""
    if num == "3":
        extra = ('<div class="methtitle" style="margin-top:3px;">Infield Defense (OAA)</div>'
                 '<div class="methbody">No per-play infielder positioning exists (not Trackman or Synergy), but we do know who fielded it (Synergy scorer attribution), landing point, and ground-ball travel time. We approximate where the infielder was positioned, so infield defense is less accurate than outfield defense.</div>'
                 f'<div class="eqblock" style="border-left-color:{color}">'
                 + eq(r"\text{SpeedNeeded} = \dfrac{\text{Distance}(\text{FixedPos}_{\text{role}},\,\text{Landing})}{\text{GroundBallTime}}")
                 + eq(r"\text{RAR}_{IF} = \textstyle\sum_i(\text{Fielded}_i-p_i)\cdot 0.0617") +
                 '</div>')
    if num == "4":
        extra = ('<div class="methbody">Throwing is graded based on actual caught-stealing rate vs. league rate (24.2%), '
                 'on steal attempts only. Both shrunk toward 0 by sample size, the same way every other number in this model is.</div>'
                 f'<div class="eqblock" style="border-left-color:{color}">'
                 + eq(r"\text{RAR}_{\text{throwing}} = (\text{ActualCS}-\text{ExpectedCS})\cdot 0.08623")
                 + eq(r"\text{TotalRAR} = \text{RAR}_{\text{framing,shrunk}} + \text{RAR}_{\text{throwing,shrunk}}") +
                 '</div>')
    note_html = f'<div class="methnote">{note}</div>' if note else ""
    meth_html_parts.append(f'''<div class="methsection">
<div class="methhead"><div class="sqbadge" style="background:{color}">{num}</div><div class="methtitle">{title}</div></div>
<div class="methbody">{body}</div>
<div class="eqblock" style="border-left-color:{color}">{eq_block}</div>
{note_html}{extra}
</div>''')

meth_col1 = "".join(meth_html_parts[:3])
meth_col2 = "".join(meth_html_parts[3:])

# ---------------------------------------------------------------------
# Assemble the HTML
# ---------------------------------------------------------------------
html = f'''<!doctype html>
<html><head><meta charset="utf-8">
<title>Draft Plan</title>
<style>
@page {{ size: 13.333in 7.5in; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; background: {PAGE_BG}; }}
.page {{ width: 13.333in; height: 7.5in; padding: 0.4in 0.45in; background: {PAGE_BG};
         page-break-after: always; display: flex; flex-direction: column; position: relative; }}
.page:last-child {{ page-break-after: auto; }}
.header {{ display: flex; justify-content: space-between; align-items: baseline;
           padding-bottom: 8px; border-bottom: 2px solid {GOLD}; margin-bottom: 14px; }}
.brand {{ color: {GOLD}; font-weight: 700; font-size: 12px; letter-spacing: 1.2px; }}
.pagelabel {{ color: {MUTED}; font-size: 13px; }}
h1 {{ font-size: 21px; color: {INK}; margin: 1px 0 8px 0; }}
.footer {{ display: flex; justify-content: space-between; border-top: 1px solid {CARD_BORDER};
           padding-top: 6px; font-size: 10px; color: {MUTED}; margin-top: auto; }}

.flowrow {{ display: flex; gap: 10px; margin-bottom: 6px; }}
.callout {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER}; border-left: 4px solid {MUTED};
            border-radius: 4px; padding: 5px 12px; margin-bottom: 6px; }}
.callouttitle {{ font-size: 9.8px; font-weight: 700; color: {MUTED}; letter-spacing: 0.3px; margin-bottom: 2px; }}
.calloutbody {{ font-size: 9.6px; color: {INK}; line-height: 1.32; }}
.flowcard {{ flex: 1; background: {CARD_BG}; border: 1px solid {CARD_BORDER}; border-top: 3px solid;
             border-radius: 6px; padding: 8px 10px; }}
.badge {{ width: 18px; height: 18px; border-radius: 50%; color: #fff; font-size: 10.5px; font-weight: 700;
          display: flex; align-items: center; justify-content: center; margin-bottom: 5px; }}
.flowtitle {{ font-size: 10.3px; font-weight: 700; color: {INK}; margin-bottom: 3px; letter-spacing: 0.2px; }}
.flowdesc {{ font-size: 9.3px; color: {MUTED}; line-height: 1.3; }}

.targetscharts {{ flex: 1; min-height: 0; overflow: hidden; }}
.targetchart {{ margin-top: 22px; }}
.targetchart img {{ width: 100%; height: auto; max-height: 3.1in; display: block; object-fit: contain; }}
.caption {{ font-size: 9.2px; color: {MUTED}; font-style: italic; margin: 18px 0 3px 0; line-height: 1.3; }}

.methsub {{ font-size: 12.5px; color: {MUTED}; margin: -6px 0 18px 0; }}
.methgrid {{ display: flex; gap: 42px; flex: 1; min-height: 0; }}
.methcol {{ flex: 1; }}
.methsection {{ margin-bottom: 7px; }}
.methhead {{ display: flex; align-items: center; gap: 9px; margin-bottom: 3px; }}
.sqbadge {{ width: 19px; height: 19px; border-radius: 5px; color: #fff; font-size: 11px; font-weight: 700;
            display: flex; align-items: center; justify-content: center; flex-shrink: 0; }}
.methtitle {{ font-weight: 700; font-size: 14.5px; color: {INK}; }}
.methbody {{ font-size: 11px; color: {INK}; line-height: 1.34; margin-bottom: 7px; }}
.eqblock {{ background: #faf9f7; border-left: 3px solid; padding: 5px 12px; margin-bottom: 7px; border-radius: 3px; }}
.eqline {{ display: flex; align-items: baseline; flex-wrap: wrap; column-gap: 10px; padding: 1px 0; }}
.eqtex {{ font-size: 13.5px; color: {INK}; }}
.eqnote {{ font-size: 9.2px; color: {MUTED}; font-style: italic; }}
.methnote {{ font-size: 10px; color: {MUTED}; line-height: 1.3; margin-bottom: 2px; }}
</style>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/contrib/auto-render.min.js"></script>
</head>
<body>

<div class="page">
  <div class="header"><div class="brand">VANDERBILT TEAM STRATEGY</div><div class="pagelabel">Draft Plan</div></div>
  <h1>How We Grade Every Player</h1>
  <div class="flowrow">{flow_html}</div>
  <h1>Our Top Targets</h1>
  <div class="targetscharts">
    <div class="targetchart"><img src="{img_data_uri('targets_combined.png')}"></div>
    <div class="caption">Figure 2. Our top targets, shown as RAR &plusmn; 1 SE (bar thickness &prop; Sharpe, our confidence signal from Step 4), hitters and pitchers on the same replacement-level scale. Ranked by our own priority within each side (talent, roster need, and a 20% weight on value for the NIL price), not raw value alone.</div>
  </div>
  <div class="footer"><div>Vanderbilt Team Strategy &middot; Draft Plan</div><div>1</div></div>
</div>

<div class="page">
  <div class="header"><div class="brand">VANDERBILT TEAM STRATEGY</div><div class="pagelabel">Methodology</div></div>
  <h1>Vanderbilt Draft Valuation — Methodology</h1>
  <div class="methgrid">
    <div class="methcol">{meth_col1}</div>
    <div class="methcol">{meth_col2}</div>
  </div>
  <div class="footer"><div>Vanderbilt Team Strategy &middot; Methodology</div><div>2</div></div>
</div>

<script>
document.addEventListener("DOMContentLoaded", function() {{
  renderMathInElement(document.body, {{
    delimiters: [{{left: "\\\\(", right: "\\\\)", display: false}}],
    throwOnError: false
  }});
}});
</script>
</body></html>'''

with open("draft_plan.html", "w") as f:
    f.write(html)
print("Saved draft_plan.html,", len(html), "chars")
