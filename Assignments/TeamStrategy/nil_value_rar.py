"""
Value vs. NIL cost, refit on the CURRENT RAR.

Replaces the fit in pool_2026_value.py / vandy_value_vs_nil.py, which regressed
ShrunkJOPS+ (old OBP/SLG hitter metric) and ShrunkTBIP- on log(NIL+1). Those
predate the linear-weights hitter RAR rebuild.

Here every domain uses the same target: RAR from the live draft-board data
(var_model/draft_board_*_data.json). RAR is higher-is-better for hitters AND
pitchers, so one residual definition works for both:

    expected      = a + b * NIL              (fit per domain, all players)
    ValueResidual = RAR - expected           (positive = outperforming cost)

Also writes valueResidual + zValue into each board JSON (run after
rebuild_available_pool.py, which rewrites those files).

Fit population: every player on the board (transfer pool + current SEC rosters),
i.e. the whole market's price line, same convention as the old fit.
"""
import json

import numpy as np
import pandas as pd

DOMAINS = [
    ("hitters", "var_model/draft_board_hitters_data.json", "pa"),
    ("pitchers", "var_model/draft_board_data.json", "ip"),
]

summary = {}
for label, path, playing_time in DOMAINS:
    df = pd.DataFrame(json.load(open(path)))
    # Linear in dollars (changed from ln(NIL+1) on Nov 30): under a hard $3M cap every dollar
    # costs the same, and the log fit barely separated a $250k player from a $715k one, so
    # value-for-money had almost no effect on the board.  ~6 RAR per $100k in both domains.
    m, b = np.polyfit(df["nil"], df["rar"], 1)
    df["expectedRar"] = b + m * df["nil"]
    df["valueResidual"] = df["rar"] - df["expectedRar"]
    r2 = np.corrcoef(df["nil"], df["rar"])[0, 1] ** 2

    # Write back to the live board data so the dashboard can blend value-for-money into
    # its score: valueResidual (runs above what the price predicts) and its z-score over
    # the same full board that zRar uses.  Run this AFTER rebuild_available_pool.py.
    zv = (df["valueResidual"] - df["valueResidual"].mean()) / df["valueResidual"].std(ddof=0)
    board = json.load(open(path))
    for p, vr, z in zip(board, df["valueResidual"], zv):
        p["valueResidual"] = round(float(vr), 2)
        p["zValue"] = round(float(z), 4)
    json.dump(board, open(path, "w"))

    cols = ["name", "team", "role", "source", playing_time, "nil", "rar", "se",
            "expectedRar", "valueResidual"]
    out = df[cols].sort_values("valueResidual", ascending=False)
    out.to_csv(f"value_vs_nil_{label}.csv", index=False)
    summary[label] = {"rar_per_100k": m * 1e5, "intercept": b, "r2": r2, "n": len(df)}

    print(f"\n=== {label}: RAR = {b:.2f} + {m * 1e5:.2f} per $100k NIL   (R^2 = {r2:.3f}, n = {len(df)})")
    print(out.head(10).round(2).to_string(index=False))

json.dump(summary, open("var_model/nil_value_rar_constants.json", "w"), indent=2)
print("\nSaved value_vs_nil_hitters.csv, value_vs_nil_pitchers.csv, var_model/nil_value_rar_constants.json")
