"""
Redundancy / novelty ("Most similar to X") for EVERY player on the Hitting and Pitching
boards, compared against Vanderbilt's KEPT roster (roster files minus the board's default
cut + transfer list).

Rebuilt Nov 30 2026: the Oct 9 script was lost; this reproduces its method, verified on
the old board entries (pitchers: same closest player 116/116, median redundancy error
0.006; hitters: 132/137, median error 0.11 -- the misses are batters whose side can't be
looked up). Two deliberate changes from Oct 9:
  * comparison roster = KEPT roster. The old one still held 10 players who transferred
    out; they are now in the available pool and would have matched themselves.
  * standardization population = everyone on the board + the kept roster (was the
    Oct 9 board of ~270).
  * profiles are shrunk toward the average by w = n / (n + K) (K = 277 PA / 164 IP, as
    for RAR) before comparing. Without it, removing the playing-time floors let 1-PA
    hitters (extreme one-ball profiles = maximum novelty) jump into the top 10.

Method (unchanged):
  hitters  features: avg exit velo + avg launch angle (every tracked ball, fouls too),
           whiff% (whiffs / swings), hard-hit% (EV >= 95 / all pitches seen),
           ISO (SLG - AVG), handedness (1 = bats left).  2024-2026, all levels.
  pitchers features: avg velocity (all pitches), fastball / breaking / offspeed usage
           (cutter = fastball; shares of classified pitches; AutoPitchType, falling back
           to TaggedPitchType), handedness (1 = throws left).
  z-score each feature, Euclidean distance to the nearest kept-roster player,
  similarity = exp(-d^2 / (2 * 2.0^2)), redundancy = 12 * sim, novelty = 6 * (1 - sim),
  why = the 3 features where the two are closest.
Players with no TrackMan pitches get null (no tilt), as before.
The board adds (novelty - redundancy) x 0.3 to the score.
"""
import json
import sqlite3

import numpy as np
import pandas as pd

DB = "../../Data/TM.sqlite"
VM = "var_model/"
BW = 2.0
CUTS = {  # same list as the live board's DEFAULT_CUTS (8 cuts + 10 transfers)
    "Johnstone, Carter", "Stillman, Aiden", "Reynolds, Korbin", "Taylor, Nate", "Hampton, Will",
    "Cordova, Deegan", "Quillen, Carson", "Sears, Cade", "Kranzler, Alex", "Nye, Austin",
    "Johnstone, Logan", "Guth, Luke", "Whitcomb, Mack", "Shorey, Matthew", "Jensen, Max",
    "Goodin, Tommy", "Bristow, Tristan", "Baird, Tyler"}

con = sqlite3.connect(DB)


def numeric(v):
    s = str(v).replace("_pit", "")
    return int(s) if s.isdigit() else None


def similarity_layer(board, roster, feat, labels, board_ids, roster_ids, vol, k):
    """Fill redundancy/novelty/closestHeld/why on board entries in place.

    Profiles are shrunk toward the population mean by w = n / (n + k) (n = the player's
    PA or IP, same k as RAR) before z-scoring, so a 1-PA hitter counts as an average
    profile instead of an extreme one (an extreme profile scores maximum novelty).
    """
    rows = [(p, board_ids(p)) for p in board]
    have = [(p, i) for p, i in rows if i in feat.index]
    ros = [(r, roster_ids(r)) for r in roster if r["name"] not in CUTS]
    ros = [(r, i) for r, i in ros if i in feat.index]
    cols = list(labels)
    cont = [c for c in cols if c != "L"]
    raw_mu = feat.loc[sorted({i for _, i in have} | {i for _, i in ros}), cont].mean()

    def shrunk(entry, i):
        n = float(entry.get(vol) or 0)
        w = n / (n + k)
        f = feat.loc[i, cont]
        return w * f.fillna(raw_mu) + (1 - w) * raw_mu

    S = pd.DataFrame([shrunk(e, i) for e, i in have + ros])
    mu, sd = S.mean(), S.std(ddof=0)

    def vec_of(entry, i):
        f = shrunk(entry, i)
        return np.array([((f[c] - mu[c]) / sd[c]) if c != "L" else feat.loc[i, "L"] for c in cols], float)

    R = np.array([vec_of(r, i) for r, i in ros])
    R = np.nan_to_num(R)
    names = [r["name"] for r, _ in ros]
    for p in board:
        p["redundancy"] = p["novelty"] = p["closestHeld"] = p["why"] = None
    for p, i in have:
        x = np.nan_to_num(vec_of(p, i))
        d = np.sqrt(((R - x) ** 2).sum(1))
        j = int(d.argmin())
        sim = float(np.exp(-d[j] ** 2 / (2 * BW * BW)))
        p["redundancy"] = round(12 * sim, 2)
        p["novelty"] = round(6 * (1 - sim), 2)
        p["closestHeld"] = names[j]
        closest = np.argsort(np.abs(R[j] - x))[:3]
        p["why"] = ", ".join(labels[cols[k]] for k in closest)
    return len(have), len(board), len(ros)


# ---------------------------------------------------------------- hitters
b = pd.read_sql("""SELECT BatterId, BatterSide, PitchCall, PlayResult, KorBB, ExitSpeed, Angle,
       GameID, Inning, [Top/Bottom] TB, PAofInning, PitchofPA
FROM pitches WHERE BatterId IS NOT NULL AND substr(Date,1,4) IN ('2024','2025','2026')""", con)
b["PitchCall"] = b["PitchCall"].str.strip().replace({"Inplay": "InPlay"})
b["PlayResult"] = b["PlayResult"].str.strip().replace({"SIngle": "Single", "Homerun": "HomeRun"})
swing = b["PitchCall"].isin(["StrikeSwinging", "FoulBallNotFieldable", "FoulBall", "FoulBallFieldable", "InPlay"])
g = b.assign(swing=swing, whiff=b["PitchCall"] == "StrikeSwinging", hard=b["ExitSpeed"] >= 95).groupby("BatterId")
last = b.loc[b.groupby(["BatterId", "GameID", "Inning", "TB", "PAofInning"])["PitchofPA"].idxmax()]
hit = last["PlayResult"].isin(["Single", "Double", "Triple", "HomeRun"])
tb = last["PlayResult"].map({"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}).fillna(0)
ab = last["PlayResult"].isin(["Single", "Double", "Triple", "HomeRun", "Out", "Error", "FieldersChoice"]) | (last["KorBB"] == "Strikeout")
lg = last.assign(hit=hit, tb=tb, ab=ab).groupby("BatterId")
hfeat = pd.DataFrame({
    "avgEV": g["ExitSpeed"].mean(), "avgLA": g["Angle"].mean(),
    "whiffPct": 100 * g["whiff"].sum() / g["swing"].sum().replace(0, np.nan),
    "hardHitPct": 100 * g["hard"].sum() / g.size(),
    "iso": (lg["tb"].sum() - lg["hit"].sum()) / lg["ab"].sum().replace(0, np.nan),
})
side = b[b["BatterSide"].isin(["Left", "Right"])].groupby("BatterId")["BatterSide"].agg(lambda s: s.value_counts().index[0])
hfeat["L"] = (side.reindex(hfeat.index) == "Left").astype(float)
H_LABELS = {"avgEV": "avg exit velocity", "avgLA": "launch angle", "whiffPct": "whiff rate",
            "hardHitPct": "hard-hit rate", "iso": "isolated power", "L": "handedness"}

hb = json.load(open(VM + "draft_board_hitters_data.json"))
hr = json.load(open(VM + "vandy_hitters_roster.json"))
n = similarity_layer(hb, hr, hfeat, H_LABELS, lambda p: numeric(p["id"]), lambda r: numeric(r.get("batterId")), "pa", 277.0)
json.dump(hb, open(VM + "draft_board_hitters_data.json", "w"))
print(f"Hitters: tilt computed for {n[0]} of {n[1]} board rows, against {n[2]} kept Vanderbilt hitters")

# ---------------------------------------------------------------- pitchers
q = pd.read_sql("""SELECT PitcherId, PitcherThrows, RelSpeed, AutoPitchType, TaggedPitchType FROM pitches
WHERE PitcherId IS NOT NULL AND substr(Date,1,4) IN ('2024','2025','2026')""", con)
typ = q["AutoPitchType"].where(q["AutoPitchType"].notna() & (q["AutoPitchType"] != "Other"), q["TaggedPitchType"])
FB = {"Four-Seam", "Sinker", "Cutter", "Fastball", "FourSeamFastBall", "TwoSeamFastBall", "OneSeamFastBall"}
BR = {"Slider", "Curveball", "Sweeper", "Knuckleball"}
OS = {"Changeup", "ChangeUp", "Splitter"}
q["cat"] = np.where(typ.isin(FB), "FB", np.where(typ.isin(BR), "BR", np.where(typ.isin(OS), "OS", "X")))
cl = q[q["cat"] != "X"].groupby("PitcherId")["cat"]
pfeat = pd.DataFrame({
    "velo": q.groupby("PitcherId")["RelSpeed"].mean(),
    "fb": cl.apply(lambda s: 100 * (s == "FB").mean()),
    "br": cl.apply(lambda s: 100 * (s == "BR").mean()),
    "os": cl.apply(lambda s: 100 * (s == "OS").mean()),
})
hand = q[q["PitcherThrows"].isin(["Left", "Right"])].groupby("PitcherId")["PitcherThrows"].agg(lambda s: s.value_counts().index[0])
pfeat["L"] = (hand.reindex(pfeat.index) == "Left").astype(float)
P_LABELS = {"velo": "velocity", "fb": "fastball usage", "br": "breaking-ball usage", "os": "offspeed usage", "L": "handedness"}

pb = json.load(open(VM + "draft_board_data.json"))
pr = json.load(open(VM + "vandy_roster.json"))
n = similarity_layer(pb, pr, pfeat, P_LABELS, lambda p: numeric(p["id"]), lambda r: numeric(r.get("pitcherId")), "ip", 164.0)
json.dump(pb, open(VM + "draft_board_data.json", "w"))
print(f"Pitchers: tilt computed for {n[0]} of {n[1]} board rows, against {n[2]} kept Vanderbilt pitchers")
