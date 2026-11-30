import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}

K_HIT = 277.0   # AB, from shrinkage.py
K_PIT = 164.0   # IP, from shrinkage.py


def normalize_play_result(series):
    return series.str.strip().replace(
        {
            "SIngle": "Single", "Single ": "Single", "Homerun": "HomeRun",
            "error": "Error", "Error ": "Error", "Sacrificie": "Sacrifice",
            "Sacrifice ": "Sacrifice", "sacrifice": "Sacrifice",
            "Out ": "Out", "OUt": "Out",
        }
    )


def normalize_pitch_call(series):
    return series.str.strip().replace({"Inplay": "InPlay", "inPlay": "InPlay"})


def normalize_korbb(series):
    return series.str.strip().replace({"walk": "Walk", "StrikeOut": "Strikeout"})


def classify(row):
    if row["KorBB"] == "Strikeout":
        return "Strikeout", True, False, 0
    if row["KorBB"] == "Walk":
        return "Walk", False, False, 0
    if row["PitchCall"] == "HitByPitch":
        return "HBP", False, False, 0
    if row["PitchCall"] == "InPlay":
        pr = row["PlayResult"]
        if pr == "Sacrifice":
            return "Sacrifice", False, False, 0
        if pr in TOTAL_BASES:
            return pr, True, True, TOTAL_BASES[pr]
        if pr in ("Out", "Error", "FieldersChoice"):
            return pr, True, False, 0
        return "Unknown_InPlay", False, False, 0
    return "Unresolved", False, False, 0


conn = sqlite3.connect(DB_PATH)

# ---------------------------------------------------------------------
# League-wide 2026 hitter season stats, by BatterId.
# ---------------------------------------------------------------------
pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
bat_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) = '2026'
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterId IS NOT NULL
"""
raw = pd.read_sql_query(bat_query, conn)
raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
raw["KorBB"] = normalize_korbb(raw["KorBB"])
idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
pa = raw.loc[idx].copy()
res = pa.apply(classify, axis=1, result_type="expand")
res.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
pa = pd.concat([pa, res], axis=1)
pa = pa[pa["Outcome"] != "Unresolved"].copy()
pa["IsPA_forOBP"] = pa["IsAB"] | pa["Outcome"].isin(["Walk", "HBP", "Sacrifice"])

bat_season = (
    pa.groupby("BatterId")
    .agg(PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
         BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"))
    .reset_index()
)
bat_season["OBP"] = (bat_season["H"] + bat_season["BB"] + bat_season["HBP"]) / bat_season["PA"]
bat_season["SLG"] = bat_season["TotalBases"] / bat_season["AB"]
bat_season["JOPS"] = 3 * bat_season["OBP"] + bat_season["SLG"]
d1_mean_jops = bat_season[bat_season["AB"] >= 100]["JOPS"].mean()
bat_season["ShrunkJOPS"] = (bat_season["AB"] * bat_season["JOPS"] + K_HIT * d1_mean_jops) / (bat_season["AB"] + K_HIT)
bat_season["ShrunkJOPS+"] = 100 * bat_season["ShrunkJOPS"] / d1_mean_jops
print(f"D1 2026 mean qualified JOPS: {d1_mean_jops:.3f}")

# ---------------------------------------------------------------------
# League-wide 2026 pitcher season stats, by PitcherId.
# ---------------------------------------------------------------------
pa_keys_p = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
pit_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       PitcherId, PitchCall, PlayResult, KorBB, OutsOnPlay, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) = '2026'
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND PitcherId IS NOT NULL
"""
praw = pd.read_sql_query(pit_query, conn)
conn.close()
praw["PlayResult"] = normalize_play_result(praw["PlayResult"])
praw["PitchCall"] = normalize_pitch_call(praw["PitchCall"])
praw["KorBB"] = normalize_korbb(praw["KorBB"])
idxp = praw.groupby(pa_keys_p)["PitchofPA"].idxmax()
ppa = praw.loc[idxp].copy()
resp = ppa.apply(classify, axis=1, result_type="expand")
resp.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
ppa = pd.concat([ppa, resp], axis=1)
ppa = ppa[ppa["Outcome"] != "Unresolved"].copy()
ppa["OutsThisPA"] = 0
ppa.loc[ppa["Outcome"] == "Strikeout", "OutsThisPA"] = 1
ppa.loc[ppa["PitchCall"] == "InPlay", "OutsThisPA"] = ppa.loc[ppa["PitchCall"] == "InPlay", "OutsOnPlay"].fillna(0)

pit_season = (
    ppa.groupby("PitcherId")
    .agg(BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
pit_season["IP"] = pit_season["Outs"] / 3
pit_season["TBIP"] = (pit_season["BB"] + pit_season["HBP"] + pit_season["TotalBases"]) / pit_season["IP"]
d1_mean_tbip = pit_season[pit_season["IP"] >= 20]["TBIP"].mean()
pit_season["ShrunkTBIP"] = (pit_season["IP"] * pit_season["TBIP"] + K_PIT * d1_mean_tbip) / (pit_season["IP"] + K_PIT)
pit_season["ShrunkTBIP-"] = 100 * pit_season["ShrunkTBIP"] / d1_mean_tbip
print(f"D1 2026 mean qualified TBIP: {d1_mean_tbip:.3f}")

# ---------------------------------------------------------------------
# Join to the league roster.
# ---------------------------------------------------------------------
roster = pd.read_csv("all2026_roster.csv")
roster = roster[roster["Team"] != "Vanderbilt University"].copy()  # already handled separately

hitters = roster[roster["TrackmanBatterID"].notna()].merge(
    bat_season, left_on="TrackmanBatterID", right_on="BatterId", how="left"
)
pitchers = roster[roster["TrackmanPitcherID"].notna()].merge(
    pit_season, left_on="TrackmanPitcherID", right_on="PitcherId", how="left"
)

hitters.to_csv("league_hitters_shrunk.csv", index=False)
pitchers.to_csv("league_pitchers_shrunk.csv", index=False)
print(f"\n{len(hitters)} league hitters, {len(pitchers)} league pitchers matched (excl. Vanderbilt)")
