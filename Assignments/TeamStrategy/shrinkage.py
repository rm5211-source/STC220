import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}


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
pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
d1_bat_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterId IS NOT NULL
"""
raw = pd.read_sql_query(d1_bat_query, conn)
raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
raw["KorBB"] = normalize_korbb(raw["KorBB"])
raw["Year"] = raw["Date"].str[:4]
idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
pa = raw.loc[idx].copy()
res = pa.apply(classify, axis=1, result_type="expand")
res.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
pa = pd.concat([pa, res], axis=1)
pa = pa[pa["Outcome"] != "Unresolved"].copy()
pa["IsPA_forOBP"] = pa["IsAB"] | pa["Outcome"].isin(["Walk", "HBP", "Sacrifice"])

season = (
    pa.groupby(["BatterId", "Year"])
    .agg(PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
         BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"))
    .reset_index()
)
season["OBP"] = (season["H"] + season["BB"] + season["HBP"]) / season["PA"]
season["SLG"] = season["TotalBases"] / season["AB"]
season["JOPS"] = 3 * season["OBP"] + season["SLG"]
d1_mean_jops = season[season["AB"] >= 100].groupby("Year")["JOPS"].mean()

# ---------------------------------------------------------------------
# Cross-over-point shrinkage constant (Tango/Lichtman/Dolphin method):
# k such that reliability = n_avg / (n_avg + k) matches the actual
# year-to-year correlation r, measured across a wide AB range (not just
# "qualified") so small samples are represented in estimating k itself.
# ---------------------------------------------------------------------
wide = season.pivot(index="BatterId", columns="Year", values=["AB", "JOPS"])
wide.columns = [f"{s}_{y}" for s, y in wide.columns]
wide = wide.dropna(subset=["AB_2025", "AB_2026", "JOPS_2025", "JOPS_2026"])
wide = wide[(wide["AB_2025"] >= 30) & (wide["AB_2026"] >= 30)]

r = np.corrcoef(wide["JOPS_2025"], wide["JOPS_2026"])[0, 1]
n_avg = wide["AB_2025"].mean()
k_hit = n_avg * (1 - r) / r
print(f"Hitters: n={len(wide)}, year-to-year r={r:.3f}, avg AB={n_avg:.0f}, "
      f"shrinkage constant k={k_hit:.0f} AB")

# ---------------------------------------------------------------------
# Same for pitchers (TBIP).
# ---------------------------------------------------------------------
pa_keys_p = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
d1_pit_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       PitcherId, PitchCall, PlayResult, KorBB, OutsOnPlay, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND PitcherId IS NOT NULL
"""
praw = pd.read_sql_query(d1_pit_query, conn)
conn.close()
praw["PlayResult"] = normalize_play_result(praw["PlayResult"])
praw["PitchCall"] = normalize_pitch_call(praw["PitchCall"])
praw["KorBB"] = normalize_korbb(praw["KorBB"])
praw["Year"] = praw["Date"].str[:4]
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
    ppa.groupby(["PitcherId", "Year"])
    .agg(BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
pit_season["IP"] = pit_season["Outs"] / 3
pit_season["TBIP"] = (pit_season["BB"] + pit_season["HBP"] + pit_season["TotalBases"]) / pit_season["IP"]
d1_mean_tbip = pit_season[pit_season["IP"] >= 20].groupby("Year")["TBIP"].mean()

widep = pit_season.pivot(index="PitcherId", columns="Year", values=["IP", "TBIP"])
widep.columns = [f"{s}_{y}" for s, y in widep.columns]
widep = widep.dropna(subset=["IP_2025", "IP_2026", "TBIP_2025", "TBIP_2026"])
widep = widep[(widep["IP_2025"] >= 10) & (widep["IP_2026"] >= 10)]

rp = np.corrcoef(widep["TBIP_2025"], widep["TBIP_2026"])[0, 1]
n_avg_p = widep["IP_2025"].mean()
k_pit = n_avg_p * (1 - rp) / rp
print(f"Pitchers: n={len(widep)}, year-to-year r={rp:.3f}, avg IP={n_avg_p:.0f}, "
      f"shrinkage constant k={k_pit:.0f} IP")

# ---------------------------------------------------------------------
# Apply to our 8 cut candidates + the 3 we're keeping-under-review,
# using each player's 2026 AB/IP and JOPS/TBIP already on record.
# ---------------------------------------------------------------------
hitters_check = {
    "Quillen, Carson": None,  # 0 AB -- shrinks to exactly league average
    "Sears, Cade": None,
    "Kea, Aukai": None,
}
pitchers_check = {
    "Cordova, Deegan": None,
    "Barton, Hudson": None,
    "Teague, Nate": None,
    "Bristow, Tristan": None,
    "Stillman, Aiden": None,
    "Guth, Luke": None,
}

van_hit = pd.read_csv("vandy_hitter_jops_park_adjusted.csv")
van_hit26 = van_hit[van_hit["Year"] == 2026].set_index("Batter")
van_pit = pd.read_csv("vandy_pitcher_tbip_park_adjusted.csv")
van_pit26 = van_pit[van_pit["Year"] == 2026].set_index("Pitcher")

d1_mean_jops_26 = d1_mean_jops["2026"]
d1_mean_tbip_26 = d1_mean_tbip["2026"]

print("\n=== Shrunk JOPS+ (hitters) ===")
for name in ["Sears, Cade", "Kea, Aukai"]:
    row = van_hit26.loc[name]
    ab, jops = row["AB"], row["JOPS_ParkNeutral"]
    shrunk_jops = (ab * jops + k_hit * d1_mean_jops_26) / (ab + k_hit)
    shrunk_jops_plus = 100 * shrunk_jops / d1_mean_jops_26
    raw_jops_plus = 100 * jops / d1_mean_jops_26
    print(f"{name}: AB={ab:.0f}  raw JOPS+={raw_jops_plus:.1f}  ->  shrunk JOPS+={shrunk_jops_plus:.1f}")

print("\n=== Shrunk TBIP- (pitchers) ===")
for name in ["Barton, Hudson", "Teague, Nate", "Bristow, Tristan", "Stillman, Aiden", "Guth, Luke"]:
    row = van_pit26.loc[name]
    ip, tbip = row["IP"], row["TBIP_ParkNeutral"]
    shrunk_tbip = (ip * tbip + k_pit * d1_mean_tbip_26) / (ip + k_pit)
    shrunk_tbip_minus = 100 * shrunk_tbip / d1_mean_tbip_26
    raw_tbip_minus = 100 * tbip / d1_mean_tbip_26
    print(f"{name}: IP={ip:.1f}  raw TBIP-={raw_tbip_minus:.1f}  ->  shrunk TBIP-={shrunk_tbip_minus:.1f}")
