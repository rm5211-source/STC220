import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
POOL_CSV = "/tmp/pool_2024_25.csv"

K_HIT = 277.0
K_PIT = 164.0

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
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2024','2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterId IS NOT NULL
"""
d1_raw = pd.read_sql_query(d1_bat_query, conn)
d1_raw["PlayResult"] = normalize_play_result(d1_raw["PlayResult"])
d1_raw["PitchCall"] = normalize_pitch_call(d1_raw["PitchCall"])
d1_raw["KorBB"] = normalize_korbb(d1_raw["KorBB"])
d1_raw["Year"] = d1_raw["Date"].str[:4]
idx = d1_raw.groupby(pa_keys)["PitchofPA"].idxmax()
d1_pa = d1_raw.loc[idx].copy()
res = d1_pa.apply(classify, axis=1, result_type="expand")
res.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
d1_pa = pd.concat([d1_pa, res], axis=1)
d1_pa = d1_pa[d1_pa["Outcome"] != "Unresolved"].copy()
d1_pa["IsPA_forOBP"] = d1_pa["IsAB"] | d1_pa["Outcome"].isin(["Walk", "HBP", "Sacrifice"])

d1_bat_season = (
    d1_pa.groupby(["BatterId", "Year"])
    .agg(PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
         BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"))
    .reset_index()
)
d1_bat_season["OBP"] = (d1_bat_season["H"] + d1_bat_season["BB"] + d1_bat_season["HBP"]) / d1_bat_season["PA"]
d1_bat_season["SLG"] = d1_bat_season["TotalBases"] / d1_bat_season["AB"]
d1_bat_season["JOPS"] = 3 * d1_bat_season["OBP"] + d1_bat_season["SLG"]
d1_mean_jops = d1_bat_season[d1_bat_season["AB"] >= 100].groupby("Year")["JOPS"].mean()
print("D1 mean qualified JOPS by year:", d1_mean_jops.to_dict())

pa_keys_p = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
d1_pit_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       PitcherId, PitchCall, PlayResult, KorBB, OutsOnPlay, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2024','2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND PitcherId IS NOT NULL
"""
d1_praw = pd.read_sql_query(d1_pit_query, conn)
conn.close()
d1_praw["PlayResult"] = normalize_play_result(d1_praw["PlayResult"])
d1_praw["PitchCall"] = normalize_pitch_call(d1_praw["PitchCall"])
d1_praw["KorBB"] = normalize_korbb(d1_praw["KorBB"])
d1_praw["Year"] = d1_praw["Date"].str[:4]
idxp = d1_praw.groupby(pa_keys_p)["PitchofPA"].idxmax()
d1_ppa = d1_praw.loc[idxp].copy()
resp = d1_ppa.apply(classify, axis=1, result_type="expand")
resp.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
d1_ppa = pd.concat([d1_ppa, resp], axis=1)
d1_ppa = d1_ppa[d1_ppa["Outcome"] != "Unresolved"].copy()
d1_ppa["OutsThisPA"] = 0
d1_ppa.loc[d1_ppa["Outcome"] == "Strikeout", "OutsThisPA"] = 1
d1_ppa.loc[d1_ppa["PitchCall"] == "InPlay", "OutsThisPA"] = d1_ppa.loc[
    d1_ppa["PitchCall"] == "InPlay", "OutsOnPlay"
].fillna(0)

d1_pit_season = (
    d1_ppa.groupby(["PitcherId", "Year"])
    .agg(BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
d1_pit_season["IP"] = d1_pit_season["Outs"] / 3
d1_pit_season["TBIP"] = (d1_pit_season["BB"] + d1_pit_season["HBP"] + d1_pit_season["TotalBases"]) / d1_pit_season["IP"]
d1_mean_tbip = d1_pit_season[d1_pit_season["IP"] >= 20].groupby("Year")["TBIP"].mean()
print("D1 mean qualified TBIP by year:", d1_mean_tbip.to_dict())

# ---------------------------------------------------------------------
# Full pool board: every hitter (any position) with 30+ PA, every
# pitcher with 10+ IP. Shrinkage applied with the same constants
# derived earlier (k=277 AB hitters, k=164 IP pitchers).
# ---------------------------------------------------------------------
pool = pd.read_csv(POOL_CSV)

hit_pool = pool[(pool["RosterPosition"] != "P") & (pool["PA"] >= 30) & (pool["TrackmanBatterID"].notna())].copy()
hit_pool["Year_str"] = hit_pool["Season"].astype(str)
bat_lookup = d1_bat_season.set_index(["BatterId", "Year"])[["AB", "OBP", "SLG", "JOPS"]]
hit_pool = hit_pool.join(bat_lookup, on=["TrackmanBatterID", "Year_str"])
hit_pool["JOPS+"] = hit_pool.apply(
    lambda r: 100 * r["JOPS"] / d1_mean_jops.get(r["Year_str"], np.nan) if pd.notna(r["JOPS"]) else np.nan, axis=1
)
hit_pool["ShrunkJOPS"] = hit_pool.apply(
    lambda r: (r["AB"] * r["JOPS"] + K_HIT * d1_mean_jops.get(r["Year_str"], np.nan)) / (r["AB"] + K_HIT)
    if pd.notna(r["JOPS"]) else np.nan, axis=1
)
hit_pool["ShrunkJOPS+"] = hit_pool.apply(
    lambda r: 100 * r["ShrunkJOPS"] / d1_mean_jops.get(r["Year_str"], np.nan) if pd.notna(r["ShrunkJOPS"]) else np.nan,
    axis=1
)

pit_pool = pool[(pool["RosterPosition"] == "P") & (pool["IP"] >= 10) & (pool["TrackmanPitcherID"].notna())].copy()
pit_pool["Year_str"] = pit_pool["Season"].astype(str)
pit_lookup = d1_pit_season.set_index(["PitcherId", "Year"])[["IP", "TBIP"]].rename(columns={"IP": "IP_check"})
pit_pool = pit_pool.join(pit_lookup, on=["TrackmanPitcherID", "Year_str"])
pit_pool["TBIP-"] = pit_pool.apply(
    lambda r: 100 * r["TBIP"] / d1_mean_tbip.get(r["Year_str"], np.nan) if pd.notna(r["TBIP"]) else np.nan, axis=1
)
pit_pool["ShrunkTBIP"] = pit_pool.apply(
    lambda r: (r["IP"] * r["TBIP"] + K_PIT * d1_mean_tbip.get(r["Year_str"], np.nan)) / (r["IP"] + K_PIT)
    if pd.notna(r["TBIP"]) else np.nan, axis=1
)
pit_pool["ShrunkTBIP-"] = pit_pool.apply(
    lambda r: 100 * r["ShrunkTBIP"] / d1_mean_tbip.get(r["Year_str"], np.nan) if pd.notna(r["ShrunkTBIP"]) else np.nan,
    axis=1
)

hit_pool = hit_pool.dropna(subset=["ShrunkJOPS+"]).sort_values("ShrunkJOPS+", ascending=False)
pit_pool = pit_pool.dropna(subset=["ShrunkTBIP-"]).sort_values("ShrunkTBIP-")

pd.set_option("display.width", 160)
print(f"\n=== Top 25 hitters, full recruiting pool (30+ PA), by shrunk JOPS+ ===")
print(hit_pool[["NCAAName", "Team", "RosterPosition", "PositionsPlayed", "Season", "PA", "NIL", "JOPS+", "ShrunkJOPS+"]]
      .head(25).round(1).to_string(index=False))

print(f"\n=== Top 25 pitchers, full recruiting pool (10+ IP), by shrunk TBIP- ===")
print(pit_pool[["NCAAName", "Team", "PositionsPlayed", "Season", "IP", "NIL", "TBIP-", "ShrunkTBIP-"]]
      .head(25).round(1).to_string(index=False))

hit_pool.to_csv("pool_hitters_full_board.csv", index=False)
pit_pool.to_csv("pool_pitchers_full_board.csv", index=False)
print("\nSaved: pool_hitters_full_board.csv, pool_pitchers_full_board.csv")
