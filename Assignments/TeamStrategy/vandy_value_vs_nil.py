import sqlite3

import numpy as np
import openpyxl
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
XLSX_PATH = "../../FictionalSEC2026_updated.xlsx"
K_HIT = 277.0
K_PIT = 164.0
TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}


def normalize_play_result(series):
    return series.str.strip().replace(
        {"SIngle": "Single", "Single ": "Single", "Homerun": "HomeRun",
         "error": "Error", "Error ": "Error", "Sacrificie": "Sacrifice",
         "Sacrifice ": "Sacrifice", "sacrifice": "Sacrifice", "Out ": "Out", "OUt": "Out"})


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


wb = openpyxl.load_workbook(XLSX_PATH, read_only=True, data_only=True)


def sheet_to_df(name):
    ws = wb[name]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


all2026 = sheet_to_df("All2026")
all2026 = all2026[all2026["NCAAName"].notna()].copy()
vandy = all2026[all2026["Team"] == "Vanderbilt University"].copy()
print(f"Vanderbilt roster rows in All2026: {len(vandy)}")

conn = sqlite3.connect(DB_PATH)
pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
d1_bat_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) = '2026'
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
mean_jops_2026 = d1_bat_season[d1_bat_season["AB"] >= 100]["JOPS"].mean()

pa_keys_p = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
d1_pit_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       PitcherId, PitchCall, PlayResult, KorBB, OutsOnPlay, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) = '2026'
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
    d1_ppa["PitchCall"] == "InPlay", "OutsOnPlay"].fillna(0)

d1_pit_season = (
    d1_ppa.groupby(["PitcherId", "Year"])
    .agg(BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
d1_pit_season["IP"] = d1_pit_season["Outs"] / 3
d1_pit_season["TBIP"] = (d1_pit_season["BB"] + d1_pit_season["HBP"] + d1_pit_season["TotalBases"]) / d1_pit_season["IP"]
mean_tbip_2026 = d1_pit_season[d1_pit_season["IP"] >= 20]["TBIP"].mean()

# ---------------------------------------------------------------------
# Join Vanderbilt's own roster to the same D1 season stats, same shrinkage.
# ---------------------------------------------------------------------
vandy_hit = vandy[(vandy["RosterPosition"] != "P") & (vandy["TrackmanBatterID"].notna())].copy()
bat_lookup = d1_bat_season.set_index("BatterId")[["PA", "AB", "OBP", "SLG", "JOPS"]]
vandy_hit = vandy_hit.join(bat_lookup, on="TrackmanBatterID", rsuffix="_stat")
vandy_hit["ShrunkJOPS"] = (vandy_hit["AB"] * vandy_hit["JOPS"] + K_HIT * mean_jops_2026) / (vandy_hit["AB"] + K_HIT)
vandy_hit["ShrunkJOPS+"] = 100 * vandy_hit["ShrunkJOPS"] / mean_jops_2026
vandy_hit = vandy_hit.dropna(subset=["ShrunkJOPS+", "NIL"]).copy()

vandy_pit = vandy[(vandy["RosterPosition"] == "P") & (vandy["TrackmanPitcherID"].notna())].copy()
pit_lookup = d1_pit_season.set_index("PitcherId")[["IP", "TBIP"]]
vandy_pit = vandy_pit.join(pit_lookup, on="TrackmanPitcherID", rsuffix="_stat")
vandy_pit["ShrunkTBIP"] = (vandy_pit["IP"] * vandy_pit["TBIP"] + K_PIT * mean_tbip_2026) / (vandy_pit["IP"] + K_PIT)
vandy_pit["ShrunkTBIP-"] = 100 * vandy_pit["ShrunkTBIP"] / mean_tbip_2026
vandy_pit = vandy_pit.dropna(subset=["ShrunkTBIP-", "NIL"]).copy()

# ---------------------------------------------------------------------
# Apply the SAME fitted pool regression line (extracted from the already-
# published pool_combined_*_value.csv) to get Predicted + ValueResidual,
# then see where each Vandy player would RANK if inserted into that pool.
# ---------------------------------------------------------------------
hit_pool = pd.read_csv("pool_combined_hitters_value.csv")
pit_pool = pd.read_csv("pool_combined_pitchers_value.csv")

r1, r2 = hit_pool.iloc[0], hit_pool.iloc[5]
slope_h = (r1["PredictedJOPS+"] - r2["PredictedJOPS+"]) / (r1["logNIL"] - r2["logNIL"])
int_h = r1["PredictedJOPS+"] - slope_h * r1["logNIL"]

r1, r2 = pit_pool.iloc[0], pit_pool.iloc[5]
slope_p = (r1["PredictedTBIP-"] - r2["PredictedTBIP-"]) / (r1["logNIL"] - r2["logNIL"])
int_p = r1["PredictedTBIP-"] - slope_p * r1["logNIL"]

vandy_hit["logNIL"] = np.log1p(vandy_hit["NIL"])
vandy_hit["PredictedJOPS+"] = slope_h * vandy_hit["logNIL"] + int_h
vandy_hit["ValueResidual"] = vandy_hit["ShrunkJOPS+"] - vandy_hit["PredictedJOPS+"]

vandy_pit["logNIL"] = np.log1p(vandy_pit["NIL"])
vandy_pit["PredictedTBIP-"] = slope_p * vandy_pit["logNIL"] + int_p
vandy_pit["ValueResidual"] = vandy_pit["PredictedTBIP-"] - vandy_pit["ShrunkTBIP-"]

pool_resid_h = hit_pool["ValueResidual"].sort_values(ascending=False).values
pool_resid_p = pit_pool["ValueResidual"].sort_values(ascending=False).values


def rank_if_inserted(resid, pool_sorted_desc):
    return int((pool_sorted_desc > resid).sum()) + 1


vandy_hit["RankIfInPool"] = vandy_hit["ValueResidual"].apply(lambda v: rank_if_inserted(v, pool_resid_h))
vandy_hit["PoolSize"] = len(hit_pool) + 1
vandy_pit["RankIfInPool"] = vandy_pit["ValueResidual"].apply(lambda v: rank_if_inserted(v, pool_resid_p))
vandy_pit["PoolSize"] = len(pit_pool) + 1

pd.set_option("display.width", 160)
print(f"\nHitter regression used: ShrunkJOPS+ = {slope_h:.4f} * logNIL + {int_h:.3f}")
print(f"Pitcher regression used: ShrunkTBIP- = {slope_p:.4f} * logNIL + {int_p:.3f}")

print("\n=== Vanderbilt HITTERS: value vs. NIL cost (vs. the full combined draft pool) ===")
print(vandy_hit.sort_values("ValueResidual", ascending=False)
      [["NCAAName", "RosterPosition", "NIL", "ShrunkJOPS+", "PredictedJOPS+", "ValueResidual", "RankIfInPool", "PoolSize"]]
      .round(2).to_string(index=False))

print("\n=== Vanderbilt PITCHERS: value vs. NIL cost (vs. the full combined draft pool) ===")
print(vandy_pit.sort_values("ValueResidual", ascending=False)
      [["NCAAName", "NIL", "ShrunkTBIP-", "PredictedTBIP-", "ValueResidual", "RankIfInPool", "PoolSize"]]
      .round(2).to_string(index=False))
