import sqlite3

import numpy as np
import pandas as pd

OUTLINE_DIR = "../../StadiumOutlines"
DB_PATH = "../../Data/TM.sqlite"
TEAM = "VAN_COM"
START_DATE, END_DATE = "2025-01-01", "2026-12-31"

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


# ---------------------------------------------------------------------
# Load the per-park geometric factor (bases/BIP, built in
# park_factor_geometric.py) and the Trackman-name -> stadium_id map.
# Parks with no traced outline, or too few BIP to trust, get 0.0 (i.e.
# treated as neutral rather than guessed at).
# ---------------------------------------------------------------------
park_factor = pd.read_csv("park_factor_geometric.csv").set_index("stadium_id")
stadium_names = pd.read_csv(f"{OUTLINE_DIR}/trackman_stadium_names.csv")
name_to_id = dict(zip(stadium_names["trackman_stadium"], stadium_names["stadium_id"]))
factor_lookup = park_factor["ParkFactor_BasesPerBIP"].to_dict()


def stadium_park_factor(stadium_name):
    sid = name_to_id.get(stadium_name)
    return factor_lookup.get(sid, 0.0)


conn = sqlite3.connect(DB_PATH)

# ---------------------------------------------------------------------
# Vanderbilt hitters -- PA-level, with Stadium kept this time.
# ---------------------------------------------------------------------
pa_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, Batter, PitcherTeam, Stadium,
       PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level = 'D1' AND BatterTeam = ? AND Date >= ? AND Date <= ?
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
"""
raw_h = pd.read_sql_query(pa_query, conn, params=(TEAM, START_DATE, END_DATE))
raw_h["PlayResult"] = normalize_play_result(raw_h["PlayResult"])
raw_h["PitchCall"] = normalize_pitch_call(raw_h["PitchCall"])
raw_h["KorBB"] = normalize_korbb(raw_h["KorBB"])
raw_h["Year"] = raw_h["Date"].str[:4]

pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
idx = raw_h.groupby(pa_keys)["PitchofPA"].idxmax()
hit_pa = raw_h.loc[idx].copy()
res = hit_pa.apply(classify, axis=1, result_type="expand")
res.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
hit_pa = pd.concat([hit_pa, res], axis=1)
hit_pa = hit_pa[hit_pa["Outcome"] != "Unresolved"].copy()
hit_pa["IsPA_forOBP"] = hit_pa["IsAB"] | hit_pa["Outcome"].isin(["Walk", "HBP", "Sacrifice"])
hit_pa["IsInPlayAB"] = hit_pa["Outcome"].isin(list(TOTAL_BASES) + ["Out", "Error", "FieldersChoice"])
hit_pa["ParkFactor"] = hit_pa["Stadium"].map(stadium_park_factor)

hitter_season = (
    hit_pa.groupby(["Batter", "Year"])
    .agg(
        PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
        BB=("Outcome", lambda s: (s == "Walk").sum()),
        HBP=("Outcome", lambda s: (s == "HBP").sum()),
        TotalBases=("ActualBases", "sum"),
        BIP=("IsInPlayAB", "sum"),
    )
    .reset_index()
)
# Player's own park exposure: sum of (that BIP's park factor) over every
# ball they put in play, across every park they actually played at.
park_exposure = (
    hit_pa[hit_pa["IsInPlayAB"]].groupby(["Batter", "Year"])["ParkFactor"].sum()
    .rename("ParkFactorSum").reset_index()
)
hitter_season = hitter_season.merge(park_exposure, on=["Batter", "Year"], how="left")
hitter_season["ParkFactorSum"] = hitter_season["ParkFactorSum"].fillna(0.0)
hitter_season["ParkAdjPerAB"] = hitter_season["ParkFactorSum"] / hitter_season["AB"]

hitter_season["OBP"] = (hitter_season["H"] + hitter_season["BB"] + hitter_season["HBP"]) / hitter_season["PA"]
hitter_season["SLG"] = hitter_season["TotalBases"] / hitter_season["AB"]
hitter_season["SLG_ParkNeutral"] = hitter_season["SLG"] - hitter_season["ParkAdjPerAB"]
hitter_season["JOPS"] = 3 * hitter_season["OBP"] + hitter_season["SLG"]
hitter_season["JOPS_ParkNeutral"] = 3 * hitter_season["OBP"] + hitter_season["SLG_ParkNeutral"]

print("=== Vanderbilt hitters: park-geometry adjustment (2025-2026) ===")
print("(ParkAdjPerAB = bases/AB this player's own BIP gained purely from fence geometry;")
print(" positive = their parks helped them; SLG_ParkNeutral removes it)\n")
show = hitter_season.sort_values(["Year", "AB"], ascending=[True, False])
print(show[["Batter", "Year", "AB", "SLG", "ParkAdjPerAB", "SLG_ParkNeutral", "JOPS", "JOPS_ParkNeutral"]]
      .round(4).to_string(index=False))

# ---------------------------------------------------------------------
# Vanderbilt pitchers -- same treatment, for TBIP.
# ---------------------------------------------------------------------
pa_query_p = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       PitcherId, Pitcher, Stadium,
       PitchCall, PlayResult, KorBB, OutsOnPlay, Date
FROM pitches
WHERE Level = 'D1' AND PitcherTeam = ? AND Date >= ? AND Date <= ?
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
"""
raw_p = pd.read_sql_query(pa_query_p, conn, params=(TEAM, START_DATE, END_DATE))
conn.close()
raw_p["PlayResult"] = normalize_play_result(raw_p["PlayResult"])
raw_p["PitchCall"] = normalize_pitch_call(raw_p["PitchCall"])
raw_p["KorBB"] = normalize_korbb(raw_p["KorBB"])
raw_p["Year"] = raw_p["Date"].str[:4]

pa_keys_p = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
idx_p = raw_p.groupby(pa_keys_p)["PitchofPA"].idxmax()
pit_pa = raw_p.loc[idx_p].copy()
res_p = pit_pa.apply(classify, axis=1, result_type="expand")
res_p.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
pit_pa = pd.concat([pit_pa, res_p], axis=1)
pit_pa = pit_pa[pit_pa["Outcome"] != "Unresolved"].copy()
pit_pa["IsInPlayAB"] = pit_pa["Outcome"].isin(list(TOTAL_BASES) + ["Out", "Error", "FieldersChoice"])
pit_pa["ParkFactor"] = pit_pa["Stadium"].map(stadium_park_factor)
pit_pa["OutsThisPA"] = 0
pit_pa.loc[pit_pa["Outcome"] == "Strikeout", "OutsThisPA"] = 1
pit_pa.loc[pit_pa["PitchCall"] == "InPlay", "OutsThisPA"] = pit_pa.loc[
    pit_pa["PitchCall"] == "InPlay", "OutsOnPlay"
].fillna(0)

pitcher_season = (
    pit_pa.groupby(["Pitcher", "Year"])
    .agg(
        BB=("Outcome", lambda s: (s == "Walk").sum()),
        HBP=("Outcome", lambda s: (s == "HBP").sum()),
        TotalBases=("ActualBases", "sum"),
        Outs=("OutsThisPA", "sum"),
        BIP=("IsInPlayAB", "sum"),
    )
    .reset_index()
)
park_exposure_p = (
    pit_pa[pit_pa["IsInPlayAB"]].groupby(["Pitcher", "Year"])["ParkFactor"].sum()
    .rename("ParkFactorSum").reset_index()
)
pitcher_season = pitcher_season.merge(park_exposure_p, on=["Pitcher", "Year"], how="left")
pitcher_season["ParkFactorSum"] = pitcher_season["ParkFactorSum"].fillna(0.0)
pitcher_season["IP"] = pitcher_season["Outs"] / 3
pitcher_season["ParkAdjPerIP"] = pitcher_season["ParkFactorSum"] / pitcher_season["IP"]
pitcher_season["TBIP"] = (pitcher_season["BB"] + pitcher_season["HBP"] + pitcher_season["TotalBases"]) / pitcher_season["IP"]
pitcher_season["TBIP_ParkNeutral"] = pitcher_season["TBIP"] - pitcher_season["ParkAdjPerIP"]

print("\n\n=== Vanderbilt pitchers: park-geometry adjustment (2025-2026) ===")
print("(negative ParkAdjPerIP = Hawkins' geometry made their TBIP look worse than a neutral park would)\n")
show_p = pitcher_season.sort_values(["Year", "IP"], ascending=[True, False])
print(show_p[["Pitcher", "Year", "IP", "TBIP", "ParkAdjPerIP", "TBIP_ParkNeutral"]].round(4).to_string(index=False))

hitter_season.to_csv("vandy_hitter_jops_park_adjusted.csv", index=False)
pitcher_season.to_csv("vandy_pitcher_tbip_park_adjusted.csv", index=False)
print("\nSaved: vandy_hitter_jops_park_adjusted.csv, vandy_pitcher_tbip_park_adjusted.csv")
