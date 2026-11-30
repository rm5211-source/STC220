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
# Step 1: pull Pool_2026 (real portal + cut pool, 208 players) and the
# current real Vanderbilt roster (18 players, post-cuts/portal) straight
# from the professor's updated workbook.
# ---------------------------------------------------------------------
wb = openpyxl.load_workbook(XLSX_PATH, read_only=True, data_only=True)

def sheet_to_df(name):
    ws = wb[name]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])

pool_2026 = sheet_to_df("Pool_2026")
vandy_roster = sheet_to_df("Vanderbilt")
vandy_roster = vandy_roster[vandy_roster["TrackmanName"].notna()].copy()  # drop TOTAL row

print(f"Pool_2026: {len(pool_2026)} players ({pool_2026['Entry'].value_counts().to_dict()})")
print(f"Vanderbilt real roster: {len(vandy_roster)} players")

# ---------------------------------------------------------------------
# Step 2: D1 2026 qualified-hitter / qualified-pitcher population means,
# same methodology (and same k=277/164 shrinkage constants) as the
# original pool_full_board.py -- just restricted to 2026 since both
# Pool_2026 and the post-portal Vanderbilt roster are single-season.
# ---------------------------------------------------------------------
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
idx = d1_raw.groupby(pa_keys)["PitchofPA"].idxmax()
d1_pa = d1_raw.loc[idx].copy()
res = d1_pa.apply(classify, axis=1, result_type="expand")
res.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
d1_pa = pd.concat([d1_pa, res], axis=1)
d1_pa = d1_pa[d1_pa["Outcome"] != "Unresolved"].copy()
d1_pa["IsPA_forOBP"] = d1_pa["IsAB"] | d1_pa["Outcome"].isin(["Walk", "HBP", "Sacrifice"])

d1_bat_season = (
    d1_pa.groupby("BatterId")
    .agg(PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
         BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"))
    .reset_index()
)
d1_bat_season["OBP"] = (d1_bat_season["H"] + d1_bat_season["BB"] + d1_bat_season["HBP"]) / d1_bat_season["PA"]
d1_bat_season["SLG"] = d1_bat_season["TotalBases"] / d1_bat_season["AB"]
d1_bat_season["JOPS"] = 3 * d1_bat_season["OBP"] + d1_bat_season["SLG"]
D1_MEAN_JOPS_2026 = d1_bat_season[d1_bat_season["AB"] >= 100]["JOPS"].mean()
print("D1 2026 qualified (100+ AB) mean JOPS:", round(D1_MEAN_JOPS_2026, 3))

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
    d1_ppa.groupby("PitcherId")
    .agg(BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
d1_pit_season["IP"] = d1_pit_season["Outs"] / 3
d1_pit_season["TBIP"] = (d1_pit_season["BB"] + d1_pit_season["HBP"] + d1_pit_season["TotalBases"]) / d1_pit_season["IP"]
D1_MEAN_TBIP_2026 = d1_pit_season[d1_pit_season["IP"] >= 20]["TBIP"].mean()
print("D1 2026 qualified (20+ IP) mean TBIP:", round(D1_MEAN_TBIP_2026, 3))


def build_hitter_board(df, pa_floor=30):
    hp = df[(df["RosterPosition"] != "P") & (df["PA"].fillna(0) >= pa_floor) & (df["TrackmanBatterID"].notna())].copy()
    bat_lookup = d1_bat_season.set_index("BatterId")[["AB", "OBP", "SLG", "JOPS"]]
    hp = hp.join(bat_lookup, on="TrackmanBatterID")
    hp["JOPS+"] = 100 * hp["JOPS"] / D1_MEAN_JOPS_2026
    hp["ShrunkJOPS"] = (hp["AB"] * hp["JOPS"] + K_HIT * D1_MEAN_JOPS_2026) / (hp["AB"] + K_HIT)
    hp["ShrunkJOPS+"] = 100 * hp["ShrunkJOPS"] / D1_MEAN_JOPS_2026
    return hp.dropna(subset=["ShrunkJOPS+"]).sort_values("ShrunkJOPS+", ascending=False)


def build_pitcher_board(df, ip_floor=10):
    pp = df[(df["RosterPosition"] == "P") & (df["IP"].fillna(0) >= ip_floor) & (df["TrackmanPitcherID"].notna())].copy()
    pit_lookup = d1_pit_season.set_index("PitcherId")[["IP", "TBIP"]].rename(columns={"IP": "IP_check"})
    pp = pp.join(pit_lookup, on="TrackmanPitcherID")
    pp["TBIP-"] = 100 * pp["TBIP"] / D1_MEAN_TBIP_2026
    pp["ShrunkTBIP"] = (pp["IP"] * pp["TBIP"] + K_PIT * D1_MEAN_TBIP_2026) / (pp["IP"] + K_PIT)
    pp["ShrunkTBIP-"] = 100 * pp["ShrunkTBIP"] / D1_MEAN_TBIP_2026
    return pp.dropna(subset=["ShrunkTBIP-"]).sort_values("ShrunkTBIP-")


# ---------------------------------------------------------------------
# Step 3: real draft pool (Pool_2026) boards.
# ---------------------------------------------------------------------
pool_hit = build_hitter_board(pool_2026)
pool_pit = build_pitcher_board(pool_2026)

pd.set_option("display.width", 160)
print(f"\n=== Top 15 hitters, REAL 2026 pool ({len(pool_hit)} qualify), by ShrunkJOPS+ ===")
print(pool_hit[["NCAAName", "Team", "RosterPosition", "PositionsPlayed", "PA", "NIL", "JOPS+", "ShrunkJOPS+", "Entry"]]
      .head(15).round(1).to_string(index=False))

print(f"\n=== Top 15 pitchers, REAL 2026 pool ({len(pool_pit)} qualify), by ShrunkTBIP- ===")
print(pool_pit[["NCAAName", "Team", "PositionsPlayed", "IP", "NIL", "TBIP-", "ShrunkTBIP-", "Entry"]]
      .head(15).round(1).to_string(index=False))

pool_hit.to_csv("pool_2026_hitters_board.csv", index=False)
pool_pit.to_csv("pool_2026_pitchers_board.csv", index=False)

# ---------------------------------------------------------------------
# Step 4: current real Vanderbilt roster (18 players), same methodology,
# for an apples-to-apples "what do we actually have" comparison and to
# feed the live dashboard roster update.
# ---------------------------------------------------------------------
van_hit = build_hitter_board(vandy_roster, pa_floor=0)
van_pit = build_pitcher_board(vandy_roster, ip_floor=0)

print(f"\n=== Current real Vanderbilt hitters ({len(van_hit)}), by ShrunkJOPS+ ===")
print(van_hit[["NCAAName", "RosterPosition", "PositionsPlayed", "PA", "NIL", "JOPS+", "ShrunkJOPS+"]]
      .round(1).to_string(index=False))
print(f"\n=== Current real Vanderbilt pitchers ({len(van_pit)}), by ShrunkTBIP- ===")
print(van_pit[["NCAAName", "PositionsPlayed", "IP", "NIL", "TBIP-", "ShrunkTBIP-"]]
      .round(1).to_string(index=False))

van_hit.to_csv("vandy_2026_real_hitters_board.csv", index=False)
van_pit.to_csv("vandy_2026_real_pitchers_board.csv", index=False)
print("\nSaved: pool_2026_hitters_board.csv, pool_2026_pitchers_board.csv, "
      "vandy_2026_real_hitters_board.csv, vandy_2026_real_pitchers_board.csv")
