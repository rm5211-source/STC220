import sqlite3

import numpy as np
import openpyxl
import pandas as pd

DB_PATH = "../../../Data/TM.sqlite"
XLSX_PATH = "../../../FictionalSEC2026_updated.xlsx"

TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}

# --- Hitter RAR constants (reverse-engineered + verified exactly against
# pool_hitters_rar_shrunk.csv) ---
RPO = 0.6605059136128565   # runs per OBP point per PA
RPS = 0.27820729175487235  # runs per SLG point per AB
REPL_OBP, REPL_SLG = 0.4296875, 0.5495495495495498
MEAN_OBP, MEAN_SLG = 0.3777, 0.4515
K_HIT = 277.0

# --- Pitcher RAR constants (reverse-engineered + verified exactly against
# pool_pitchers_rar_shrunk.csv) ---
RPT = 0.395979             # runs per TBIP point per IP
REPL_TBIP = 2.778
MEAN_TBIP = 2.337951
K_PIT = 164.0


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

pool_2026 = sheet_to_df("Pool_2026")
print(f"Pool_2026: {len(pool_2026)} players")

conn = sqlite3.connect(DB_PATH)

# ---------------------------------------------------------------------
# Hitters: raw 2026 OBP/SLG for everyone in Pool_2026 with a BatterID.
# ---------------------------------------------------------------------
batter_ids = tuple(int(x) for x in pool_2026["TrackmanBatterID"].dropna().unique())
pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
q = f"""
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level='D1' AND substr(Date,1,4)='2026' AND BatterId IN ({",".join("?"*len(batter_ids))})
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
"""
raw = pd.read_sql_query(q, conn, params=batter_ids)
raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
raw["KorBB"] = normalize_korbb(raw["KorBB"])
idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
pa_df = raw.loc[idx].copy()
res = pa_df.apply(classify, axis=1, result_type="expand")
res.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
pa_df = pd.concat([pa_df, res], axis=1)
pa_df = pa_df[pa_df["Outcome"] != "Unresolved"].copy()
pa_df["IsPA_forOBP"] = pa_df["IsAB"] | pa_df["Outcome"].isin(["Walk", "HBP", "Sacrifice"])

bat_season = (
    pa_df.groupby("BatterId")
    .agg(PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
         BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"))
    .reset_index()
)
bat_season["OBP"] = (bat_season["H"] + bat_season["BB"] + bat_season["HBP"]) / bat_season["PA"]
bat_season["SLG"] = bat_season["TotalBases"] / bat_season["AB"]
print(f"Hitters with 2026 D1 PA: {len(bat_season)}")

# ---------------------------------------------------------------------
# Pitchers: raw 2026 TBIP for everyone in Pool_2026 with a PitcherID.
# ---------------------------------------------------------------------
pitcher_ids = tuple(int(x) for x in pool_2026["TrackmanPitcherID"].dropna().unique())
pa_keys_p = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
qp = f"""
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       PitcherId, PitchCall, PlayResult, KorBB, OutsOnPlay, Date
FROM pitches
WHERE Level='D1' AND substr(Date,1,4)='2026' AND PitcherId IN ({",".join("?"*len(pitcher_ids))})
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
"""
praw = pd.read_sql_query(qp, conn, params=pitcher_ids)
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
print(f"Pitchers with 2026 D1 IP: {len(pit_season)}")

# ---------------------------------------------------------------------
# Compute RAR_shrunk + SE for hitters (PA>=30) and pitchers (IP>=10),
# same floors as the rest of this project's pool work.
# ---------------------------------------------------------------------
hit_pool = pool_2026[(pool_2026["RosterPosition"] != "P") & (pool_2026["TrackmanBatterID"].notna())].copy()
hit_pool["TrackmanBatterID"] = hit_pool["TrackmanBatterID"].astype(int)
hit_pool = hit_pool.drop(columns=["PA", "IP"]).merge(bat_season, left_on="TrackmanBatterID", right_on="BatterId", how="inner")
hit_pool = hit_pool[hit_pool["PA"] >= 30].copy()

w_pa = hit_pool["PA"] / (hit_pool["PA"] + K_HIT)
w_ab = hit_pool["AB"] / (hit_pool["AB"] + K_HIT)
hit_pool["ShrunkOBP"] = w_pa * hit_pool["OBP"] + (1 - w_pa) * MEAN_OBP
hit_pool["ShrunkSLG"] = w_ab * hit_pool["SLG"] + (1 - w_ab) * MEAN_SLG
hit_pool["RAR"] = RPO * (hit_pool["OBP"] - REPL_OBP) * hit_pool["PA"] + RPS * (hit_pool["SLG"] - REPL_SLG) * hit_pool["AB"]
hit_pool["RAR_shrunk"] = RPO * (hit_pool["ShrunkOBP"] - REPL_OBP) * hit_pool["PA"] + RPS * (hit_pool["ShrunkSLG"] - REPL_SLG) * hit_pool["AB"]
hit_pool["SE_OBPterm"] = RPO * w_pa * np.sqrt(hit_pool["OBP"].clip(0, 1) * (1 - hit_pool["OBP"].clip(0, 1)) * hit_pool["PA"])
hit_pool["SE_SLGterm"] = RPS * w_ab * np.sqrt(hit_pool["SLG"].clip(0, 4) * hit_pool["AB"])
hit_pool["SE_RAR"] = np.sqrt(hit_pool["SE_OBPterm"]**2 + hit_pool["SE_SLGterm"]**2)

pit_pool = pool_2026[(pool_2026["RosterPosition"] == "P") & (pool_2026["TrackmanPitcherID"].notna())].copy()
pit_pool["TrackmanPitcherID"] = pit_pool["TrackmanPitcherID"].astype(int)
pit_pool = pit_pool.drop(columns=["PA", "IP"]).merge(pit_season, left_on="TrackmanPitcherID", right_on="PitcherId", how="inner")
pit_pool = pit_pool[pit_pool["IP"] >= 10].copy()

w_ip = pit_pool["IP"] / (pit_pool["IP"] + K_PIT)
pit_pool["ShrunkTBIP"] = w_ip * pit_pool["TBIP"] + (1 - w_ip) * MEAN_TBIP
pit_pool["RAR"] = RPT * (REPL_TBIP - pit_pool["TBIP"]) * pit_pool["IP"]
pit_pool["RAR_shrunk"] = RPT * (REPL_TBIP - pit_pool["ShrunkTBIP"]) * pit_pool["IP"]
pit_pool["SE_RAR"] = RPT * w_ip * np.sqrt(pit_pool["TBIP"].clip(0, 10) * pit_pool["IP"])

pd.set_option("display.width", 160)
print(f"\n=== New Pool_2026 hitters with RAR ({len(hit_pool)}) ===")
print(hit_pool[["NCAAName", "Team", "PA", "NIL", "RAR", "RAR_shrunk", "SE_RAR", "Entry"]]
      .sort_values("RAR_shrunk", ascending=False).head(10).round(2).to_string(index=False))
print(f"\n=== New Pool_2026 pitchers with RAR ({len(pit_pool)}) ===")
print(pit_pool[["NCAAName", "Team", "IP", "NIL", "RAR", "RAR_shrunk", "SE_RAR", "Entry"]]
      .sort_values("RAR_shrunk", ascending=False).head(10).round(2).to_string(index=False))

hit_pool.to_csv("pool_2026_hitters_rar.csv", index=False)
pit_pool.to_csv("pool_2026_pitchers_rar.csv", index=False)
print("\nSaved: pool_2026_hitters_rar.csv, pool_2026_pitchers_rar.csv")
