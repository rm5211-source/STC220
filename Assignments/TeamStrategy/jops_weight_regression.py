import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
START_DATE = "2024-01-01"
END_DATE = "2026-12-31"
MIN_PA_PER_TEAM_GAME = 20  # drop partial/garbage game logs

TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}
IS_HIT = {"Single", "Double", "Triple", "HomeRun"}


def normalize_play_result(series):
    return series.str.strip().replace(
        {
            "SIngle": "Single", "Single ": "Single",
            "Homerun": "HomeRun",
            "error": "Error", "Error ": "Error",
            "Sacrificie": "Sacrifice", "Sacrifice ": "Sacrifice",
            "sacrifice": "Sacrifice",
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
# Step 1: runs scored, by team-game (sum RunsScored over every pitch row
# charged to that BatterTeam in that GameID -- runs can be logged on
# non-terminal pitches, e.g. a runner scoring on a wild pitch/steal).
# ---------------------------------------------------------------------
runs_query = """
SELECT GameID, BatterTeam, SUM(RunsScored) AS Runs
FROM pitches
WHERE Level = 'D1' AND Date >= ? AND Date <= ?
  AND GameID IS NOT NULL AND BatterTeam IS NOT NULL
GROUP BY GameID, BatterTeam
"""
runs_df = pd.read_sql_query(runs_query, conn, params=(START_DATE, END_DATE))

# ---------------------------------------------------------------------
# Step 2: team-game OBP/SLG components, from PA-terminal rows.
# ---------------------------------------------------------------------
pa_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterTeam, PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level = 'D1' AND Date >= ? AND Date <= ?
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterTeam IS NOT NULL
"""
raw = pd.read_sql_query(pa_query, conn, params=(START_DATE, END_DATE))
conn.close()

raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
raw["KorBB"] = normalize_korbb(raw["KorBB"])

pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterTeam"]
idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
pa_df = raw.loc[idx].copy()

results = pa_df.apply(classify, axis=1, result_type="expand")
results.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
pa_df = pd.concat([pa_df, results], axis=1)
pa_df = pa_df[pa_df["Outcome"] != "Unresolved"].copy()
pa_df["IsPA_forOBP"] = pa_df["IsAB"] | pa_df["Outcome"].isin(["Walk", "HBP", "Sacrifice"])
pa_df["IsWalk"] = pa_df["Outcome"] == "Walk"
pa_df["IsHBP"] = pa_df["Outcome"] == "HBP"

team_game = (
    pa_df.groupby(["GameID", "BatterTeam"])
    .agg(
        PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
        BB=("IsWalk", "sum"), HBP=("IsHBP", "sum"),
        TotalBases=("ActualBases", "sum"),
    )
    .reset_index()
)
team_game["OBP"] = (team_game["H"] + team_game["BB"] + team_game["HBP"]) / team_game["PA"]
team_game["SLG"] = team_game["TotalBases"] / team_game["AB"]

merged = team_game.merge(runs_df, on=["GameID", "BatterTeam"], how="inner")
merged = merged[merged["PA"] >= MIN_PA_PER_TEAM_GAME].dropna(subset=["OBP", "SLG", "Runs"])

print(f"Team-game observations: {len(merged):,} (D1, {START_DATE} to {END_DATE}, "
      f"{MIN_PA_PER_TEAM_GAME}+ PA/game)")
print(f"Mean runs/game: {merged['Runs'].mean():.2f}, mean OBP: {merged['OBP'].mean():.3f}, "
      f"mean SLG: {merged['SLG'].mean():.3f}")

# ---------------------------------------------------------------------
# Step 3: multiple linear regression, Runs ~ b0 + b1*OBP + b2*SLG
# (normal equations via pinv, per Lecture06's R = Gw formulation).
# ---------------------------------------------------------------------
y = merged["Runs"].values.astype(float)
G = np.column_stack([np.ones(len(merged)), merged["OBP"].values, merged["SLG"].values])
w = np.linalg.pinv(G) @ y
b0, b1, b2 = w
pred = G @ w
ss_res = np.sum((y - pred) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2_full = 1 - ss_res / ss_tot

implied_weight = b1 / b2
print(f"\nRuns/game = {b0:.3f} + {b1:.3f}*OBP + {b2:.3f}*SLG   (R^2 = {r2_full:.4f})")
print(f"Implied OBP weight relative to SLG: {implied_weight:.3f}  "
      f"(JOPS used 3.0; literature-standard OPS uses 1.0)")

# ---------------------------------------------------------------------
# Step 4: compare R^2 of single-variable composites at a few fixed
# weights -- including the Ivy piece's "~3" and the regression-implied
# weight -- to see how much (if anything) the exact weight matters.
# ---------------------------------------------------------------------
def composite_r2(weight):
    composite = weight * merged["OBP"].values + merged["SLG"].values
    Gc = np.column_stack([np.ones(len(merged)), composite])
    wc = np.linalg.pinv(Gc) @ y
    predc = Gc @ wc
    ss_res_c = np.sum((y - predc) ** 2)
    return 1 - ss_res_c / ss_tot


for weight in [1.0, 1.7, 2.0, 2.5, 3.0, implied_weight]:
    print(f"  weight={weight:5.3f} (OBP) + SLG  ->  R^2 = {composite_r2(weight):.4f}")

print(f"\nFor reference, OBP alone: R^2 = {composite_r2(0.0):.4f} vs 1*OBP+0*SLG below")


def single_var_r2(col):
    Gc = np.column_stack([np.ones(len(merged)), merged[col].values])
    wc = np.linalg.pinv(Gc) @ y
    predc = Gc @ wc
    ss_res_c = np.sum((y - predc) ** 2)
    return 1 - ss_res_c / ss_tot


print(f"  OBP alone   -> R^2 = {single_var_r2('OBP'):.4f}")
print(f"  SLG alone   -> R^2 = {single_var_r2('SLG'):.4f}")
