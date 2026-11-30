import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../../Data/TM.sqlite"
TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}
YEARS = ["2025", "2026"]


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
# Step 1: player-season pitching lines (BB, HBP, TotalBases, IP, Team),
# 2025-2026 D1.
# ---------------------------------------------------------------------
pa_keys_p = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
pit_query = f"""
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       PitcherId, PitcherTeam, PitchCall, PlayResult, KorBB, OutsOnPlay, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ({",".join("?"*len(YEARS))})
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND PitcherId IS NOT NULL
"""
praw = pd.read_sql_query(pit_query, conn, params=YEARS)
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
    ppa.groupby(["PitcherId", "PitcherTeam", "Year"])
    .agg(BB=("Outcome", lambda s: (s == "Walk").sum()), HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("ActualBases", "sum"), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
pit_season["IP"] = pit_season["Outs"] / 3
pit_season["TBIP"] = (pit_season["BB"] + pit_season["HBP"] + pit_season["TotalBases"]) / pit_season["IP"]
print(f"Pitcher-seasons: {len(pit_season):,}")

# ---------------------------------------------------------------------
# Step 2: team-season runs ALLOWED per game (from the batting team's
# perspective, attributed back to the pitching team) + team-season TBIP,
# to regress a real runs-per-TBIP-point conversion (not assumed).
# ---------------------------------------------------------------------
runs_query = f"""
SELECT GameID, PitcherTeam, SUM(RunsScored) AS RunsAllowed, substr(Date,1,4) as Year
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ({",".join("?"*len(YEARS))})
  AND GameID IS NOT NULL AND PitcherTeam IS NOT NULL
GROUP BY GameID, PitcherTeam, Year
"""
runs_allowed = pd.read_sql_query(runs_query, conn, params=YEARS)
conn.close()

games_played = runs_allowed.groupby(["PitcherTeam", "Year"])["GameID"].nunique().rename("Games")
runs_team_season = runs_allowed.groupby(["PitcherTeam", "Year"])["RunsAllowed"].sum().reset_index()
runs_team_season = runs_team_season.merge(games_played, on=["PitcherTeam", "Year"])
runs_team_season["RunsAllowedPerGame"] = runs_team_season["RunsAllowed"] / runs_team_season["Games"]

team_pit_season = (
    pit_season.groupby(["PitcherTeam", "Year"])
    .agg(BB=("BB", "sum"), HBP=("HBP", "sum"), TotalBases=("TotalBases", "sum"), IP=("IP", "sum"))
    .reset_index()
)
team_pit_season["TBIP"] = (team_pit_season["BB"] + team_pit_season["HBP"] + team_pit_season["TotalBases"]) / team_pit_season["IP"]

merged = team_pit_season.merge(runs_team_season, on=["PitcherTeam", "Year"])
merged = merged[merged["Games"] >= 15]

y = merged["RunsAllowedPerGame"].values.astype(float)
G = np.column_stack([np.ones(len(merged)), merged["TBIP"].values])
w = np.linalg.pinv(G) @ y
pred = G @ w
r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
RUNS_PER_TBIP_PT, INTERCEPT = w[1], w[0]
print(f"\nTeam-season regression: RunsAllowed/game = {INTERCEPT:.3f} + {RUNS_PER_TBIP_PT:.3f} * TBIP  (R^2={r2:.3f}, n={len(merged)})")
print(f"-> Each 1.0 point of TBIP = {RUNS_PER_TBIP_PT:.3f} runs allowed per game")
# Convert to a per-IP runs value: a pitcher's TBIP gap translates to runs
# allowed over a FULL TEAM's game (~9 IP of pitching by one team). So the
# per-out runs value is RUNS_PER_TBIP_PT / 9 per inning pitched (approx,
# since team TBIP's IP denominator sums the whole staff's innings/game).
RUNS_PER_TBIP_PT_PER_IP = RUNS_PER_TBIP_PT / 9.0
print(f"-> Per IP: {RUNS_PER_TBIP_PT_PER_IP:.4f} runs per TBIP-point per inning pitched")

# ---------------------------------------------------------------------
# Step 3: replacement level = Nth percentile of TBIP among pitchers with
# a meaningful workload, IP-weighted. Try a few thresholds.
# ---------------------------------------------------------------------
qualified = pit_season[pit_season["IP"] >= 10].copy()


def replacement_level(pctile):
    # IP-weighted percentile: repeat each pitcher's TBIP proportional to IP
    reps = np.repeat(qualified["TBIP"].values, np.round(qualified["IP"].values).astype(int))
    return np.percentile(reps, pctile)


for pct in [60, 70, 75, 80, 85, 90]:
    print(f"  {pct}th percentile (IP-weighted) replacement TBIP: {replacement_level(pct):.3f}")

pit_season.to_csv("pitcher_season_raw.csv", index=False)
print("\nSaved: pitcher_season_raw.csv")
print(f"RUNS_PER_TBIP_PT_PER_IP = {RUNS_PER_TBIP_PT_PER_IP:.6f}")
