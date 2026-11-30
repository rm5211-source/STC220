import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"

# ---------------------------------------------------------------------
# Step 1: cheap debut-year lookup (min year seen in D1, 2023-2026) --
# no need to re-run the full PA-reconstruction pipeline for this.
# ---------------------------------------------------------------------
conn = sqlite3.connect(DB_PATH)
debut_bat = pd.read_sql_query("""
    SELECT BatterId, MIN(CAST(substr(Date,1,4) AS INT)) AS DebutYear
    FROM pitches WHERE Level='D1' AND BatterId IS NOT NULL AND substr(Date,1,4) >= '2023'
    GROUP BY BatterId
""", conn)
debut_pit = pd.read_sql_query("""
    SELECT PitcherId, MIN(CAST(substr(Date,1,4) AS INT)) AS DebutYear
    FROM pitches WHERE Level='D1' AND PitcherId IS NOT NULL AND substr(Date,1,4) >= '2023'
    GROUP BY PitcherId
""", conn)
conn.close()

# ---------------------------------------------------------------------
# Step 2: load the already-computed league performance + base rate
# tables from earlier steps.
# ---------------------------------------------------------------------
hitters = pd.read_csv("league_hitters_shrunk.csv").rename(columns={"PA_y": "PA"})
pitchers = pd.read_csv("league_pitchers_shrunk.csv").rename(columns={"IP_y": "IP"})
hitters = hitters.dropna(subset=["ShrunkJOPS+"]).copy()
pitchers = pitchers.dropna(subset=["ShrunkTBIP-"]).copy()

hit_rates = pd.read_csv("portal_base_rates_hitters_v2.csv")
pit_rates = pd.read_csv("portal_base_rates_pitchers_v2.csv")

hit_bins = [0, 50, 150, np.inf]
hit_labels = ["bench (<50 AB)", "part-time (50-149 AB)", "everyday (150+ AB)"]
pit_bins = [0, 10, 30, np.inf]
pit_labels = ["fringe (<10 IP)", "role arm (10-29 IP)", "workhorse (30+ IP)"]

hitters = hitters.merge(debut_bat, left_on="TrackmanBatterID", right_on="BatterId", how="left")
pitchers = pitchers.merge(debut_pit, left_on="TrackmanPitcherID", right_on="PitcherId", how="left")

hitters["ExpYear"] = (2026 - hitters["DebutYear"] + 1).clip(upper=3)  # Yr4+ unobservable -> use Yr3 rate
hitters["ExpYearLabel"] = hitters["ExpYear"].map({1: "Yr1 (Fr-like)", 2: "Yr2 (So-like)", 3: "Yr3 (Jr-like)"})
hitters["UsageTier"] = pd.cut(hitters["PA"].fillna(0), bins=hit_bins, labels=hit_labels, right=False)

pitchers["ExpYear"] = (2026 - pitchers["DebutYear"] + 1).clip(upper=3)
pitchers["ExpYearLabel"] = pitchers["ExpYear"].map({1: "Yr1 (Fr-like)", 2: "Yr2 (So-like)", 3: "Yr3 (Jr-like)"})
pitchers["UsageTier"] = pd.cut(pitchers["IP"].fillna(0), bins=pit_bins, labels=pit_labels, right=False)

hit_rate_map = hit_rates.set_index(["ExpYearLabel", "UsageTier"])["Transferred"].to_dict()
pit_rate_map = pit_rates.set_index(["ExpYearLabel", "UsageTier"])["Transferred"].to_dict()

hitters["BaseRate"] = hitters.apply(
    lambda r: hit_rate_map.get((r["ExpYearLabel"], r["UsageTier"]), np.nan), axis=1
)
pitchers["BaseRate"] = pitchers.apply(
    lambda r: pit_rate_map.get((r["ExpYearLabel"], r["UsageTier"]), np.nan), axis=1
)

# ---------------------------------------------------------------------
# Step 3: Factor 2 -- positional logjam. Blocked = this player's usage
# is under half the max usage among teammates at the same roster
# position, and that max belongs to someone else.
# ---------------------------------------------------------------------
def add_logjam(df, usage_col):
    df = df.copy()
    grp = df.groupby(["Team", "RosterPosition"])[usage_col]
    df["PosMaxUsage"] = grp.transform("max")
    df["Logjam"] = (df[usage_col] < 0.5 * df["PosMaxUsage"]) & (df["PosMaxUsage"] > df[usage_col])
    return df


hitters = add_logjam(hitters, "PA")
pitchers = add_logjam(pitchers, "IP")

# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# Step 4: combine. Simple, legible, additive -- base rate plus a flat
# logjam nudge, not a black-box regression. (NIL gap was tried and
# dropped: it never triggered anywhere in the league, since NIL pay
# already tracks performance tightly in this dataset -- no signal to add.)
# ---------------------------------------------------------------------
LOGJAM_BUMP = 0.05

hitters["PortalProb"] = hitters["BaseRate"] + hitters["Logjam"] * LOGJAM_BUMP
pitchers["PortalProb"] = pitchers["BaseRate"] + pitchers["Logjam"] * LOGJAM_BUMP

hitters = hitters.dropna(subset=["PortalProb"]).sort_values("PortalProb", ascending=False)
pitchers = pitchers.dropna(subset=["PortalProb"]).sort_values("PortalProb", ascending=False)

pd.set_option("display.width", 160)
print("=== Top 15 hitters, league-wide, by predicted portal-entry probability ===")
print(hitters[["NCAAName", "Team", "RosterPosition", "PA", "ShrunkJOPS+", "NIL", "Logjam", "PortalProb"]]
      .head(15).round(3).to_string(index=False))

print("\n=== Top 15 pitchers, league-wide, by predicted portal-entry probability ===")
print(pitchers[["NCAAName", "Team", "RosterPosition", "IP", "ShrunkTBIP-", "NIL", "Logjam", "PortalProb"]]
      .head(15).round(3).to_string(index=False))

hitters.to_csv("portal_probability_hitters.csv", index=False)
pitchers.to_csv("portal_probability_pitchers.csv", index=False)
print("\nSaved: portal_probability_hitters.csv, portal_probability_pitchers.csv")
