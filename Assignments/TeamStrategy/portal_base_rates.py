import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
YEARS = ["2022", "2023", "2024", "2025", "2026"]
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

# ---------------------------------------------------------------------
# Step 1: hitter (BatterId, Year) -> Team + AB, 2022-2026.
# ---------------------------------------------------------------------
pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
bat_query = f"""
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, BatterTeam, PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ({",".join("?"*len(YEARS))})
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterId IS NOT NULL
"""
raw = pd.read_sql_query(bat_query, conn, params=YEARS)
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

# Most-common team that year, in case of mid-season team-code artifacts.
bat_team_year = (
    pa.groupby(["BatterId", "Year"])
    .agg(Team=("BatterTeam", lambda s: s.mode().iat[0]), AB=("IsAB", "sum"))
    .reset_index()
)
print(f"Hitter player-seasons: {len(bat_team_year):,}")

# ---------------------------------------------------------------------
# Step 2: pitcher (PitcherId, Year) -> Team + IP, 2022-2026.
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

pit_team_year = (
    ppa.groupby(["PitcherId", "Year"])
    .agg(Team=("PitcherTeam", lambda s: s.mode().iat[0]), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
pit_team_year["IP"] = pit_team_year["Outs"] / 3
print(f"Pitcher player-seasons: {len(pit_team_year):,}")


def build_base_rate_table(team_year_df, id_col, usage_col, usage_bins, usage_labels):
    df = team_year_df.copy()
    df["Year"] = df["Year"].astype(int)
    debut = df.groupby(id_col)["Year"].min().rename("DebutYear")
    df = df.join(debut, on=id_col)
    df["ExpYear"] = (df["Year"] - df["DebutYear"] + 1).clip(upper=4)
    df["ExpYearLabel"] = df["ExpYear"].map({1: "Yr1 (Fr-like)", 2: "Yr2 (So-like)",
                                             3: "Yr3 (Jr-like)", 4: "Yr4+ (Sr-like)"})
    df["UsageTier"] = pd.cut(df[usage_col], bins=usage_bins, labels=usage_labels, right=False)

    lookup = df.set_index([id_col, "Year"])["Team"]
    rows = []
    for (pid, year), team in lookup.items():
        if year == df["Year"].max():
            continue  # no next year to check
        next_team = lookup.get((pid, year + 1))
        if next_team is None:
            left = True  # not found anywhere in D1 next year
        else:
            left = next_team != team
        rows.append((pid, year, left))
    outcomes = pd.DataFrame(rows, columns=[id_col, "Year", "Left"])

    merged = df.merge(outcomes, on=[id_col, "Year"])
    table = (
        merged.groupby(["ExpYearLabel", "UsageTier"], observed=True)["Left"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "LeftRate", "count": "N"})
    )
    return table


hit_bins = [0, 50, 150, np.inf]
hit_labels = ["bench (<50 AB)", "part-time (50-149 AB)", "everyday (150+ AB)"]
hit_table = build_base_rate_table(bat_team_year, "BatterId", "AB", hit_bins, hit_labels)

pit_bins = [0, 10, 30, np.inf]
pit_labels = ["fringe (<10 IP)", "role arm (10-29 IP)", "workhorse (30+ IP)"]
pit_table = build_base_rate_table(pit_team_year, "PitcherId", "IP", pit_bins, pit_labels)

print("\n=== Hitter base rate of leaving current team next year ===")
print((hit_table["LeftRate"] * 100).round(1).astype(str).add("%  (n=").add(hit_table["N"].astype(str)).add(")")
      .unstack(0).to_string())

print("\n=== Pitcher base rate of leaving current team next year ===")
print((pit_table["LeftRate"] * 100).round(1).astype(str).add("%  (n=").add(pit_table["N"].astype(str)).add(")")
      .unstack(0).to_string())

hit_table.to_csv("portal_base_rates_hitters.csv")
pit_table.to_csv("portal_base_rates_pitchers.csv")
print("\nSaved: portal_base_rates_hitters.csv, portal_base_rates_pitchers.csv")
