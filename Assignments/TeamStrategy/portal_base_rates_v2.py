import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
YEARS = ["2023", "2024", "2025", "2026"]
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
# Step 1: D1 hitter/pitcher (id, Year) -> Team + usage, 2023-2026
# (same as v1 -- re-derive since v1 didn't persist the per-player table).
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

bat_team_year = (
    pa.groupby(["BatterId", "Year"])
    .agg(Team=("BatterTeam", lambda s: s.mode().iat[0]), AB=("IsAB", "sum"))
    .reset_index()
)
print(f"Hitter player-seasons (D1): {len(bat_team_year):,}")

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

pit_team_year = (
    ppa.groupby(["PitcherId", "Year"])
    .agg(Team=("PitcherTeam", lambda s: s.mode().iat[0]), Outs=("OutsThisPA", "sum"))
    .reset_index()
)
pit_team_year["IP"] = pit_team_year["Outs"] / 3
print(f"Pitcher player-seasons (D1): {len(pit_team_year):,}")

# ---------------------------------------------------------------------
# Step 2: ALL-LEVEL presence lookup (D1/D2/D3/JUCO/NAIA/etc) -- cheap
# distinct-combo query, used only to check "did they resurface anywhere
# next year," so a vanished player (likely draft/graduation/quit) can
# be told apart from a genuine transfer (reappears on a different team).
# ---------------------------------------------------------------------
presence_bat_q = f"""
SELECT DISTINCT BatterId, BatterTeam, substr(Date,1,4) as Year
FROM pitches WHERE BatterId IS NOT NULL AND substr(Date,1,4) IN ({",".join("?"*len(YEARS))})
"""
pres_bat = pd.read_sql_query(presence_bat_q, conn, params=YEARS)
bat_teams_by_year = pres_bat.groupby(["BatterId", "Year"])["BatterTeam"].apply(set).to_dict()

presence_pit_q = f"""
SELECT DISTINCT PitcherId, PitcherTeam, substr(Date,1,4) as Year
FROM pitches WHERE PitcherId IS NOT NULL AND substr(Date,1,4) IN ({",".join("?"*len(YEARS))})
"""
pres_pit = pd.read_sql_query(presence_pit_q, conn, params=YEARS)
pit_teams_by_year = pres_pit.groupby(["PitcherId", "Year"])["PitcherTeam"].apply(set).to_dict()

conn.close()


def build_base_rate_table(team_year_df, id_col, usage_col, usage_bins, usage_labels, presence_lookup):
    df = team_year_df.copy()
    df["Year"] = df["Year"].astype(int)
    debut = df.groupby(id_col)["Year"].min().rename("DebutYear")
    df = df.join(debut, on=id_col)
    df["ExpYear"] = (df["Year"] - df["DebutYear"] + 1).clip(upper=4)
    df["ExpYearLabel"] = df["ExpYear"].map({1: "Yr1 (Fr-like)", 2: "Yr2 (So-like)",
                                             3: "Yr3 (Jr-like)", 4: "Yr4+ (Sr-like)"})
    df["UsageTier"] = pd.cut(df[usage_col], bins=usage_bins, labels=usage_labels, right=False)

    max_year = df["Year"].max()
    rows = []
    for pid, year, team in zip(df[id_col], df["Year"], df["Team"]):
        if year == max_year:
            continue
        next_year_str = str(year + 1)
        next_teams = presence_lookup.get((pid, next_year_str))
        if next_teams is None:
            outcome = "Departed"   # not found anywhere next year (draft/grad/quit/unknown)
        elif team in next_teams:
            outcome = "Stayed"
        else:
            outcome = "Transferred"  # resurfaced, but on a different team -- a real move
        rows.append((pid, year, outcome))
    outcomes = pd.DataFrame(rows, columns=[id_col, "Year", "Outcome"])

    merged = df.merge(outcomes, on=[id_col, "Year"])
    table = (
        merged.groupby(["ExpYearLabel", "UsageTier"], observed=True)["Outcome"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
    )
    counts = merged.groupby(["ExpYearLabel", "UsageTier"], observed=True).size().rename("N")
    table = table.join(counts)
    return table


hit_bins = [0, 50, 150, np.inf]
hit_labels = ["bench (<50 AB)", "part-time (50-149 AB)", "everyday (150+ AB)"]
hit_table = build_base_rate_table(bat_team_year, "BatterId", "AB", hit_bins, hit_labels, bat_teams_by_year)

pit_bins = [0, 10, 30, np.inf]
pit_labels = ["fringe (<10 IP)", "role arm (10-29 IP)", "workhorse (30+ IP)"]
pit_table = build_base_rate_table(pit_team_year, "PitcherId", "IP", pit_bins, pit_labels, pit_teams_by_year)

pd.set_option("display.width", 160)
print("\n=== Hitters: Stayed / Transferred (portal) / Departed (draft-grad-etc) ===")
print((hit_table[["Stayed", "Transferred", "Departed", "N"]] * [100, 100, 100, 1]).round(1).to_string())

print("\n=== Pitchers: Stayed / Transferred (portal) / Departed (draft-grad-etc) ===")
print((pit_table[["Stayed", "Transferred", "Departed", "N"]] * [100, 100, 100, 1]).round(1).to_string())

hit_table.to_csv("portal_base_rates_hitters_v2.csv")
pit_table.to_csv("portal_base_rates_pitchers_v2.csv")
print("\nSaved: portal_base_rates_hitters_v2.csv, portal_base_rates_pitchers_v2.csv")
