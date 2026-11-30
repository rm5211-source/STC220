"""
Rebuild hitter RAR using REAL empirical linear weights (derived in
linear_weights_model.py from our own RE24 run-expectancy matrix), replacing
the old OBP/SLG-coefficient formula -- which was functionally an OPS-style
metric Adam flagged as overrating extreme-SLG players like Condon (SLG
treats a HR as exactly 4x a single; our real data says it's ~2.56x).

Rebuilds the ENTIRE hitter population (current rosters on all 16 teams +
Pool_2024_25 + Pool_2026), matching the same scope as pool_combined_full_board.py,
and overwrites draft_board_hitters_data.json's rar/se/sharpe/zRar/zSharpe
fields in place (name/team/role/nil/etc. untouched).
"""
import json

import numpy as np
import openpyxl
import pandas as pd
import sqlite3

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
DB_PATH = "../../../Data/TM.sqlite"
XLSX_PATH = "../../../FictionalSEC2026_updated.xlsx"
K_HIT = 277.0  # reused: this fix is about event weighting, not shrinkage methodology
REPL_PCTILE = 20  # PA-weighted percentile, same convention as the pitcher-side replacement level
PA_FLOOR = 30

lwc = json.load(open(SCRATCH + "hitter_lw_constants.json"))
WEIGHTS = lwc["weights"]
print("Linear weights in use:", {k: round(v, 4) for k, v in WEIGHTS.items()})


def normalize_play_result(series):
    return series.str.strip().replace(
        {"SIngle": "Single", "Single ": "Single", "Homerun": "HomeRun",
         "error": "Error", "Error ": "Error", "Sacrificie": "Sacrifice",
         "Sacrifice ": "Sacrifice", "Out ": "Out", "OUt": "Out"})


def normalize_pitch_call(series):
    return series.str.strip().replace({"Inplay": "InPlay", "inPlay": "InPlay"})


def normalize_korbb(series):
    return series.str.strip().replace({"walk": "Walk", "StrikeOut": "Strikeout"})


TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}


def classify(row):
    if row["KorBB"] == "Strikeout":
        return "Strikeout"
    if row["KorBB"] == "Walk":
        return "Walk"
    if row["PitchCall"] == "HitByPitch":
        return "HBP"
    if row["PitchCall"] == "InPlay":
        pr = row["PlayResult"]
        if pr == "Sacrifice":
            return "Sacrifice"
        if pr in TOTAL_BASES:
            return pr
        if pr in ("Out", "Error", "FieldersChoice"):
            return "Out"
        return "Unresolved"
    return "Unresolved"


# ---------------------------------------------------------------------
# Full D1 batted-ball/PA population, 2024-2026 (same window used
# throughout this project), to get the league mean rate + replacement
# level for the new metric.
# ---------------------------------------------------------------------
conn = sqlite3.connect(DB_PATH)
pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
q = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, PitchCall, PlayResult, KorBB, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2024','2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterId IS NOT NULL
"""
raw = pd.read_sql_query(q, conn)
raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
raw["KorBB"] = normalize_korbb(raw["KorBB"])
raw["Year"] = raw["Date"].str[:4]
idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
pa_df = raw.loc[idx].copy()
pa_df["Outcome"] = pa_df.apply(classify, axis=1)
pa_df = pa_df[pa_df["Outcome"] != "Unresolved"].copy()
pa_df["run_value"] = pa_df["Outcome"].map(WEIGHTS)
print(f"{len(pa_df):,} D1 PAs classified, 2024-2026")

bat_season = (
    pa_df.groupby(["BatterId", "Year"])
    .agg(PA=("Outcome", "size"), RunValue=("run_value", "sum"))
    .reset_index()
)
bat_season["RunsPerPA"] = bat_season["RunValue"] / bat_season["PA"]

qualified = bat_season[bat_season["PA"] >= 100].copy()
MEAN_RATE = (qualified["RunValue"].sum()) / (qualified["PA"].sum())
reps = np.repeat(qualified["RunsPerPA"].values, qualified["PA"].values.astype(int))
REPL_RATE = np.percentile(reps, REPL_PCTILE)
print(f"League mean RunsPerPA (qualified, PA>=100): {MEAN_RATE:.4f}")
print(f"Replacement level ({REPL_PCTILE}th PA-weighted percentile): {REPL_RATE:.4f}")

SIGMA = lwc["sigma"]

# ---------------------------------------------------------------------
# Now rebuild RAR for every hitter currently in draft_board_hitters_data.json
# -- same identities, same NIL/team/role, just new RAR/SE/Sharpe/z-scores.
# ---------------------------------------------------------------------
hit = json.load(open("draft_board_hitters_data.json"))
print(f"\n{len(hit)} hitters in draft_board_hitters_data.json to recompute")

# bat_season is keyed by (BatterId:int, Year:str) -- need a batter's Trackman
# ID.  All2026 / Pool sheets give TrackmanBatterID keyed by name; draft_board_
# hitters_data.json's "id" field IS the TrackmanBatterID (numeric string) for
# "pool" players and a name string for a few "current" edge cases historically
# -- check both.
wb = openpyxl.load_workbook(XLSX_PATH, read_only=True, data_only=True)


def sheet_to_df(name):
    ws = wb[name]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


all2026 = sheet_to_df("All2026")
pool_old = sheet_to_df("Pool_2024_25")
pool_new = sheet_to_df("Pool_2026")
id_to_season = {}  # TrackmanBatterID(int) -> (Year,) list of candidate years to try
for sheet, df_ in [("current", all2026), ("old", pool_old), ("new", pool_new)]:
    for _, r in df_.iterrows():
        bid = r.get("TrackmanBatterID")
        season = r.get("Season")
        if pd.isna(bid):
            continue
        id_to_season.setdefault(int(bid), set())
        if season is not None and not pd.isna(season):
            id_to_season[int(bid)].add(str(season))

bat_lookup = bat_season.set_index(["BatterId", "Year"])[["PA", "RunValue", "RunsPerPA"]]

n_matched, n_unmatched = 0, 0
for p in hit:
    try:
        bid = int(p["id"])
    except (ValueError, TypeError):
        n_unmatched += 1
        continue
    years_to_try = id_to_season.get(bid, set()) | {"2026", "2025", "2024"}
    row = None
    for y in years_to_try:
        if (bid, y) in bat_lookup.index:
            row = bat_lookup.loc[(bid, y)]
            break
    if row is None:
        n_unmatched += 1
        continue
    PA, RunValue, RunsPerPA = row["PA"], row["RunValue"], row["RunsPerPA"]
    if PA < PA_FLOOR:
        n_unmatched += 1
        continue
    w = PA / (PA + K_HIT)
    shrunk_rate = w * RunsPerPA + (1 - w) * MEAN_RATE
    rar_shrunk = (shrunk_rate - REPL_RATE) * PA
    se_rar = np.sqrt(w) * SIGMA * np.sqrt(PA)
    p["rar"] = round(float(rar_shrunk), 3)
    p["se"] = round(float(se_rar), 3)
    p["sharpe"] = round(float(rar_shrunk / max(se_rar, 0.01)), 2)
    p["pa"] = int(PA)
    n_matched += 1

print(f"\nMatched & recomputed: {n_matched}, left unchanged (no 2024-26 PA match): {n_unmatched}")

# z-scores recomputed over the full (now-updated) population, same as every
# other domain rebuild in this project.
rars = np.array([p["rar"] for p in hit])
sharpes = np.array([p["sharpe"] for p in hit])
mr, sr = rars.mean(), rars.std()
ms, ss = sharpes.mean(), sharpes.std()
for p in hit:
    p["zRar"] = round((p["rar"] - mr) / sr, 4) if sr > 0 else 0.0
    p["zSharpe"] = round((p["sharpe"] - ms) / ss, 4) if ss > 0 else 0.0

pd.set_option("display.width", 160)
hit_sorted = sorted(hit, key=lambda p: -p["rar"])
print("\n=== New top 15 hitters by linear-weights RAR ===")
for p in hit_sorted[:15]:
    print(f"  {p['name']:22s} team={p.get('team',''):18s} pa={p.get('pa','?'):>4}  rar={p['rar']:7.2f}  sharpe={p['sharpe']:6.2f}")

json.dump(hit, open("draft_board_hitters_data.json", "w"))
print(f"\nSaved draft_board_hitters_data.json ({len(hit)} entries) with linear-weights RAR")
