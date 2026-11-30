"""
Fold real geometric park factor into both hitter and pitcher RAR, using our
own hand-traced fence outlines (StadiumOutlines/) -- addressing Adam's note
that park factor was missing, which matters a lot given how different SEC
parks actually are (e.g. Tennessee's Lindsey Nelson Stadium plays as one of
the most hitter-friendly parks in the whole traced sample).

Method (per real batted ball, 2024-2026 D1): would this specific batted ball
(its real logged Distance + Bearing) have cleared the ACTUAL park's fence vs.
a NEUTRAL (184-park average) fence at that same bearing? If the two disagree,
that's a pure park-driven HR-vs-out flip -- everything else (most BIP, which
aren't fence-dependent at all) carries zero park effect, which is the whole
point of using geometry instead of a blanket park-wide residual.

Hitters: convert each flip into a real run-value swing (HR weight minus Out
weight, from our own RE24 linear weights) and net it out of the player's
season RunValue before recomputing RAR.
Pitchers: convert each flip into bases (matching TBIP's own units) and
subtract it from TBIP before recomputing RAR with the existing formula.
"""
import json
import sqlite3

import numpy as np
import openpyxl
import pandas as pd

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
OUTLINE_DIR = "../../StadiumOutlines"
DB_PATH = "../../Data/TM.sqlite"
XLSX_PATH = "../../FictionalSEC2026_updated.xlsx"
BEARING_GRID = np.arange(-44, 44.01, 1.0)

K_HIT, PA_FLOOR = 277.0, 30
MEAN_RATE, REPL_RATE = 0.0175, -0.0274  # reused from hitter_linear_weights_rebuild.py (net-neutral by construction)

RPT, REPL_TBIP, MEAN_TBIP, K_PIT, IP_FLOOR = 0.395979, 2.778, 2.337951, 164.0, 10

lwc = json.load(open(SCRATCH + "hitter_lw_constants.json"))
WEIGHTS = lwc["weights"]
SIGMA = lwc["sigma"]
HR_OUT_FLIP_RUNS = WEIGHTS["HomeRun"] - WEIGHTS["Out"]
print(f"HR-vs-Out run-value flip: {HR_OUT_FLIP_RUNS:.4f} runs")

TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}


def normalize_play_result(series):
    return series.str.strip().replace(
        {"SIngle": "Single", "Single ": "Single", "Homerun": "HomeRun",
         "error": "Error", "Error ": "Error", "Sacrificie": "Sacrifice",
         "Sacrifice ": "Sacrifice", "Out ": "Out", "OUt": "Out"})


def normalize_pitch_call(series):
    return series.str.strip().replace({"Inplay": "InPlay", "inPlay": "InPlay"})


def normalize_korbb(series):
    return series.str.strip().replace({"walk": "Walk", "StrikeOut": "Strikeout"})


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
# Fence geometry (same as park_factor_geometric.py)
# ---------------------------------------------------------------------
outlines = pd.read_csv(f"{OUTLINE_DIR}/stadium_outlines.csv")
fence_pts = outlines[outlines["outfield_fence"]].copy()
fence_pts["bearing"] = np.degrees(np.arctan2(fence_pts["x_ft"], fence_pts["y_ft"]))
fence_pts["distance"] = np.hypot(fence_pts["x_ft"], fence_pts["y_ft"])
fence_curves = {}
for sid, grp in fence_pts.groupby("stadium_id"):
    g = grp.groupby("bearing", as_index=False)["distance"].mean().sort_values("bearing")
    if len(g) >= 2:
        fence_curves[sid] = (g["bearing"].values, g["distance"].values)


def fence_distance(stadium_id, bearings):
    bearings = np.asarray(bearings, dtype=float)
    if stadium_id not in fence_curves:
        return np.full(len(bearings), np.nan)
    xs, ys = fence_curves[stadium_id]
    return np.interp(bearings, xs, ys, left=np.nan, right=np.nan)


neutral_curve = np.nanmean(np.array([fence_distance(sid, BEARING_GRID) for sid in fence_curves]), axis=0)


def neutral_fence_distance(bearings):
    return np.interp(bearings, BEARING_GRID, neutral_curve, left=np.nan, right=np.nan)


stadium_names = pd.read_csv(f"{OUTLINE_DIR}/trackman_stadium_names.csv")
name_to_id = dict(zip(stadium_names["trackman_stadium"], stadium_names["stadium_id"]))

# ---------------------------------------------------------------------
# Pull every D1 PA, 2024-2026, both batter and pitcher side, with
# Stadium/Distance/Bearing kept for the in-play rows.
# ---------------------------------------------------------------------
conn = sqlite3.connect(DB_PATH)
q = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, PitcherId, PitchCall, PlayResult, KorBB, OutsOnPlay,
       Stadium, Distance, Bearing, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2024','2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterId IS NOT NULL AND PitcherId IS NOT NULL
"""
raw = pd.read_sql_query(q, conn)
conn.close()
raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
raw["KorBB"] = normalize_korbb(raw["KorBB"])
raw["Year"] = raw["Date"].str[:4]
pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
pa_df = raw.loc[idx].copy()
pa_df["Outcome"] = pa_df.apply(classify, axis=1)
pa_df = pa_df[pa_df["Outcome"] != "Unresolved"].copy()
print(f"{len(pa_df):,} D1 PAs, 2024-2026")

pa_df["stadium_id"] = pa_df["Stadium"].map(name_to_id)
has_geom = pa_df["stadium_id"].isin(fence_curves) & pa_df["Distance"].notna() & pa_df["Bearing"].notna() \
    & (pa_df["PitchCall"] == "InPlay")
geom = pa_df[has_geom].copy()
geom["ActualFence"] = [fence_distance(sid, [b])[0] for sid, b in zip(geom["stadium_id"], geom["Bearing"])]
geom["NeutralFence"] = neutral_fence_distance(geom["Bearing"].values)
geom = geom.dropna(subset=["ActualFence", "NeutralFence"])
clears_actual = geom["Distance"] > geom["ActualFence"]
clears_neutral = geom["Distance"] > geom["NeutralFence"]
geom["flip"] = clears_actual.astype(int) - clears_neutral.astype(int)  # +1/0/-1
print(f"{len(geom):,} in-play BIP scored at a traced park; {(geom['flip'] != 0).sum():,} real park-driven HR/out flips")

pa_df["run_value"] = pa_df["Outcome"].map(WEIGHTS)
pa_df["park_run_adj"] = 0.0
pa_df.loc[geom.index, "park_run_adj"] = geom["flip"] * HR_OUT_FLIP_RUNS  # hitters: run-value swing
pa_df["park_base_adj"] = 0.0
pa_df.loc[geom.index, "park_base_adj"] = geom["flip"] * 4.0  # pitchers: TBIP is in raw bases

pa_df["neutral_run_value"] = pa_df["run_value"] - pa_df["park_run_adj"]

pa_df["OutsThisPA"] = 0
pa_df.loc[pa_df["Outcome"] == "Strikeout", "OutsThisPA"] = 1
pa_df.loc[pa_df["PitchCall"] == "InPlay", "OutsThisPA"] = pa_df.loc[pa_df["PitchCall"] == "InPlay", "OutsOnPlay"].fillna(0)

# ---------------------------------------------------------------------
# Hitters: park-neutral RunsPerPA -> RAR
# ---------------------------------------------------------------------
bat_season = (
    pa_df.groupby(["BatterId", "Year"])
    .agg(PA=("Outcome", "size"), RunValue=("neutral_run_value", "sum"),
         RawRunValue=("run_value", "sum"), ParkAdj=("park_run_adj", "sum"))
    .reset_index()
)
bat_season["RunsPerPA"] = bat_season["RunValue"] / bat_season["PA"]
print(f"\n{len(bat_season):,} batter-seasons; mean |ParkAdj| per qualifier: "
      f"{bat_season.loc[bat_season['PA']>=100,'ParkAdj'].abs().mean():.3f} runs")

hit = json.load(open("var_model/draft_board_hitters_data.json"))
bat_lookup = bat_season.set_index(["BatterId", "Year"])[["PA", "RunValue", "RunsPerPA"]]

n_matched = 0
for p in hit:
    try:
        bid = int(p["id"])
    except (ValueError, TypeError):
        continue
    row = None
    for y in ("2026", "2025", "2024"):
        if (bid, y) in bat_lookup.index:
            row = bat_lookup.loc[(bid, y)]
            break
    if row is None or row["PA"] < PA_FLOOR:
        continue
    PA, RunsPerPA = row["PA"], row["RunsPerPA"]
    w = PA / (PA + K_HIT)
    shrunk_rate = w * RunsPerPA + (1 - w) * MEAN_RATE
    rar_shrunk = (shrunk_rate - REPL_RATE) * PA
    se_rar = np.sqrt(w) * SIGMA * np.sqrt(PA)
    p["rar"] = round(float(rar_shrunk), 3)
    p["se"] = round(float(se_rar), 3)
    p["sharpe"] = round(float(rar_shrunk / max(se_rar, 0.01)), 2)
    n_matched += 1

rars = np.array([p["rar"] for p in hit])
sharpes = np.array([p["sharpe"] for p in hit])
mr, sr = rars.mean(), rars.std()
ms, ss = sharpes.mean(), sharpes.std()
for p in hit:
    p["zRar"] = round((p["rar"] - mr) / sr, 4) if sr > 0 else 0.0
    p["zSharpe"] = round((p["sharpe"] - ms) / ss, 4) if ss > 0 else 0.0
print(f"Hitters re-matched & park-adjusted: {n_matched}")

hit_sorted = sorted(hit, key=lambda p: -p["rar"])
print("\n=== Top 10 hitters, park-adjusted linear-weights RAR ===")
for p in hit_sorted[:10]:
    print(f"  {p['name']:22s} team={p.get('team',''):18s} rar={p['rar']:7.2f}")

json.dump(hit, open("var_model/draft_board_hitters_data.json", "w"))
print("Saved var_model/draft_board_hitters_data.json")

# ---------------------------------------------------------------------
# Pitchers: park-neutral TBIP -> RAR (same existing TBIP formula, just
# fed a park-adjusted TBIP instead of raw)
# ---------------------------------------------------------------------
pit_season = (
    pa_df.groupby(["PitcherId", "Year"])
    .agg(BB=("Outcome", lambda s: (s == "Walk").sum()),
         HBP=("Outcome", lambda s: (s == "HBP").sum()),
         TotalBases=("Outcome", lambda s: s.map(TOTAL_BASES).fillna(0).sum()),
         Outs=("OutsThisPA", "sum"),
         ParkBaseAdj=("park_base_adj", "sum"))
    .reset_index()
)
pit_season["IP"] = pit_season["Outs"] / 3
pit_season["TBIP"] = (pit_season["BB"] + pit_season["HBP"] + pit_season["TotalBases"]) / pit_season["IP"]
pit_season["TBIP_neutral"] = pit_season["TBIP"] - pit_season["ParkBaseAdj"] / pit_season["IP"]
print(f"\n{len(pit_season):,} pitcher-seasons; mean |park TBIP adj| for IP>=20: "
      f"{(pit_season.loc[pit_season['IP']>=20,'ParkBaseAdj']/pit_season.loc[pit_season['IP']>=20,'IP']).abs().mean():.4f}")

pit = json.load(open("var_model/draft_board_data.json"))
pit_lookup = pit_season.set_index(["PitcherId", "Year"])[["IP", "TBIP_neutral"]]

n_matched_p = 0
for p in pit:
    try:
        pid = int(p["id"])
    except (ValueError, TypeError):
        continue
    row = None
    for y in ("2026", "2025", "2024"):
        if (pid, y) in pit_lookup.index:
            row = pit_lookup.loc[(pid, y)]
            break
    if row is None or row["IP"] < IP_FLOOR:
        continue
    IP, TBIP = row["IP"], row["TBIP_neutral"]
    w_ip = IP / (IP + K_PIT)
    shrunk_tbip = w_ip * TBIP + (1 - w_ip) * MEAN_TBIP
    rar_shrunk = RPT * (REPL_TBIP - shrunk_tbip) * IP
    se_rar = RPT * np.sqrt(w_ip) * np.sqrt(np.clip(TBIP, 0, 10) * IP)
    p["rar"] = round(float(rar_shrunk), 3)
    p["se"] = round(float(se_rar), 3)
    p["sharpe"] = round(float(rar_shrunk / max(se_rar, 0.01)), 2)
    n_matched_p += 1

rars_p = np.array([p["rar"] for p in pit])
sharpes_p = np.array([p["sharpe"] for p in pit])
mrp, srp = rars_p.mean(), rars_p.std()
msp, ssp = sharpes_p.mean(), sharpes_p.std()
for p in pit:
    p["zRar"] = round((p["rar"] - mrp) / srp, 4) if srp > 0 else 0.0
    p["zSharpe"] = round((p["sharpe"] - msp) / ssp, 4) if ssp > 0 else 0.0
print(f"Pitchers re-matched & park-adjusted: {n_matched_p}")

pit_sorted = sorted(pit, key=lambda p: -p["rar"])
print("\n=== Top 10 pitchers, park-adjusted RAR ===")
for p in pit_sorted[:10]:
    print(f"  {p['name']:22s} team={p.get('team',''):18s} rar={p['rar']:7.2f}")

json.dump(pit, open("var_model/draft_board_data.json", "w"))
print("Saved var_model/draft_board_data.json")
