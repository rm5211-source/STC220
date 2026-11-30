import sqlite3

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------
DB_PATH = "../../Data/TM.sqlite"
TEAM = "VAN_COM"

# Same population window used for the xSLG model in Prompt04.
POP_START_DATE = "2024-01-01"
POP_END_DATE = "2026-12-31"

EV_MIN, EV_MAX, EV_STEP = 30, 115, 2
LA_MIN, LA_MAX, LA_STEP = -50, 70, 2
SMOOTH_SIGMA = 1.5
MIN_BIN_COUNT = 30

QUALIFY_PA = 50  # min PA in a season to show a rate stat without a small-sample warning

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


def gaussian_kernel_1d(sigma, radius=None):
    if radius is None:
        radius = int(3 * sigma)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def smooth_2d(arr, sigma):
    kernel = gaussian_kernel_1d(sigma)
    smoothed = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=arr)
    smoothed = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=smoothed)
    return smoothed


conn = sqlite3.connect(DB_PATH)

# ---------------------------------------------------------------------
# Step 1: fit two EV/LA surfaces from all D1 balls in play, 2024-2026 --
# (a) expected total bases per BIP (for xSLG), (b) expected hit
# probability per BIP (for xOBP's batted-ball term).
# ---------------------------------------------------------------------
pop_query = """
SELECT ExitSpeed, Angle, PlayResult
FROM pitches
WHERE Level = 'D1'
  AND PitchCall = 'InPlay'
  AND Date >= ? AND Date <= ?
  AND ExitSpeed IS NOT NULL
  AND Angle IS NOT NULL
  AND PlayResult IS NOT NULL
"""
pop_df = pd.read_sql_query(pop_query, conn, params=(POP_START_DATE, POP_END_DATE))
pop_df["PlayResult"] = normalize_play_result(pop_df["PlayResult"])
pop_df = pop_df[pop_df["PlayResult"] != "Undefined"].copy()
pop_df["TotalBases"] = pop_df["PlayResult"].map(TOTAL_BASES).fillna(0)
pop_df["IsHit"] = pop_df["PlayResult"].isin(IS_HIT).astype(float)

pop_clip = pop_df[
    pop_df["ExitSpeed"].between(EV_MIN, EV_MAX) & pop_df["Angle"].between(LA_MIN, LA_MAX)
]

ev_edges = np.arange(EV_MIN, EV_MAX + EV_STEP, EV_STEP)
la_edges = np.arange(LA_MIN, LA_MAX + LA_STEP, LA_STEP)
ev_centers = (ev_edges[:-1] + ev_edges[1:]) / 2
la_centers = (la_edges[:-1] + la_edges[1:]) / 2

bin_count, _, _ = np.histogram2d(pop_clip["ExitSpeed"], pop_clip["Angle"], bins=[ev_edges, la_edges])
bin_bases_sum, _, _ = np.histogram2d(
    pop_clip["ExitSpeed"], pop_clip["Angle"], bins=[ev_edges, la_edges], weights=pop_clip["TotalBases"]
)
bin_hit_sum, _, _ = np.histogram2d(
    pop_clip["ExitSpeed"], pop_clip["Angle"], bins=[ev_edges, la_edges], weights=pop_clip["IsHit"]
)

smoothed_count = smooth_2d(bin_count, SMOOTH_SIGMA)
smoothed_bases = smooth_2d(bin_bases_sum, SMOOTH_SIGMA)
smoothed_hits = smooth_2d(bin_hit_sum, SMOOTH_SIGMA)

with np.errstate(divide="ignore", invalid="ignore"):
    expected_bases_surface = np.where(smoothed_count > MIN_BIN_COUNT, smoothed_bases / smoothed_count, np.nan)
    expected_hit_surface = np.where(smoothed_count > MIN_BIN_COUNT, smoothed_hits / smoothed_count, np.nan)

POP_MEAN_BASES_PER_BIP = pop_clip["TotalBases"].mean()
POP_MEAN_HIT_PER_BIP = pop_clip["IsHit"].mean()


def _lookup(ev_array, la_array, surface, fallback):
    ev_array = np.asarray(ev_array, dtype=float)
    la_array = np.asarray(la_array, dtype=float)
    out = np.full(len(ev_array), fallback)
    valid = (
        ~np.isnan(ev_array) & ~np.isnan(la_array)
        & (ev_array >= EV_MIN) & (ev_array < EV_MAX)
        & (la_array >= LA_MIN) & (la_array < LA_MAX)
    )
    ev_idx = np.clip(((ev_array[valid] - EV_MIN) / EV_STEP).astype(int), 0, len(ev_centers) - 1)
    la_idx = np.clip(((la_array[valid] - LA_MIN) / LA_STEP).astype(int), 0, len(la_centers) - 1)
    looked_up = surface[ev_idx, la_idx]
    looked_up = np.where(np.isnan(looked_up), fallback, looked_up)
    out[valid] = looked_up
    return out


def expected_bases(ev_array, la_array):
    return _lookup(ev_array, la_array, expected_bases_surface, POP_MEAN_BASES_PER_BIP)


def expected_hit(ev_array, la_array):
    return _lookup(ev_array, la_array, expected_hit_surface, POP_MEAN_HIT_PER_BIP)


print(f"Models fit on {len(pop_clip):,} D1 BIP, {POP_START_DATE} to {POP_END_DATE}")
print(f"  population mean bases/BIP = {POP_MEAN_BASES_PER_BIP:.3f}")
print(f"  population mean hit-rate/BIP = {POP_MEAN_HIT_PER_BIP:.3f}")

# ---------------------------------------------------------------------
# Step 2: PA-level table, Vanderbilt hitters, 2025 + 2026.
# ---------------------------------------------------------------------
pa_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, Batter, BatterTeam,
       PitchCall, PlayResult, KorBB, ExitSpeed, Angle, Date
FROM pitches
WHERE Level = 'D1' AND BatterTeam = ? AND substr(Date,1,4) IN ('2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
"""
raw = pd.read_sql_query(pa_query, conn, params=(TEAM,))
conn.close()

raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
raw["KorBB"] = normalize_korbb(raw["KorBB"])
raw["Year"] = raw["Date"].str[:4]

pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"]
idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
pa_df = raw.loc[idx].copy()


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


results = pa_df.apply(classify, axis=1, result_type="expand")
results.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
pa_df = pd.concat([pa_df, results], axis=1)
pa_df = pa_df[pa_df["Outcome"] != "Unresolved"].copy()

pa_df["IsOnBase"] = pa_df["Outcome"].isin(["Walk", "HBP"]) | pa_df["IsHit"]
pa_df["IsPA_forOBP"] = pa_df["IsAB"] | pa_df["Outcome"].isin(["Walk", "HBP", "Sacrifice"])

pa_df["IsInPlayAB"] = pa_df["Outcome"].isin(list(TOTAL_BASES) + ["Out", "Error", "FieldersChoice"])
is_inplay_ab = pa_df["IsInPlayAB"]
pa_df["ExpectedBases"] = 0.0
pa_df["ExpectedHit"] = 0.0
pa_df.loc[is_inplay_ab, "ExpectedBases"] = expected_bases(
    pa_df.loc[is_inplay_ab, "ExitSpeed"], pa_df.loc[is_inplay_ab, "Angle"]
)
pa_df.loc[is_inplay_ab, "ExpectedHit"] = expected_hit(
    pa_df.loc[is_inplay_ab, "ExitSpeed"], pa_df.loc[is_inplay_ab, "Angle"]
)
# Walks/HBP stay at the 0.0 default here -- they're added separately (as
# BB/HBP, same as the actual-OBP formula) in the xOBP aggregation below,
# so they must NOT also be counted inside ExpectedHitSum or they'd be
# double-counted.

print(f"\nVanderbilt PA table: {len(pa_df):,} plate appearances, {pa_df['IsAB'].sum():,} at-bats, "
      f"{pa_df['Batter'].nunique()} hitters")

# ---------------------------------------------------------------------
# Step 3: per-player, per-season actual + expected OBP/SLG, then JOPS.
# JOPS = 3*OBP + SLG (approximate weighting, per the published Ivy-ballot
# formula -- see note below on refining this weight for our own data).
# ---------------------------------------------------------------------
season = (
    pa_df.groupby(["Batter", "Year"])
    .agg(
        PA=("IsPA_forOBP", "sum"),
        AB=("IsAB", "sum"),
        H=("IsHit", "sum"),
        BB=("Outcome", lambda s: (s == "Walk").sum()),
        HBP=("Outcome", lambda s: (s == "HBP").sum()),
        Sac=("Outcome", lambda s: (s == "Sacrifice").sum()),
        TotalBases=("ActualBases", "sum"),
        ExpectedBases=("ExpectedBases", "sum"),
        ExpectedHitSum=("ExpectedHit", "sum"),
    )
    .reset_index()
)
season["OBP"] = (season["H"] + season["BB"] + season["HBP"]) / season["PA"]
season["SLG"] = season["TotalBases"] / season["AB"]
season["xOBP"] = (season["ExpectedHitSum"] + season["BB"] + season["HBP"]) / season["PA"]
season["xSLG"] = season["ExpectedBases"] / season["AB"]
season["JOPS"] = 3 * season["OBP"] + season["SLG"]
season["xJOPS"] = 3 * season["xOBP"] + season["xSLG"]

# ---------------------------------------------------------------------
# Step 4: JOPS+ / xJOPS+ normalized to the full-D1 qualified-hitter mean
# JOPS for that season (same population window/qualification logic as
# Prompt04's carry-table population, >= 100 AB). NOTE: this normalizes
# against all of D1, not an SEC-only subset -- we don't yet have a clean
# way to restrict TM.sqlite to just the 16 fictional-SEC teams, so this
# is a placeholder choice to revisit once/if that mapping exists.
# ---------------------------------------------------------------------
conn2 = sqlite3.connect(DB_PATH)
d1_pa_query = """
SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
       BatterId, Batter, PitchCall, PlayResult, KorBB, ExitSpeed, Angle, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
"""
d1_raw = pd.read_sql_query(d1_pa_query, conn2)
conn2.close()

d1_raw["PlayResult"] = normalize_play_result(d1_raw["PlayResult"])
d1_raw["PitchCall"] = normalize_pitch_call(d1_raw["PitchCall"])
d1_raw["KorBB"] = normalize_korbb(d1_raw["KorBB"])
d1_raw["Year"] = d1_raw["Date"].str[:4]

idx2 = d1_raw.groupby(pa_keys)["PitchofPA"].idxmax()
d1_pa = d1_raw.loc[idx2].copy()
d1_results = d1_pa.apply(classify, axis=1, result_type="expand")
d1_results.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
d1_pa = pd.concat([d1_pa, d1_results], axis=1)
d1_pa = d1_pa[d1_pa["Outcome"] != "Unresolved"].copy()
d1_pa["IsPA_forOBP"] = d1_pa["IsAB"] | d1_pa["Outcome"].isin(["Walk", "HBP", "Sacrifice"])

d1_season = (
    d1_pa.groupby(["Batter", "Year"])
    .agg(
        PA=("IsPA_forOBP", "sum"), AB=("IsAB", "sum"), H=("IsHit", "sum"),
        BB=("Outcome", lambda s: (s == "Walk").sum()),
        HBP=("Outcome", lambda s: (s == "HBP").sum()),
        TotalBases=("ActualBases", "sum"),
    )
    .reset_index()
)
d1_season["OBP"] = (d1_season["H"] + d1_season["BB"] + d1_season["HBP"]) / d1_season["PA"]
d1_season["SLG"] = d1_season["TotalBases"] / d1_season["AB"]
d1_season["JOPS"] = 3 * d1_season["OBP"] + d1_season["SLG"]
d1_qualified = d1_season[d1_season["AB"] >= 100]

d1_mean_jops_by_year = d1_qualified.groupby("Year")["JOPS"].mean()
print("\nD1 qualified-hitter (100+ AB) mean JOPS by year:")
print(d1_mean_jops_by_year.to_string())

season["JOPS+"] = season.apply(
    lambda r: 100 * r["JOPS"] / d1_mean_jops_by_year.get(r["Year"], np.nan), axis=1
)
season["xJOPS+"] = season.apply(
    lambda r: 100 * r["xJOPS"] / d1_mean_jops_by_year.get(r["Year"], np.nan), axis=1
)

# ---------------------------------------------------------------------
# Output: full Vanderbilt hitter table, both seasons, sorted by 2026 PA.
# ---------------------------------------------------------------------
season = season.sort_values(["Year", "PA"], ascending=[True, False])
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 200)

for yr in ["2025", "2026"]:
    sub = season[season["Year"] == yr].copy()
    print(f"\n=== Vanderbilt hitters, {yr} ===")
    print(sub[["Batter", "PA", "AB", "OBP", "SLG", "JOPS", "JOPS+", "xOBP", "xSLG", "xJOPS", "xJOPS+"]]
          .round(3).to_string(index=False))

season.to_csv("vandy_hitter_jops.csv", index=False)
print("\nSaved: vandy_hitter_jops.csv")
