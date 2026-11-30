import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "../../Data/TM.sqlite"
TEAM = "VAN_COM"

POP_START_DATE = "2024-01-01"
POP_END_DATE = "2026-12-31"

EV_MIN, EV_MAX, EV_STEP = 30, 115, 2
LA_MIN, LA_MAX, LA_STEP = -50, 70, 2
SMOOTH_SIGMA = 1.5
MIN_BIN_COUNT = 30

QUALIFY_IP = 20  # min IP in a season to count toward the D1 TBIP- baseline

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
# Step 1: same expected-bases-per-BIP surface used for hitters' xSLG.
# ---------------------------------------------------------------------
pop_query = """
SELECT ExitSpeed, Angle, PlayResult
FROM pitches
WHERE Level = 'D1' AND PitchCall = 'InPlay' AND Date >= ? AND Date <= ?
  AND ExitSpeed IS NOT NULL AND Angle IS NOT NULL AND PlayResult IS NOT NULL
"""
pop_df = pd.read_sql_query(pop_query, conn, params=(POP_START_DATE, POP_END_DATE))
pop_df["PlayResult"] = normalize_play_result(pop_df["PlayResult"])
pop_df = pop_df[pop_df["PlayResult"] != "Undefined"].copy()
pop_df["TotalBases"] = pop_df["PlayResult"].map(TOTAL_BASES).fillna(0)

pop_clip = pop_df[pop_df["ExitSpeed"].between(EV_MIN, EV_MAX) & pop_df["Angle"].between(LA_MIN, LA_MAX)]

ev_edges = np.arange(EV_MIN, EV_MAX + EV_STEP, EV_STEP)
la_edges = np.arange(LA_MIN, LA_MAX + LA_STEP, LA_STEP)
ev_centers = (ev_edges[:-1] + ev_edges[1:]) / 2
la_centers = (la_edges[:-1] + la_edges[1:]) / 2

bin_count, _, _ = np.histogram2d(pop_clip["ExitSpeed"], pop_clip["Angle"], bins=[ev_edges, la_edges])
bin_bases_sum, _, _ = np.histogram2d(
    pop_clip["ExitSpeed"], pop_clip["Angle"], bins=[ev_edges, la_edges], weights=pop_clip["TotalBases"]
)
smoothed_count = smooth_2d(bin_count, SMOOTH_SIGMA)
smoothed_bases = smooth_2d(bin_bases_sum, SMOOTH_SIGMA)
with np.errstate(divide="ignore", invalid="ignore"):
    expected_bases_surface = np.where(smoothed_count > MIN_BIN_COUNT, smoothed_bases / smoothed_count, np.nan)
POP_MEAN_BASES_PER_BIP = pop_clip["TotalBases"].mean()


def expected_bases(ev_array, la_array):
    ev_array = np.asarray(ev_array, dtype=float)
    la_array = np.asarray(la_array, dtype=float)
    out = np.full(len(ev_array), POP_MEAN_BASES_PER_BIP)
    valid = (
        ~np.isnan(ev_array) & ~np.isnan(la_array)
        & (ev_array >= EV_MIN) & (ev_array < EV_MAX)
        & (la_array >= LA_MIN) & (la_array < LA_MAX)
    )
    ev_idx = np.clip(((ev_array[valid] - EV_MIN) / EV_STEP).astype(int), 0, len(ev_centers) - 1)
    la_idx = np.clip(((la_array[valid] - LA_MIN) / LA_STEP).astype(int), 0, len(la_centers) - 1)
    looked_up = expected_bases_surface[ev_idx, la_idx]
    looked_up = np.where(np.isnan(looked_up), POP_MEAN_BASES_PER_BIP, looked_up)
    out[valid] = looked_up
    return out


print(f"xSLG-allowed model fit on {len(pop_clip):,} D1 BIP, {POP_START_DATE} to {POP_END_DATE}")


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


def build_pa_table(where_clause, params):
    query = f"""
    SELECT GameID, Inning, [Top/Bottom] as TopBottom, PAofInning, PitchofPA,
           PitcherId, Pitcher, PitcherTeam,
           PitchCall, PlayResult, KorBB, OutsOnPlay, ExitSpeed, Angle, Date
    FROM pitches
    WHERE Level = 'D1' AND GameID IS NOT NULL AND PAofInning IS NOT NULL
      AND PitchofPA IS NOT NULL AND {where_clause}
    """
    raw = pd.read_sql_query(query, conn, params=params)
    raw["PlayResult"] = normalize_play_result(raw["PlayResult"])
    raw["PitchCall"] = normalize_pitch_call(raw["PitchCall"])
    raw["KorBB"] = normalize_korbb(raw["KorBB"])
    raw["Year"] = raw["Date"].str[:4]

    pa_keys = ["GameID", "Inning", "TopBottom", "PAofInning", "PitcherId"]
    idx = raw.groupby(pa_keys)["PitchofPA"].idxmax()
    pa_df = raw.loc[idx].copy()

    results = pa_df.apply(classify, axis=1, result_type="expand")
    results.columns = ["Outcome", "IsAB", "IsHit", "ActualBases"]
    pa_df = pd.concat([pa_df, results], axis=1)
    pa_df = pa_df[pa_df["Outcome"] != "Unresolved"].copy()

    is_inplay_ab = pa_df["Outcome"].isin(list(TOTAL_BASES) + ["Out", "Error", "FieldersChoice"])
    pa_df["ExpectedBases"] = 0.0
    pa_df.loc[is_inplay_ab, "ExpectedBases"] = expected_bases(
        pa_df.loc[is_inplay_ab, "ExitSpeed"], pa_df.loc[is_inplay_ab, "Angle"]
    )
    # Outs recorded this PA: strikeouts count as exactly 1 (OutsOnPlay is
    # NOT populated for strikeouts in this data); for InPlay PAs, use the
    # tracked OutsOnPlay directly (captures double plays: value can be 2).
    pa_df["OutsThisPA"] = 0
    pa_df.loc[pa_df["Outcome"] == "Strikeout", "OutsThisPA"] = 1
    pa_df.loc[pa_df["PitchCall"] == "InPlay", "OutsThisPA"] = pa_df.loc[
        pa_df["PitchCall"] == "InPlay", "OutsOnPlay"
    ].fillna(0)
    return pa_df


# ---------------------------------------------------------------------
# Step 2: Vanderbilt pitchers, 2025 + 2026.
# ---------------------------------------------------------------------
van_pa = build_pa_table(
    "PitcherTeam = ? AND substr(Date,1,4) IN ('2025','2026')", (TEAM,)
)
print(f"\nVanderbilt pitcher PA table: {len(van_pa):,} PA, {van_pa['Pitcher'].nunique()} pitchers")

season = (
    van_pa.groupby(["Pitcher", "Year"])
    .agg(
        BF=("Outcome", "size"),
        BB=("Outcome", lambda s: (s == "Walk").sum()),
        HBP=("Outcome", lambda s: (s == "HBP").sum()),
        TotalBases=("ActualBases", "sum"),
        ExpectedBases=("ExpectedBases", "sum"),
        Outs=("OutsThisPA", "sum"),
    )
    .reset_index()
)
season["IP"] = season["Outs"] / 3
season["TBIP"] = (season["BB"] + season["HBP"] + season["TotalBases"]) / season["IP"]
season["xTBIP"] = (season["BB"] + season["HBP"] + season["ExpectedBases"]) / season["IP"]

# ---------------------------------------------------------------------
# Step 3: D1 qualified-pitcher (20+ IP) mean TBIP by year, for TBIP-.
# ---------------------------------------------------------------------
d1_pa = build_pa_table("substr(Date,1,4) IN ('2025','2026')", ())
conn.close()

d1_season = (
    d1_pa.groupby(["Pitcher", "Year"])
    .agg(
        BB=("Outcome", lambda s: (s == "Walk").sum()),
        HBP=("Outcome", lambda s: (s == "HBP").sum()),
        TotalBases=("ActualBases", "sum"),
        Outs=("OutsThisPA", "sum"),
    )
    .reset_index()
)
d1_season["IP"] = d1_season["Outs"] / 3
d1_season["TBIP"] = (d1_season["BB"] + d1_season["HBP"] + d1_season["TotalBases"]) / d1_season["IP"]
d1_qualified = d1_season[d1_season["IP"] >= QUALIFY_IP]
d1_mean_tbip_by_year = d1_qualified.groupby("Year")["TBIP"].mean()
print("\nD1 qualified-pitcher (20+ IP) mean TBIP by year:")
print(d1_mean_tbip_by_year.to_string())

season["TBIP-"] = season.apply(lambda r: 100 * r["TBIP"] / d1_mean_tbip_by_year.get(r["Year"], np.nan), axis=1)
season["xTBIP-"] = season.apply(lambda r: 100 * r["xTBIP"] / d1_mean_tbip_by_year.get(r["Year"], np.nan), axis=1)

season = season.sort_values(["Year", "IP"], ascending=[True, False])
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 200)

for yr in ["2025", "2026"]:
    sub = season[season["Year"] == yr].copy()
    print(f"\n=== Vanderbilt pitchers, {yr} (TBIP- / xTBIP-: under 100 is good) ===")
    print(sub[["Pitcher", "IP", "BF", "TBIP", "TBIP-", "xTBIP", "xTBIP-"]].round(3).to_string(index=False))

season.to_csv("vandy_pitcher_tbip.csv", index=False)
print("\nSaved: vandy_pitcher_tbip.csv")
