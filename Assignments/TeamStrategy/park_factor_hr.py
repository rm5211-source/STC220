import sqlite3

import numpy as np
import pandas as pd

OUTLINE_DIR = "../../StadiumOutlines"
DB_PATH = "../../Data/TM.sqlite"
START_DATE, END_DATE = "2025-01-01", "2026-12-31"
BEARING_GRID = np.arange(-44, 44.01, 1.0)

# ---------------------------------------------------------------------
# Step 1: build a fence_distance(stadium_id, bearing) lookup from the
# traced outfield-fence points, by converting each traced point to
# (bearing, distance) and interpolating.
# ---------------------------------------------------------------------
outlines = pd.read_csv(f"{OUTLINE_DIR}/stadium_outlines.csv")
fence_pts = outlines[outlines["outfield_fence"]].copy()
fence_pts["bearing"] = np.degrees(np.arctan2(fence_pts["x_ft"], fence_pts["y_ft"]))
fence_pts["distance"] = np.hypot(fence_pts["x_ft"], fence_pts["y_ft"])

fence_curves = {}  # stadium_id -> (sorted_bearings, sorted_distances)
for sid, grp in fence_pts.groupby("stadium_id"):
    g = grp.groupby("bearing", as_index=False)["distance"].mean().sort_values("bearing")
    if len(g) >= 2:
        fence_curves[sid] = (g["bearing"].values, g["distance"].values)


def fence_distance(stadium_id, bearings):
    bearings = np.asarray(bearings, dtype=float)
    if stadium_id not in fence_curves:
        return np.full(len(bearings), np.nan)
    xs, ys = fence_curves[stadium_id]
    out = np.interp(bearings, xs, ys, left=np.nan, right=np.nan)
    return out


# Sanity check against park_summary.csv's hand-measured reference points.
park_summary = pd.read_csv(f"{OUTLINE_DIR}/park_summary.csv").set_index("stadium_id")
van_ref = park_summary.loc["vanderbilt"]
van_check = fence_distance("vanderbilt", [-44, -22, 0, 22, 44])
print("Vanderbilt fence check (traced vs park_summary.csv):")
print(f"  LF(-44): {van_check[0]:.1f} traced vs {van_ref['LF_line']:.1f} ref")
print(f"  LC(-22): {van_check[1]:.1f} traced vs {van_ref['LC_alley']:.1f} ref")
print(f"  CF(0):   {van_check[2]:.1f} traced vs {van_ref['CF']:.1f} ref")
print(f"  RC(22):  {van_check[3]:.1f} traced vs {van_ref['RC_alley']:.1f} ref")
print(f"  RF(44):  {van_check[4]:.1f} traced vs {van_ref['RF_line']:.1f} ref")

# ---------------------------------------------------------------------
# Step 2: league-average ("neutral park") fence distance at each
# bearing, across every traced park.
# ---------------------------------------------------------------------
grid_rows = []
for sid in fence_curves:
    d = fence_distance(sid, BEARING_GRID)
    grid_rows.append(d)
grid_arr = np.array(grid_rows)
neutral_curve = np.nanmean(grid_arr, axis=0)
print(f"\nNeutral (league-average) fence distance: "
      f"LF {np.interp(-44, BEARING_GRID, neutral_curve):.1f} ft, "
      f"CF {np.interp(0, BEARING_GRID, neutral_curve):.1f} ft, "
      f"RF {np.interp(44, BEARING_GRID, neutral_curve):.1f} ft "
      f"(n={len(fence_curves)} traced parks)")


def neutral_fence_distance(bearings):
    return np.interp(bearings, BEARING_GRID, neutral_curve, left=np.nan, right=np.nan)


# ---------------------------------------------------------------------
# Step 3: pull every actual home run, 2025-2026 D1, with Distance +
# Bearing + Stadium, and join to stadium_id via the Trackman name map.
# ---------------------------------------------------------------------
stadium_names = pd.read_csv(f"{OUTLINE_DIR}/trackman_stadium_names.csv")
name_to_id = dict(zip(stadium_names["trackman_stadium"], stadium_names["stadium_id"]))

conn = sqlite3.connect(DB_PATH)
hr_query = """
SELECT GameID, BatterTeam, PitcherTeam, Stadium, Distance, Bearing, Date
FROM pitches
WHERE Level = 'D1' AND PlayResult = 'HomeRun' AND Date >= ? AND Date <= ?
  AND Distance IS NOT NULL AND Bearing IS NOT NULL AND Stadium IS NOT NULL
"""
hr = pd.read_sql_query(hr_query, conn, params=(START_DATE, END_DATE))
conn.close()

hr["stadium_id"] = hr["Stadium"].map(name_to_id)
traced = hr.dropna(subset=["stadium_id"]).copy()
print(f"\nHome runs 2025-26: {len(hr):,} total, {len(traced):,} at a traced park "
      f"({len(traced) / len(hr) * 100:.0f}%)")

traced["ActualFence"] = [
    fence_distance(sid, [b])[0] for sid, b in zip(traced["stadium_id"], traced["Bearing"])
]
traced["NeutralFence"] = neutral_fence_distance(traced["Bearing"].values)
traced = traced.dropna(subset=["ActualFence", "NeutralFence"])

# "Park-aided": ball's landing distance clears the actual fence (it IS a
# HR there) but falls short of the neutral-park fence at that same
# bearing (it would NOT be a HR at an average D1 park).
traced["ParkAided"] = traced["Distance"] <= traced["NeutralFence"]
# "Park-robbed" direction doesn't apply to confirmed HRs, but we can
# still report the margin for context.
traced["MarginOverNeutral"] = traced["Distance"] - traced["NeutralFence"]

print(f"\nLeague-wide: {traced['ParkAided'].mean() * 100:.1f}% of traced-park HRs "
      f"would NOT have cleared a league-average fence at the same bearing.")

# ---------------------------------------------------------------------
# Step 4: Vanderbilt (Hawkins Field) specifically.
# ---------------------------------------------------------------------
van = traced[traced["stadium_id"] == "vanderbilt"].copy()
van_by = van.groupby(van["BatterTeam"] == "VAN_COM")["ParkAided"]
print(f"\n=== Hawkins Field, 2025-26: {len(van)} traced home runs ===")
print(f"Park-aided rate (all HRs hit there, either team): {van['ParkAided'].mean() * 100:.1f}%")
print(f"  by Vanderbilt batters:  n={  (van['BatterTeam']=='VAN_COM').sum()}, "
      f"park-aided={van.loc[van['BatterTeam']=='VAN_COM','ParkAided'].mean()*100:.1f}%")
print(f"  by opponents (vs VAN pitching): n={(van['PitcherTeam']=='VAN_COM').sum()}, "
      f"park-aided={van.loc[van['PitcherTeam']=='VAN_COM','ParkAided'].mean()*100:.1f}%")
print(van[["BatterTeam", "PitcherTeam", "Bearing", "Distance", "ActualFence", "NeutralFence", "ParkAided"]]
      .sort_values("Bearing").to_string(index=False))

traced.to_csv("park_factor_hr_detail.csv", index=False)
print("\nSaved: park_factor_hr_detail.csv")
