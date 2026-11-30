import sqlite3

import numpy as np
import pandas as pd

OUTLINE_DIR = "../../StadiumOutlines"
DB_PATH = "../../Data/TM.sqlite"
START_DATE, END_DATE = "2024-01-01", "2026-12-31"
BEARING_GRID = np.arange(-44, 44.01, 1.0)
MIN_BIP_FOR_FACTOR = 150  # min traced BIP at a park to report its factor

# ---------------------------------------------------------------------
# Step 1: fence_distance(stadium_id, bearing) lookup (same as the HR
# script), plus the neutral (184-park average) curve.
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


neutral_curve = np.nanmean(
    np.array([fence_distance(sid, BEARING_GRID) for sid in fence_curves]), axis=0
)


def neutral_fence_distance(bearings):
    return np.interp(bearings, BEARING_GRID, neutral_curve, left=np.nan, right=np.nan)


# ---------------------------------------------------------------------
# Step 2: every batted ball, 2024-2026 D1, with Distance + Bearing +
# Stadium -- not just home runs this time.
# ---------------------------------------------------------------------
stadium_names = pd.read_csv(f"{OUTLINE_DIR}/trackman_stadium_names.csv")
name_to_id = dict(zip(stadium_names["trackman_stadium"], stadium_names["stadium_id"]))

conn = sqlite3.connect(DB_PATH)
bip_query = """
SELECT GameID, BatterTeam, PitcherTeam, Stadium, Distance, Bearing, PlayResult, Date
FROM pitches
WHERE Level = 'D1' AND PitchCall = 'InPlay' AND Date >= ? AND Date <= ?
  AND Distance IS NOT NULL AND Bearing IS NOT NULL AND Stadium IS NOT NULL
"""
bip = pd.read_sql_query(bip_query, conn, params=(START_DATE, END_DATE))
conn.close()

bip["stadium_id"] = bip["Stadium"].map(name_to_id)
traced = bip.dropna(subset=["stadium_id"]).copy()
traced = traced[traced["stadium_id"].isin(fence_curves)]
print(f"BIP 2024-26 with Distance+Bearing: {len(bip):,} total, {len(traced):,} at a traced park "
      f"({len(traced) / len(bip) * 100:.0f}%)")

traced["ActualFence"] = [
    fence_distance(sid, [b])[0] for sid, b in zip(traced["stadium_id"], traced["Bearing"])
]
traced["NeutralFence"] = neutral_fence_distance(traced["Bearing"].values)
traced = traced.dropna(subset=["ActualFence", "NeutralFence"])

# ---------------------------------------------------------------------
# Step 3: the park-geometry effect, per ball -- did THIS park's fence
# (vs. a neutral one) flip a would-be-HR fly ball into a HR or vice
# versa? +4 bases if the actual fence let it through but a neutral
# fence would not have; -4 if the reverse. Everything else (balls not
# near any fence at all) contributes 0 -- the whole point of using
# geometry instead of a blanket residual is that most batted balls
# aren't fence-dependent, so they shouldn't carry a "park effect."
# ---------------------------------------------------------------------
clears_actual = traced["Distance"] > traced["ActualFence"]
clears_neutral = traced["Distance"] > traced["NeutralFence"]
traced["ParkGeomBases"] = 4 * (clears_actual.astype(int) - clears_neutral.astype(int))

park_factor = (
    traced.groupby("stadium_id")["ParkGeomBases"]
    .agg(["mean", "count"])
    .rename(columns={"mean": "ParkFactor_BasesPerBIP", "count": "BIP"})
)
park_factor = park_factor[park_factor["BIP"] >= MIN_BIP_FOR_FACTOR].sort_values(
    "ParkFactor_BasesPerBIP", ascending=False
)

print(f"\n{len(park_factor)} parks with {MIN_BIP_FOR_FACTOR}+ traced BIP, 2024-2026")
print("\n--- Top 10 most hitter-friendly (fence geometry only) ---")
print(park_factor.head(10).round(4).to_string())
print("\n--- Top 10 most pitcher-friendly (fence geometry only) ---")
print(park_factor.tail(10).round(4).to_string())

print(f"\n=== Vanderbilt (Hawkins Field) ===")
print(park_factor.loc["vanderbilt"].round(4).to_string())

park_factor.to_csv("park_factor_geometric.csv")
print("\nSaved: park_factor_geometric.csv")
