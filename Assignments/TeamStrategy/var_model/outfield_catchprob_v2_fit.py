import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
STADIUM_OUTLINES = "../../../StadiumOutlines/stadium_outlines.csv"
STADIUM_NAMES = "../../../StadiumOutlines/trackman_stadium_names.csv"

df = pd.read_pickle(SCRATCH + "of_raw.pkl")
print(f"loaded {len(df):,} rows")

CAUGHT_RESULTS = {"Out", "Sacrifice"}
FELL_RESULTS = {"Single", "Double", "Triple"}
df = df[df["PlayResult"].isin(CAUGHT_RESULTS | FELL_RESULTS)].copy()
df["Caught"] = df["PlayResult"].isin(CAUGHT_RESULTS).astype(int)
print(f"after result filter: {len(df):,} ({df['Caught'].mean():.3f} caught)")

bearing_rad = np.radians(df["Bearing"])
df["land_X"] = df["Distance"] * np.cos(bearing_rad)   # depth, toward CF
df["land_Z"] = df["Distance"] * np.sin(bearing_rad)   # sideways, + = RF side

fielders = ["LF", "CF", "RF"]
dists = {}
for f in fielders:
    dx = df["land_X"] - df[f + "_PositionAtReleaseX"]
    dz = df["land_Z"] - df[f + "_PositionAtReleaseZ"]
    dists[f] = np.sqrt(dx**2 + dz**2)
dist_df = pd.DataFrame(dists)
df["assigned"] = dist_df.idxmin(axis=1, skipna=True)
df["dist_needed"] = dist_df.min(axis=1, skipna=True)

df["fielder_name"] = df.apply(lambda r: r[r["assigned"] + "_Name"] if pd.notna(r["assigned"]) else None, axis=1)
df["fielder_id"] = df.apply(lambda r: r[r["assigned"] + "_Id"] if pd.notna(r["assigned"]) else None, axis=1)
df = df[df["fielder_id"].notna()].copy()
print(f"after requiring an assigned fielder: {len(df):,}")

df["opp_time"] = df["HangTime"] + df["ZoneTime"] - 2.0
df = df[df["opp_time"] > 0.1].copy()
df["ASN"] = df["dist_needed"] / df["opp_time"]

# exclude plays that are really infield catches that leaked into this set
before = len(df)
df = df[~((df["Caught"] == 1) & (df["ASN"] > 34) & (df["Distance"] < 220))].copy()
print(f"dropped {before - len(df)} likely-infield rows; {len(df):,} remain")

fielder_home_bearing = {}
for f in fielders:
    fx = df[f + "_PositionAtReleaseX"]
    fz = df[f + "_PositionAtReleaseZ"]
fx = df.apply(lambda r: r[r["assigned"] + "_PositionAtReleaseX"], axis=1)
fz = df.apply(lambda r: r[r["assigned"] + "_PositionAtReleaseZ"], axis=1)
df["fielder_home_bearing"] = np.degrees(np.arctan2(fz, fx))
diff = (df["Bearing"] - df["fielder_home_bearing"]).abs()
diff = np.minimum(diff, 360 - diff)
df["straight_back"] = diff <= 30

STRAIGHT_BACK_ADJ = 3.56
df["DA_ASN"] = df["ASN"] + np.where(df["straight_back"] & df["ASN"].between(15, 40), STRAIGHT_BACK_ADJ, 0)

# ---------------------------------------------------------------------
# Wall-ball flag via StadiumOutlines
# ---------------------------------------------------------------------
names_map = pd.read_csv(STADIUM_NAMES)
outlines = pd.read_csv(STADIUM_OUTLINES)
fence = outlines[outlines["outfield_fence"] == True]
fence_by_stadium = {sid: g[["x_ft", "y_ft"]].to_numpy() for sid, g in fence.groupby("stadium_id")}

name_to_id = dict(zip(names_map["trackman_stadium"], names_map["stadium_id"]))
df["stadium_id"] = df["Stadium"].map(name_to_id)
df["wall_x"] = df["land_Z"]
df["wall_y"] = df["land_X"]

def wall_dist(row):
    sid = row["stadium_id"]
    pts = fence_by_stadium.get(sid)
    if pts is None or len(pts) == 0:
        return np.nan
    d = np.hypot(pts[:, 0] - row["wall_x"], pts[:, 1] - row["wall_y"])
    return d.min()

has_stadium = df["stadium_id"].notna()
print(f"{has_stadium.sum():,} / {len(df):,} rows have a matched stadium outline")
df["wall_dist_ft"] = np.nan
df.loc[has_stadium, "wall_dist_ft"] = df.loc[has_stadium].apply(wall_dist, axis=1)
df["is_wall_ball"] = df["wall_dist_ft"] <= 8

print(f"wall balls: {df['is_wall_ball'].sum():,} ({df['is_wall_ball'].mean():.1%} of matched)")

df.to_pickle(SCRATCH + "of_processed.pkl")
print("saved processed data")
print(df[["DA_ASN", "Caught", "is_wall_ball"]].describe())
