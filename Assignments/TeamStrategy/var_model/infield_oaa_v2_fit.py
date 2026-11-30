import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
df = pd.read_pickle(SCRATCH + "if_raw.pkl")
df = df[df["ground_ball_time_ms"].notna()].copy()
print(f"{len(df):,} rows with timing data")

# Fixed typical infield starting positions (landing_x/landing_y frame: x = sideways,
# + toward 1B/RF side; y = depth toward CF). Standard college/MLB infield depth.
FIXED_POS = {
    "1B": (75, 68), "2B": (45, 130), "3B": (-75, 68), "SS": (-45, 130),
}
df["pos_x"] = df["fielder_position"].map(lambda p: FIXED_POS[p][0])
df["pos_y"] = df["fielder_position"].map(lambda p: FIXED_POS[p][1])
df["dist_needed"] = np.sqrt((df["landing_x"] - df["pos_x"])**2 + (df["landing_y"] - df["pos_y"])**2)
df["time_s"] = df["ground_ball_time_ms"] / 1000.0
df = df[df["time_s"] > 0.05].copy()
df["SpeedNeeded"] = df["dist_needed"] / df["time_s"]

print(df["SpeedNeeded"].describe())
print()
print("Fielded rate by SpeedNeeded bucket:")
for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 1000)]:
    m = df["SpeedNeeded"].between(lo, hi)
    print(f"{lo}-{hi}: n={m.sum()}, fielded_rate={df.loc[m,'Fielded'].mean():.3f}")

df["SN_capped"] = df["SpeedNeeded"].clip(upper=80)


def fit_logistic(x, y):
    X = np.column_stack([np.ones(len(x)), x, x**2])

    def neg_log_lik(beta):
        z = X @ beta
        return -(y * z - np.logaddexp(0, z)).sum()

    def grad(beta):
        z = X @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return -(X * (y - p)[:, None]).sum(axis=0)

    res = minimize(neg_log_lik, np.array([2.0, -0.1, 0.0]), jac=grad, method="BFGS")
    return res.x, res


beta, res = fit_logistic(df["SN_capped"].values, df["Fielded"].values)
print("\nbeta:", beta, "converged:", res.success)


def fielded_prob(b, x):
    z = b[0] + b[1] * x + b[2] * x**2
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


df["pred"] = fielded_prob(beta, df["SN_capped"].values)
print("\nCalibration:")
bins = pd.cut(df["SN_capped"], [0, 5, 10, 15, 20, 25, 30, 40, 80])
print(df.groupby(bins, observed=True)[["Fielded", "pred"]].mean())

np.save(SCRATCH + "if_beta.npy", beta)
df["oaa_play"] = df["Fielded"] - df["pred"]
df.to_pickle(SCRATCH + "if_processed.pkl")
print("\nsaved processed infield data")
