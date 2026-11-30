import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
df = pd.read_pickle(SCRATCH + "of_processed.pkl")
df["DA_ASN_capped"] = df["DA_ASN"].clip(upper=100)


def fit_logistic(x, y):
    X = np.column_stack([np.ones(len(x)), x, x**2])

    def neg_log_lik(beta):
        z = X @ beta
        # stable log(1+exp(z)) via logaddexp
        log1pexp = np.logaddexp(0, z)
        ll = y * z - log1pexp
        return -ll.sum()

    def grad(beta):
        z = X @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return -(X * (y - p)[:, None]).sum(axis=0)

    res = minimize(neg_log_lik, np.array([0.0, -0.1, 0.0]), jac=grad, method="BFGS")
    return res.x, res


def catch_prob(beta, x):
    z = beta[0] + beta[1] * x + beta[2] * x**2
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


nonwall = df[~df["is_wall_ball"].fillna(False)]
wallball = df[df["is_wall_ball"].fillna(False)]
print(f"non-wall n={len(nonwall):,}, wall n={len(wallball):,}")

beta_nonwall, res1 = fit_logistic(nonwall["DA_ASN_capped"].values, nonwall["Caught"].values)
print("non-wall beta:", beta_nonwall, "converged:", res1.success)

beta_wall, res2 = fit_logistic(wallball["DA_ASN_capped"].values, wallball["Caught"].values)
print("wall beta:", beta_wall, "converged:", res2.success)

# sanity check: predicted vs actual by bucket
for name, sub, beta in [("non-wall", nonwall, beta_nonwall), ("wall", wallball, beta_wall)]:
    print(f"\n{name} calibration check:")
    tmp = sub.copy()
    tmp["pred"] = catch_prob(beta, tmp["DA_ASN_capped"].values)
    bins = pd.cut(tmp["DA_ASN_capped"], [0, 10, 20, 25, 30, 35, 40, 50, 100])
    print(tmp.groupby(bins, observed=True)[["Caught", "pred"]].mean())

np.save(SCRATCH + "beta_nonwall.npy", beta_nonwall)
np.save(SCRATCH + "beta_wall.npy", beta_wall)

# Compute per-play OAA and save
df["pred_catch_prob"] = np.where(
    df["is_wall_ball"].fillna(False),
    catch_prob(beta_wall, df["DA_ASN_capped"].values),
    catch_prob(beta_nonwall, df["DA_ASN_capped"].values),
)
df["oaa_play"] = df["Caught"] - df["pred_catch_prob"]

season = (
    df.groupby(["fielder_id", "fielder_name", "Year"])
    .agg(Chances=("Caught", "size"), ActualCatches=("Caught", "sum"),
         ExpectedCatches=("pred_catch_prob", "sum"), OAA=("oaa_play", "sum"))
    .reset_index()
)
season.to_csv("outfield_fielder_rar_v2.csv", index=False)
print(f"\nSaved outfield_fielder_rar_v2.csv, {len(season)} player-seasons")
print(season.sort_values("OAA", ascending=False).head(10).to_string(index=False))
