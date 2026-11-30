"""
Expected-stats (xOBP/xSLG) model, built in response to Adam's warning about
valuing hitters off actual OPS-style outcomes alone (see his xJOPS+ Medium
article). Approach: fit P(Out/1B/2B/3B/HR | ExitSpeed, Angle, Direction) on
every real D1 batted ball, then apply each hitter's OWN model probabilities
to their OWN batted balls to get an expected (luck-neutral) OBP/SLG line,
instead of their actual (possibly small-sample-lucky) one.
"""
import sqlite3
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
CLASSES = ["Out", "Single", "Double", "Triple", "HomeRun"]  # Out is reference class


def normalize_play_result(series):
    return series.str.strip().replace({
        "SIngle": "Single", "Single ": "Single", "Homerun": "HomeRun",
        "error": "Error", "Error ": "Error", "Sacrificie": "Sacrifice",
        "Sacrifice ": "Sacrifice", "sacrifice": "Sacrifice", "Out ": "Out", "OUt": "Out",
    })


t0 = time.time()
conn = sqlite3.connect("../../Data/TM.sqlite")
q = """
SELECT BatterId, PlayResult, ExitSpeed, Angle, Direction, Date
FROM pitches
WHERE PitchCall = 'InPlay' AND Level = 'D1'
  AND ExitSpeed IS NOT NULL AND Angle IS NOT NULL AND Direction IS NOT NULL
  AND BatterId IS NOT NULL
"""
df = pd.read_sql_query(q, conn)
conn.close()
print(f"Pulled {len(df):,} D1 batted balls in {time.time()-t0:.1f}s")

df["PlayResult"] = normalize_play_result(df["PlayResult"])
df["Year"] = df["Date"].str[:4]

# Collapse to the 5 outcome classes; Out/Error/FieldersChoice all = "Out" (0 bases).
# Sacrifice (bunts/intentional) and anything unresolved dropped -- different swing intent.
label_map = {"Out": "Out", "Error": "Out", "FieldersChoice": "Out",
             "Single": "Single", "Double": "Double", "Triple": "Triple", "HomeRun": "HomeRun"}
df["Outcome"] = df["PlayResult"].map(label_map)
df = df.dropna(subset=["Outcome"]).copy()
print(f"{len(df):,} batted balls after dropping Sacrifice/unresolved")
print(df["Outcome"].value_counts())

# ---------------------------------------------------------------------
# Fit multinomial ("softmax") logistic regression, degree-2 features on
# (ExitSpeed, Angle, Direction) -- same family of model as every other
# probability surface in this project, just extended to 5 classes.
# ---------------------------------------------------------------------
ev = df["ExitSpeed"].values
la = df["Angle"].values
di = df["Direction"].values

# standardize inputs for numerical stability
ev_m, ev_s = ev.mean(), ev.std()
la_m, la_s = la.mean(), la.std()
di_m, di_s = di.mean(), di.std()
ev_z = (ev - ev_m) / ev_s
la_z = (la - la_m) / la_s
di_z = (di - di_m) / di_s

X = np.column_stack([
    np.ones(len(df)), ev_z, la_z, di_z,
    ev_z**2, la_z**2, di_z**2,
    ev_z*la_z, ev_z*di_z, la_z*di_z,
])
n_feat = X.shape[1]
n_class = len(CLASSES)  # includes reference "Out" class, held at 0

y_idx = df["Outcome"].map({c: i for i, c in enumerate(CLASSES)}).values

print(f"\nFitting multinomial logistic: {len(df):,} rows, {n_feat} features x {n_class-1} non-reference classes")


def softmax_nll_grad(beta_flat):
    beta = beta_flat.reshape(n_class - 1, n_feat)  # rows = Single/Double/Triple/HomeRun vs Out
    scores = X @ beta.T  # (n, n_class-1)
    scores_full = np.column_stack([np.zeros(len(X)), scores])  # Out = 0 reference
    m = scores_full.max(axis=1, keepdims=True)
    logsumexp = m[:, 0] + np.log(np.exp(scores_full - m).sum(axis=1))
    nll = (logsumexp - scores_full[np.arange(len(X)), y_idx]).sum()

    probs = np.exp(scores_full - logsumexp[:, None])
    y_onehot = np.zeros_like(probs)
    y_onehot[np.arange(len(X)), y_idx] = 1
    grad_full = (probs - y_onehot).T @ X  # (n_class, n_feat)
    grad = grad_full[1:].flatten()  # drop reference class row
    return nll, grad


beta0 = np.zeros((n_class - 1) * n_feat)
t0 = time.time()
res = minimize(softmax_nll_grad, beta0, jac=True, method="L-BFGS-B",
                options={"maxiter": 500})
print(f"Converged: {res.success}, nll={res.fun:.1f}, in {time.time()-t0:.1f}s")
beta = res.x.reshape(n_class - 1, n_feat)

np.save(SCRATCH + "xstats_beta.npy", beta)
np.save(SCRATCH + "xstats_scaler.npy", np.array([ev_m, ev_s, la_m, la_s, di_m, di_s]))


def predict_proba(ev_raw, la_raw, di_raw):
    ev_z = (ev_raw - ev_m) / ev_s
    la_z = (la_raw - la_m) / la_s
    di_z = (di_raw - di_m) / di_s
    Xp = np.column_stack([
        np.ones(len(ev_z)), ev_z, la_z, di_z,
        ev_z**2, la_z**2, di_z**2,
        ev_z*la_z, ev_z*di_z, la_z*di_z,
    ])
    scores = Xp @ beta.T
    scores_full = np.column_stack([np.zeros(len(Xp)), scores])
    m = scores_full.max(axis=1, keepdims=True)
    probs = np.exp(scores_full - m)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs  # columns = CLASSES order


# ---------------------------------------------------------------------
# Calibration check: bin by predicted P(Hit) and P(HomeRun), compare to
# actual rate in each bin.
# ---------------------------------------------------------------------
probs = predict_proba(ev, la, di)
p_hit = probs[:, 1:].sum(axis=1)
p_hr = probs[:, 4]
actual_hit = (y_idx != 0).astype(float)
actual_hr = (y_idx == 4).astype(float)

print("\nCalibration: P(hit) decile vs actual hit rate")
bins = pd.qcut(p_hit, 10, duplicates="drop")
cal = pd.DataFrame({"p_hit": p_hit, "actual_hit": actual_hit, "bin": bins})
print(cal.groupby("bin", observed=True).agg(pred=("p_hit", "mean"), actual=("actual_hit", "mean"), n=("actual_hit", "size")))

print("\nCalibration: P(HR) decile vs actual HR rate")
bins_hr = pd.qcut(p_hr, 10, duplicates="drop")
cal_hr = pd.DataFrame({"p_hr": p_hr, "actual_hr": actual_hr, "bin": bins_hr})
print(cal_hr.groupby("bin", observed=True).agg(pred=("p_hr", "mean"), actual=("actual_hr", "mean"), n=("actual_hr", "size")))

df_out = df[["BatterId", "Year", "ExitSpeed", "Angle", "Direction"]].copy()
for i, c in enumerate(CLASSES):
    df_out[f"p_{c}"] = probs[:, i]
df_out.to_csv(SCRATCH + "xstats_bip_probs.csv", index=False)
print(f"\nSaved {len(df_out):,} scored batted balls to {SCRATCH}xstats_bip_probs.csv")
