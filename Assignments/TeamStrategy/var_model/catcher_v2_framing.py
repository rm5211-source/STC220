import sqlite3
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
FRAMING_SLOPE = 0.020882771428488576  # exact, reverse-engineered runs-per-extra-strike (same as before)
THROW_SLOPE = 0.08622546744410102     # exact, reverse-engineered runs-per-CS-above-expected (same as before)

t0 = time.time()
conn = sqlite3.connect("../../../Synergy.sqlite")
q = """
SELECT catcher_id, pitch_px, pitch_pz, pitch_sz_top, pitch_sz_bot, pitch_result_label, game_id, source_year
FROM events
WHERE is_pitch = 1 AND pitch_result_label IN ('Ball','CalledStrike')
  AND pitch_px IS NOT NULL AND pitch_pz IS NOT NULL
  AND pitch_sz_top IS NOT NULL AND pitch_sz_bot IS NOT NULL
  AND catcher_id IS NOT NULL
"""
df = pd.read_sql_query(q, conn)
print(f"Pulled {len(df):,} take pitches in {time.time()-t0:.1f}s")

df["is_strike"] = (df["pitch_result_label"] == "CalledStrike").astype(int)
# normalize vertical location to each batter's own strike zone (0=bottom, 1=top)
df["pz_norm"] = (df["pitch_pz"] - df["pitch_sz_bot"]) / (df["pitch_sz_top"] - df["pitch_sz_bot"])
df = df[df["pz_norm"].between(-1.5, 2.5)].copy()

X = np.column_stack([np.ones(len(df)), df["pitch_px"], df["pitch_px"]**2,
                      df["pz_norm"], df["pz_norm"]**2])
y = df["is_strike"].values


def neg_log_lik(beta):
    z = X @ beta
    return -(y * z - np.logaddexp(0, z)).sum()


def grad(beta):
    z = X @ beta
    p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    return -(X * (y - p)[:, None]).sum(axis=0)


res = minimize(neg_log_lik, np.array([1.0, 0.0, -1.0, 0.0, -1.0]), jac=grad, method="BFGS")
beta = res.x
print("beta:", beta, "converged:", res.success)

z = X @ beta
df["pred_strike"] = 1 / (1 + np.exp(-np.clip(z, -30, 30)))

print("\nCalibration by px bucket (near-center pz_norm 0.3-0.7):")
near_mid = df["pz_norm"].between(0.3, 0.7)
bins = pd.cut(df.loc[near_mid, "pitch_px"], [-2, -1, -0.5, 0, 0.5, 1, 2])
print(df.loc[near_mid].groupby(bins, observed=True)[["is_strike", "pred_strike"]].mean())

df["extra_strike"] = df["is_strike"] - df["pred_strike"]
framing = (
    df.groupby("catcher_id")
    .agg(Pitches=("is_strike", "size"), ExtraStrikes=("extra_strike", "sum"))
    .reset_index()
)
framing["RAR_framing"] = framing["ExtraStrikes"] * FRAMING_SLOPE
framing.to_csv(SCRATCH + "catcher_framing_v2.csv", index=False)
print(f"\n{len(framing)} catchers with framing data")
print(framing.sort_values("RAR_framing", ascending=False).head(10).to_string(index=False))

# ---------------------------------------------------------------------
# Steal suppression (rSB)
# ---------------------------------------------------------------------
t0 = time.time()
q2 = """
SELECT e.catcher_id, m.run_kind_label, e.game_id, e.source_year
FROM movements m JOIN events e ON m.event_id = e.event_id AND m.game_id = e.game_id
WHERE m.run_kind_label IN ('StolenBase','CaughtStealing') AND e.catcher_id IS NOT NULL
"""
sb = pd.read_sql_query(q2, conn)
conn.close()
print(f"\nPulled {len(sb):,} steal attempts in {time.time()-t0:.1f}s")

sb["caught"] = (sb["run_kind_label"] == "CaughtStealing").astype(int)
league_cs_rate = sb["caught"].mean()
print(f"League CS rate: {league_cs_rate:.3f}")

throwing = (
    sb.groupby("catcher_id")
    .agg(Attempts=("caught", "size"), ActualCaught=("caught", "sum"))
    .reset_index()
)
throwing["ExpectedCaught"] = throwing["Attempts"] * league_cs_rate
throwing["CSAboveExpected"] = throwing["ActualCaught"] - throwing["ExpectedCaught"]
throwing["RAR_throwing"] = throwing["CSAboveExpected"] * THROW_SLOPE
throwing.to_csv(SCRATCH + "catcher_throwing_v2.csv", index=False)
print(f"{len(throwing)} catchers with throwing data")
print(throwing.sort_values("RAR_throwing", ascending=False).head(10).to_string(index=False))
