"""
Real RE24-based linear weights, built from our own play-by-play (Synergy.sqlite),
in response to Adam's warning about basing RAR "solely on OPS." SLG treats a HR
as worth exactly 4x a single (literal total bases); OBP treats a walk the same
as a hit for reaching base. Neither is the TRUE run value of that event. This
script derives the real run value of each outcome from actual base-out state
transitions (classic Tom Tango RE24 method), then compares the implied
HR-vs-single ratio to what SLG assumes.
"""
import sqlite3
import time

import numpy as np
import pandas as pd

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"

t0 = time.time()
conn = sqlite3.connect("../../Synergy.sqlite")
q = """
SELECT game_id, inning, inning_top, event_num_in_game, base_state, prev_outs,
       base_state_after, outs, runs_scored_on_event, plate_appearance_result_label,
       batter_id, source_year
FROM events
WHERE is_last_event_in_pa = 1 AND base_state IS NOT NULL AND prev_outs IS NOT NULL
"""
df = pd.read_sql_query(q, conn)
conn.close()
print(f"Pulled {len(df):,} plate-appearance-ending events in {time.time()-t0:.1f}s")
print(df["plate_appearance_result_label"].value_counts().head(20))

df = df.sort_values(["game_id", "inning", "inning_top", "event_num_in_game"]).reset_index(drop=True)

# "future_runs" = runs scored from THIS event onward (inclusive) to the end of
# the half-inning -- a reverse cumulative sum within each (game, inning, side) group.
df["runs_scored_on_event"] = df["runs_scored_on_event"].fillna(0)
grp = df.groupby(["game_id", "inning", "inning_top"], sort=False)["runs_scored_on_event"]
df["future_runs"] = grp.transform(lambda s: s[::-1].cumsum()[::-1])

# ---------------------------------------------------------------------
# RE(state) = average future runs starting from (base_state, prev_outs).
# ---------------------------------------------------------------------
re_table = df.groupby(["base_state", "prev_outs"])["future_runs"].agg(["mean", "size"])
re_table = re_table.rename(columns={"mean": "RE", "size": "n"})
print("\nRun Expectancy matrix (base_state x outs):")
print(re_table.sort_values(["base_state", "prev_outs"]).to_string())

re_lookup = re_table["RE"].to_dict()


def re_of(base_state, outs):
    if outs >= 3:
        return 0.0
    return re_lookup.get((base_state, outs), np.nan)


df["RE_before"] = [re_lookup.get((bs, o), np.nan) for bs, o in zip(df["base_state"], df["prev_outs"])]
df["RE_after"] = [re_of(bs, o) for bs, o in zip(df["base_state_after"], df["outs"])]
df["run_value"] = (df["RE_after"] + df["runs_scored_on_event"]) - df["RE_before"]

# ---------------------------------------------------------------------
# Linear weight per outcome type = average run_value across all real
# instances of that outcome, weighted by how often it actually happened.
# ---------------------------------------------------------------------
KEEP = ["Single", "Double", "Triple", "HomeRun", "Walk", "HitByPitch",
        "Strikeout", "Groundout", "Flyout", "Popout", "Lineout",
        "FieldersChoiceOut", "FieldError", "GroundedIntoDoublePlay",
        "SacrificeFly", "SacrificeBunt"]
lw = df[df["plate_appearance_result_label"].isin(KEEP)].groupby("plate_appearance_result_label")["run_value"].agg(["mean", "size"])
lw = lw.rename(columns={"mean": "LinearWeight", "size": "n"}).sort_values("LinearWeight", ascending=False)
pd.set_option("display.width", 120)
print("\nReal empirical linear weights (runs value per event, our own data):")
print(lw.round(4).to_string())

hr_w = lw.loc["HomeRun", "LinearWeight"]
single_w = lw.loc["Single", "LinearWeight"]
print(f"\nHR run value = {hr_w:.3f}, Single run value = {single_w:.3f}  "
      f"-> HR is {hr_w/single_w:.2f}x a single in TRUE run value (SLG assumes exactly 4.00x)")

lw.to_csv(SCRATCH + "linear_weights.csv")
re_table.to_csv(SCRATCH + "re24_matrix.csv")
df[["batter_id", "plate_appearance_result_label", "run_value", "source_year"]].to_csv(
    SCRATCH + "pa_run_values.csv", index=False)
print(f"\nSaved linear_weights.csv, re24_matrix.csv, pa_run_values.csv to {SCRATCH}")
