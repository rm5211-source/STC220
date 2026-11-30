import sqlite3
import time

import numpy as np
import pandas as pd

DB_PATH = "../../../Synergy.sqlite"
SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"

INF_POS = ("1B", "2B", "3B", "SS")
OUT_RESULTS = {"Groundout", "FieldersChoiceOut", "GroundedIntoDoublePlay"}
HIT_RESULTS = {"Single", "Double", "Triple", "FieldError", "FieldersChoice"}

t0 = time.time()
conn = sqlite3.connect(DB_PATH)
q = f"""
SELECT e.event_id, e.game_id, e.plate_appearance_result_label AS result,
       e.landing_x, e.landing_y, e.ground_ball_time_ms, e.contact_impact, e.source_year,
       t.fielder_id, t.fielder_position
FROM events e
JOIN touches t ON e.event_id = t.event_id AND e.game_id = t.game_id
WHERE e.contact_type = 8
  AND t.fielder_position IN ('1B','2B','3B','SS')
  AND t.touch_order = 1
  AND e.landing_x IS NOT NULL AND e.landing_y IS NOT NULL
  AND e.plate_appearance_result_label IN (
    'Groundout','FieldersChoiceOut','GroundedIntoDoublePlay','Single','Double','Triple','FieldError','FieldersChoice'
  )
"""
df = pd.read_sql_query(q, conn)
conn.close()
print(f"Pulled {len(df):,} rows in {time.time()-t0:.1f}s")
df["Fielded"] = df["result"].isin(OUT_RESULTS).astype(int)
print(df["Fielded"].value_counts())
print(df["fielder_position"].value_counts())
print(f"rows with ground_ball_time_ms: {df['ground_ball_time_ms'].notna().sum():,}")
df.to_pickle(SCRATCH + "if_raw.pkl")
print("saved")
