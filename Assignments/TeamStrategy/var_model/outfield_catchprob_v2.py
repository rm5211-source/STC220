import sqlite3
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DB_PATH = "../../../Data/TM.sqlite"
STADIUM_OUTLINES = "../../../StadiumOutlines/stadium_outlines.csv"
STADIUM_NAMES = "../../../StadiumOutlines/trackman_stadium_names.csv"

t0 = time.time()
conn = sqlite3.connect(DB_PATH)
q = """
SELECT p.Distance, p.Bearing, p.HangTime, p.ZoneTime, p.HitLandingConfidence, p.Stadium,
       p.PlayResult, p.TaggedHitType, p.AutoHitType, p.Date,
       pp.LF_PositionAtReleaseX, pp.LF_PositionAtReleaseZ, pp.LF_Name, pp.LF_Id,
       pp.CF_PositionAtReleaseX, pp.CF_PositionAtReleaseZ, pp.CF_Name, pp.CF_Id,
       pp.RF_PositionAtReleaseX, pp.RF_PositionAtReleaseZ, pp.RF_Name, pp.RF_Id
FROM pitches p JOIN player_positioning pp ON p.PitchUID = pp.PitchUID
WHERE p.Level='D1' AND p.PitchCall='InPlay' AND p.PlayResult != 'HomeRun'
  AND p.Distance IS NOT NULL AND p.Bearing IS NOT NULL
  AND p.HangTime IS NOT NULL AND p.ZoneTime IS NOT NULL
  AND substr(p.Date,1,4) IN ('2024','2025','2026')
  AND (pp.CF_PositionAtReleaseX IS NOT NULL OR pp.LF_PositionAtReleaseX IS NOT NULL OR pp.RF_PositionAtReleaseX IS NOT NULL)
"""
df = pd.read_sql_query(q, conn)
conn.close()
print(f"Pulled {len(df):,} rows in {time.time()-t0:.1f}s")
df["Year"] = df["Date"].str[:4]
df.to_pickle("/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/of_raw.pkl")
print("saved raw pull")
