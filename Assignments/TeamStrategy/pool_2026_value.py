import numpy as np
import pandas as pd

hit = pd.read_csv("pool_2026_hitters_board.csv")
pit = pd.read_csv("pool_2026_pitchers_board.csv")

hit["logNIL"] = np.log1p(hit["NIL"])
slope, intercept = np.polyfit(hit["logNIL"], hit["ShrunkJOPS+"], 1)
hit["PredictedJOPS+"] = slope * hit["logNIL"] + intercept
hit["ValueResidual"] = hit["ShrunkJOPS+"] - hit["PredictedJOPS+"]

pit["logNIL"] = np.log1p(pit["NIL"])
slope_p, intercept_p = np.polyfit(pit["logNIL"], pit["ShrunkTBIP-"], 1)
pit["PredictedTBIP-"] = slope_p * pit["logNIL"] + intercept_p
pit["ValueResidual"] = pit["PredictedTBIP-"] - pit["ShrunkTBIP-"]

hit = hit.sort_values("ValueResidual", ascending=False)
pit = pit.sort_values("ValueResidual", ascending=False)

pd.set_option("display.width", 160)
print("=== Top 10 hitters by VALUE (ShrunkJOPS+ above what their NIL predicts), real 2026 pool ===")
print(hit[["NCAAName", "Team", "RosterPosition", "PA", "NIL", "ShrunkJOPS+", "PredictedJOPS+", "ValueResidual", "Entry"]]
      .head(10).round(1).to_string(index=False))

print("\n=== Top 10 pitchers by VALUE (ShrunkTBIP- better than what their NIL predicts), real 2026 pool ===")
print(pit[["NCAAName", "Team", "PositionsPlayed", "IP", "NIL", "ShrunkTBIP-", "PredictedTBIP-", "ValueResidual", "Entry"]]
      .head(10).round(1).to_string(index=False))

hit.to_csv("pool_2026_hitters_value.csv", index=False)
pit.to_csv("pool_2026_pitchers_value.csv", index=False)
print("\nSaved: pool_2026_hitters_value.csv, pool_2026_pitchers_value.csv")
print(f"\nHitter regression: ShrunkJOPS+ = {slope:.3f} * logNIL + {intercept:.2f}")
print(f"Pitcher regression: ShrunkTBIP- = {slope_p:.3f} * logNIL + {intercept_p:.2f}")
