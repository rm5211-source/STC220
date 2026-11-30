import json

import numpy as np
import openpyxl
import pandas as pd

OF_SLOPE = 0.0610054585438813  # exact, reverse-engineered runs-per-OAA conversion (same as before)
K_FLOOR = 50.0
CHANCE_FLOOR = 50

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
season = pd.read_csv("outfield_fielder_rar_v2.csv")
primary_pos = pd.read_csv(SCRATCH + "of_primary_position.csv").set_index("fielder_id")["assigned"].to_dict()

player = (
    season.groupby("fielder_id")
    .agg(fielder_name=("fielder_name", "first"), Chances=("Chances", "sum"), OAA=("OAA", "sum"))
    .reset_index()
)
player = player[player["Chances"] >= CHANCE_FLOOR].copy()
w = player["Chances"] / (player["Chances"] + K_FLOOR)
player["RAR_raw"] = player["OAA"] * OF_SLOPE
player["RAR_shrunk"] = player["RAR_raw"] * w  # shrink toward 0 (average defender)
player["SE_RAR"] = OF_SLOPE * np.sqrt(player["Chances"]) * 0.5  # binomial-ish SE on OAA, same scale conversion

print(f"{len(player)} players with {CHANCE_FLOOR}+ outfield chances, 2024-2026 combined")
print(player.sort_values("RAR_shrunk", ascending=False).head(10).to_string(index=False))

# ---------------------------------------------------------------------
# Name-match to current roster + Pool_2024_25 + Pool_2026 for team/NIL/role.
# ---------------------------------------------------------------------
wb = openpyxl.load_workbook("../../../FictionalSEC2026_updated.xlsx", read_only=True, data_only=True)

def sheet_to_df(name):
    ws = wb[name]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])

all2026 = sheet_to_df("All2026")
pool_old = sheet_to_df("Pool_2024_25")
pool_new = sheet_to_df("Pool_2026")

def build_lookup(df_src, nil_col="NIL"):
    out = {}
    for _, r in df_src.iterrows():
        bid = r.get("TrackmanBatterID")
        nm = r.get("TrackmanName")
        if pd.isna(bid) or not nm:
            continue
        out.setdefault(int(bid), {"team": r.get("Team"), "nil": r.get(nil_col) or 0,
                                   "positions": r.get("PositionsPlayed"), "name": nm})
    return out

lookup_roster = build_lookup(all2026)
lookup_old = build_lookup(pool_old)
lookup_new = build_lookup(pool_new)

TEAM_SHORT = {
    "University of Georgia": "Georgia", "Louisiana State University": "Louisiana State",
    "Texas A&M University": "Texas A&M", "University of Tennessee": "Tennessee",
    "University of Alabama": "Alabama", "University of Arkansas": "Arkansas",
    "Auburn University": "Auburn", "University of Florida": "Florida",
    "University of Kentucky": "Kentucky", "Mississippi State University": "Mississippi State",
    "University of Missouri": "Missouri", "University of Oklahoma": "Oklahoma",
    "University of Mississippi": "Ole Miss", "University of South Carolina": "South Carolina",
    "University of Texas": "Texas", "Vanderbilt University": "Vanderbilt",
}

def team_short(team):
    if not team:
        return None
    return TEAM_SHORT.get(team, team.replace(" University", "").replace("University of ", ""))

OF_MAP = {"LF": "OF", "CF": "OF", "RF": "OF"}  # all collapse to the single "OF" category this domain uses

matched, unmatched = [], []
for _, r in player.iterrows():
    try:
        fid = int(float(r["fielder_id"]))
    except (TypeError, ValueError):
        unmatched.append(r["fielder_name"])
        continue
    info = lookup_roster.get(fid) or lookup_old.get(fid) or lookup_new.get(fid)
    if not info or not info["team"]:
        unmatched.append(r["fielder_name"])
        continue
    nm = info["name"]
    source = "roster" if fid in lookup_roster else "pool"
    pos = primary_pos.get(r["fielder_id"], "CF")
    matched.append({
        "id": str(fid), "name": nm, "team": team_short(info["team"]), "role": pos,
        "ip": int(r["Chances"]), "rar": round(float(r["RAR_shrunk"]), 3),
        "se": round(float(r["SE_RAR"]), 3), "nil": int(info["nil"] or 0),
        "source": source, "sharpe": round(r["RAR_shrunk"] / max(r["SE_RAR"], 0.01), 2),
        "zRar": 0.0, "zSharpe": 0.0,
    })

print(f"\nMatched {len(matched)} / {len(player)} players to a team ({len(unmatched)} unmatched by name)")

rars = np.array([p["rar"] for p in matched])
sharpes = np.array([p["sharpe"] for p in matched])
mr, sr = rars.mean(), rars.std()
ms, ss = sharpes.mean(), sharpes.std()
for p in matched:
    p["zRar"] = round((p["rar"] - mr) / sr, 4) if sr > 0 else 0.0
    p["zSharpe"] = round((p["sharpe"] - ms) / ss, 4) if ss > 0 else 0.0

json.dump(matched, open("draft_board_outfield_data.json", "w"))
print(f"Saved draft_board_outfield_data.json with {len(matched)} entries (replaces old 123-entry pool)")
