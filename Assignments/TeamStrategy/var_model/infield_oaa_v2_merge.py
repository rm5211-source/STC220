import sqlite3

import numpy as np
import openpyxl
import pandas as pd

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
IF_SLOPE = 0.0617407338467  # same exact runs-per-out conversion as the original infield model
K_FLOOR = 50.0
CHANCE_FLOOR = 50

df = pd.read_pickle(SCRATCH + "if_processed.pkl")

season = (
    df.groupby(["fielder_id", "fielder_position"])
    .agg(Chances=("Fielded", "size"), ActualOuts=("Fielded", "sum"), OAA=("oaa_play", "sum"))
    .reset_index()
)
# a player can appear at multiple positions -- combine across positions into one season total,
# keep their most-played position for the role tag
player = (
    season.groupby("fielder_id")
    .agg(Chances=("Chances", "sum"), OAA=("OAA", "sum"))
    .reset_index()
)
primary_pos = season.loc[season.groupby("fielder_id")["Chances"].idxmax()].set_index("fielder_id")["fielder_position"]
player["role"] = player["fielder_id"].map(primary_pos)
player = player[player["Chances"] >= CHANCE_FLOOR].copy()

w = player["Chances"] / (player["Chances"] + K_FLOOR)
player["RAR_raw"] = player["OAA"] * IF_SLOPE
player["RAR_shrunk"] = player["RAR_raw"] * w
player["SE_RAR"] = IF_SLOPE * np.sqrt(player["Chances"]) * 0.5

print(f"{len(player)} infielders with {CHANCE_FLOOR}+ chances")
print(player.sort_values("RAR_shrunk", ascending=False).head(10).to_string(index=False))

conn = sqlite3.connect("../../../Synergy.sqlite")
players_tbl = pd.read_sql_query("SELECT player_id, name_full FROM players", conn)
conn.close()
id_to_name = dict(zip(players_tbl["player_id"], players_tbl["name_full"]))
player["name_full"] = player["fielder_id"].map(id_to_name)
player = player[player["name_full"].notna()].copy()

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
        nm = r.get("TrackmanName")
        if not nm or not isinstance(nm, str):
            continue
        out.setdefault(nm.strip(), {"team": r.get("Team"), "nil": r.get(nil_col) or 0})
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

matched = []
for _, r in player.iterrows():
    nm = r["name_full"].strip()
    info = lookup_roster.get(nm) or lookup_old.get(nm) or lookup_new.get(nm)
    if not info or not info["team"]:
        continue
    source = "roster" if nm in lookup_roster else "pool"
    matched.append({
        "id": nm, "name": nm, "team": team_short(info["team"]), "role": r["role"],
        "ip": int(r["Chances"]), "rar": round(float(r["RAR_shrunk"]), 3),
        "se": round(float(r["SE_RAR"]), 3), "nil": int(info["nil"] or 0),
        "source": source, "sharpe": round(r["RAR_shrunk"] / max(r["SE_RAR"], 0.01), 2),
        "zRar": 0.0, "zSharpe": 0.0,
    })

print(f"\nMatched {len(matched)} / {len(player)} infielders to a team")

rars = np.array([p["rar"] for p in matched])
sharpes = np.array([p["sharpe"] for p in matched])
mr, sr = rars.mean(), rars.std()
ms, ss = sharpes.mean(), sharpes.std()
for p in matched:
    p["zRar"] = round((p["rar"] - mr) / sr, 4) if sr > 0 else 0.0
    p["zSharpe"] = round((p["sharpe"] - ms) / ss, 4) if ss > 0 else 0.0

import json
json.dump(matched, open("draft_board_infield_data.json", "w"))
print(f"Saved draft_board_infield_data.json with {len(matched)} entries")
