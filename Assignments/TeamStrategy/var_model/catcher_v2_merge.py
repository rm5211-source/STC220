import json

import numpy as np
import openpyxl
import pandas as pd

SCRATCH = "/private/tmp/claude-501/-Users-rebekahmeyers-Documents-STC220/571edd95-2cb6-450d-802d-aafb9d9d4018/scratchpad/"
PITCH_FLOOR = 500
K_FRAME = 500.0
K_THROW = 50.0

framing = pd.read_csv(SCRATCH + "catcher_framing_v2.csv")
throwing = pd.read_csv(SCRATCH + "catcher_throwing_v2.csv")

framing = framing[framing["Pitches"] >= PITCH_FLOOR].copy()
w = framing["Pitches"] / (framing["Pitches"] + K_FRAME)
framing["RAR_framing_shrunk"] = framing["RAR_framing"] * w

throwing_w = throwing["Attempts"] / (throwing["Attempts"] + K_THROW)
throwing["RAR_throwing_shrunk"] = throwing["RAR_throwing"] * throwing_w

combined = framing.merge(throwing[["catcher_id", "Attempts", "RAR_throwing_shrunk"]], on="catcher_id", how="left")
combined["RAR_throwing_shrunk"] = combined["RAR_throwing_shrunk"].fillna(0.0)
combined["Attempts"] = combined["Attempts"].fillna(0)
combined["TotalRAR"] = combined["RAR_framing_shrunk"] + combined["RAR_throwing_shrunk"]
combined["SE_RAR"] = 0.020882771428488576 * np.sqrt(combined["Pitches"]) * 0.3

print(f"{len(combined)} catchers with {PITCH_FLOOR}+ pitches")
print(combined.sort_values("TotalRAR", ascending=False).head(10)
      [["catcher_id", "Pitches", "Attempts", "RAR_framing_shrunk", "RAR_throwing_shrunk", "TotalRAR"]]
      .to_string(index=False))

import sqlite3
conn = sqlite3.connect("../../../Synergy.sqlite")
players_tbl = pd.read_sql_query("SELECT player_id, name_full FROM players", conn)
conn.close()
id_to_name = dict(zip(players_tbl["player_id"], players_tbl["name_full"]))
combined["name_full"] = combined["catcher_id"].map(id_to_name)
combined = combined[combined["name_full"].notna()].copy()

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
for _, r in combined.iterrows():
    nm = r["name_full"].strip()
    info = lookup_roster.get(nm) or lookup_old.get(nm) or lookup_new.get(nm)
    if not info or not info["team"]:
        continue
    source = "roster" if nm in lookup_roster else "pool"
    matched.append({
        "id": nm, "name": nm, "team": team_short(info["team"]), "role": "C",
        "ip": int(r["Pitches"]), "rar": round(float(r["TotalRAR"]), 3),
        "se": round(float(r["SE_RAR"]), 3), "nil": int(info["nil"] or 0),
        "source": source, "sharpe": round(r["TotalRAR"] / max(r["SE_RAR"], 0.01), 2),
        "zRar": 0.0, "zSharpe": 0.0,
    })

best = {}
for p in matched:
    if p["id"] not in best or p["ip"] > best[p["id"]]["ip"]:
        best[p["id"]] = p
matched = list(best.values())

print(f"\nMatched {len(matched)} catchers to a team")

rars = np.array([p["rar"] for p in matched])
sharpes = np.array([p["sharpe"] for p in matched])
mr, sr = rars.mean(), rars.std()
ms, ss = sharpes.mean(), sharpes.std()
for p in matched:
    p["zRar"] = round((p["rar"] - mr) / sr, 4) if sr > 0 else 0.0
    p["zSharpe"] = round((p["sharpe"] - ms) / ss, 4) if ss > 0 else 0.0

json.dump(matched, open("draft_board_catching_data.json", "w"))
print(f"Saved draft_board_catching_data.json with {len(matched)} entries")
