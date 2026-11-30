import json

import numpy as np
import pandas as pd

PIT_SET = {"SP", "RP", "CP"}
HIT_CATS = {"C", "1B", "2B", "3B", "SS", "OF", "DH"}
OF_MAP = {"LF": "OF", "CF": "OF", "RF": "OF"}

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


def parse_positions(pos_str):
    """Return list of (label, pct) sorted descending, from a string like 'SS 100%' or '2B 75% / SS 25%'."""
    if not pos_str or not isinstance(pos_str, str):
        return []
    out = []
    for part in pos_str.split("/"):
        part = part.strip()
        if not part:
            continue
        bits = part.rsplit(" ", 1)
        if len(bits) != 2:
            continue
        label, pct = bits[0].strip(), bits[1].strip().rstrip("%")
        try:
            out.append((label, float(pct)))
        except ValueError:
            continue
    return sorted(out, key=lambda x: -x[1])


def hitting_role_info(pos_str):
    parsed = parse_positions(pos_str)
    non_pit = [(OF_MAP.get(l, l), p) for l, p in parsed if l not in PIT_SET]
    non_pit = [(l, p) for l, p in non_pit if l in HIT_CATS]
    also_pitches = any(l in PIT_SET for l, p in parsed)
    role = non_pit[0][0] if non_pit else "DH"
    second = None
    for l, p in non_pit[1:]:
        if l != role and p >= 20:
            second = l
            break
    if not second:
        for l, p in parsed:
            if l in PIT_SET and p >= 20:
                second = l
                break
    return role, second, also_pitches


def pitching_role_info(pos_str):
    parsed = parse_positions(pos_str)
    pit_only = [(l, p) for l, p in parsed if l in PIT_SET]
    role = "Starter" if pit_only and pit_only[0][0] == "SP" else "Reliever"
    also_hits = any(l not in PIT_SET for l, p in parsed)
    second = None
    for l, p in parsed:
        mapped = OF_MAP.get(l, l)
        if mapped in HIT_CATS and p >= 20:
            second = mapped
            break
    return role, second, also_hits


def team_short(team):
    return TEAM_SHORT.get(team, team.replace(" University", "").replace("University of ", ""))


def recompute_z(pool, key_rar="rar", key_sharpe="sharpe"):
    rars = np.array([p[key_rar] for p in pool], dtype=float)
    sharpes = np.array([p[key_sharpe] for p in pool], dtype=float)
    mr, sr = rars.mean(), rars.std()
    ms, ss = sharpes.mean(), sharpes.std()
    for p in pool:
        p["zRar"] = round((p[key_rar] - mr) / sr, 4) if sr > 0 else 0.0
        p["zSharpe"] = round((p[key_sharpe] - ms) / ss, 4) if ss > 0 else 0.0


# ---------------------------------------------------------------------
# Hitters
# ---------------------------------------------------------------------
hit_new = pd.read_csv("pool_2026_hitters_rar.csv")
existing_hit = json.load(open("draft_board_hitters_data.json"))
existing_ids = {str(p["id"]) for p in existing_hit}

added_hit = 0
for _, r in hit_new.iterrows():
    pid = str(int(r["TrackmanBatterID"]))
    if pid in existing_ids:
        continue  # already present (shouldn't happen -- new pool is post-cut/portal departures)
    role, second, also_pitches = hitting_role_info(r.get("PositionsPlayed"))
    rar = round(float(r["RAR_shrunk"]), 3)
    se = round(float(r["SE_RAR"]), 3) if r["SE_RAR"] and r["SE_RAR"] > 0 else 0.1
    entry = {
        "id": pid,
        "name": r["NCAAName"],
        "team": team_short(r["Team"]),
        "role": role,
        "secondPos": second,
        "alsoPitches": bool(also_pitches),
        "pa": int(r["PA"]),
        "rar": rar,
        "se": se,
        "nil": int(r["NIL"]) if pd.notna(r["NIL"]) else 0,
        "source": "pool",
        "sharpe": round(rar / se, 2),
        "zRar": 0.0, "zSharpe": 0.0,
        "redundancy": None, "novelty": None, "closestHeld": None, "why": None,
    }
    existing_hit.append(entry)
    added_hit += 1

recompute_z(existing_hit)
json.dump(existing_hit, open("draft_board_hitters_data.json", "w"), indent=None)
print(f"Hitting pool: added {added_hit} new players, total now {len(existing_hit)}")

# ---------------------------------------------------------------------
# Pitchers
# ---------------------------------------------------------------------
pit_new = pd.read_csv("pool_2026_pitchers_rar.csv")
existing_pit = json.load(open("draft_board_data.json"))
existing_pids = {str(p["id"]) for p in existing_pit}

added_pit = 0
for _, r in pit_new.iterrows():
    pid = str(int(r["TrackmanPitcherID"]))
    if pid in existing_pids:
        continue
    role, second, also_hits = pitching_role_info(r.get("PositionsPlayed"))
    rar = round(float(r["RAR_shrunk"]), 3)
    se = round(float(r["SE_RAR"]), 3) if r["SE_RAR"] and r["SE_RAR"] > 0 else 0.1
    entry = {
        "id": pid,
        "name": r["NCAAName"],
        "team": team_short(r["Team"]),
        "role": role,
        "ip": round(float(r["IP"]), 1),
        "rar": rar,
        "se": se,
        "nil": int(r["NIL"]) if pd.notna(r["NIL"]) else 0,
        "source": "pool",
        "sharpe": round(rar / se, 2),
        "zRar": 0.0, "zSharpe": 0.0,
        "redundancy": None, "novelty": None, "closestHeld": None, "why": None,
        "secondPos": second, "alsoHits": bool(also_hits),
    }
    existing_pit.append(entry)
    added_pit += 1

recompute_z(existing_pit)
json.dump(existing_pit, open("draft_board_data.json", "w"), indent=None)
print(f"Pitching pool: added {added_pit} new players, total now {len(existing_pit)}")
