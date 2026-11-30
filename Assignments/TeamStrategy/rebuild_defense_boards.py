"""
Rebuild the Infield D, Outfield D and Catching D boards so EVERY available player who
plays those positions appears (Nov 30 2026).

Before: 50-chance / 500-pitch floors and name-only matching left 65 infielders, 82
outfielders and 11 catchers from the available pool off the boards, and Vanderbilt's
own kept players (Mancini, Rigdon, Barczi, ...) were listed as draftable.

Inputs (per-play model output, all 2024-2026 seasons combined, as before):
  Outfield  outfield_fielder_rar_v2.csv           (TrackMan fielder ids; per season)
  Infield   defense_work/if_processed.pkl          (from infield_oaa_v2.py + _fit.py)
  Catching  defense_work/catcher_framing_v2.csv,
            defense_work/catcher_throwing_v2.csv   (from catcher_v2_framing.py)
These reproduce the previous boards exactly (143/143, 165/165, 79/79, max error 0.0005).

Valuation is unchanged except that there is no floor:
  OF / IF  RAR = OAA x runs-per-out x w,  w = chances / (chances + 50);  SE = slope x 0.5 x sqrt(chances)
  C        RAR = framing x w(500 pitches) + throwing x w(50 attempts);   SE = 0.02088 x 0.3 x sqrt(pitches)
  A player with no tracked chances shows RAR 0, flagged dataSource = "none".

Who is on each board:
  every available player (Pool_2024_25 + Pool_2026 + Transferred2026 + Cut2026) whose
  workbook PositionsPlayed includes that group OR who has data there, plus other teams'
  current 2026 players (All2026, source "roster") on the same rule. Vanderbilt's own
  current players are NOT draft targets and are left off.
Synergy players are matched by name; when a name belongs to 2+ Synergy players, the one
whose team (from Synergy events) matches the workbook team is used.
"""
import json
import os
import re
import shutil
import sqlite3

import numpy as np
import pandas as pd

ROOT = "../../"
VM = "var_model/"
OF_SLOPE, IF_SLOPE = 0.0610054585438813, 0.0617407338467
FR_SLOPE = 0.020882771428488576
K_DEF, K_FRAME, K_THROW = 50.0, 500.0, 50.0
GROUPS = {"infield": {"1B", "2B", "3B", "SS"}, "outfield": {"LF", "CF", "RF"}, "catching": {"C"}}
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


def norm(s):
    s = str(s)
    if "," in s:
        last, first = s.split(",", 1)
        s = first + " " + last
    return re.sub(r"[^a-z]", "", s.lower())


def as_id(v):
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return None


def team_short(t):
    return TEAM_SHORT.get(t, str(t).replace(" University", "").replace("University of ", ""))


def positions(pos):
    out = []
    if isinstance(pos, str):
        for part in pos.split("/"):
            bits = part.strip().rsplit(" ", 1)
            if len(bits) == 2:
                try:
                    out.append((bits[0].strip(), float(bits[1].rstrip("%"))))
                except ValueError:
                    pass
    return sorted(out, key=lambda x: -x[1])


# ------------------------------------------------------------------ people
xl = pd.ExcelFile(ROOT + "FictionalSEC2026_updated.xlsx")
avail = pd.concat([xl.parse(s).assign(source="pool") for s in
                   ["Pool_2024_25", "Pool_2026", "Transferred2026", "Cut2026"]], ignore_index=True)
avail = avail.sort_values("Season", ascending=False, kind="stable")
avail = avail.drop_duplicates(subset=["NCAAName", "Team"])
cur = xl.parse("All2026").assign(source="roster")
cur = cur[cur["Team"] != "Vanderbilt University"]  # our own players are not draft targets
cur = cur[cur["NCAAName"].notna()]
cur = cur[~cur["NCAAName"].map(norm).isin(set(avail["NCAAName"].map(norm)))]
people = pd.concat([avail, cur], ignore_index=True)
for c in ("NIL",):
    people[c] = pd.to_numeric(people[c], errors="coerce").fillna(0)
print(f"People considered: {len(avail)} available + {len(cur)} other-team current")

# ------------------------------------------------------------------ Synergy identity + teams
con = sqlite3.connect(ROOT + "Synergy.sqlite")
spl = pd.read_sql("SELECT player_id, name_full FROM players", con)
teams = dict(pd.read_sql("SELECT team_id, name FROM teams", con).values)
bt = pd.read_sql("SELECT DISTINCT batter_id pid, batter_team_id tid FROM events WHERE batter_id IS NOT NULL", con)
ct = pd.read_sql("SELECT DISTINCT catcher_id pid, pitcher_team_id tid FROM events WHERE catcher_id IS NOT NULL", con)
ft = pd.read_sql("""SELECT DISTINCT t.fielder_id pid, e.pitcher_team_id tid
                    FROM touches t JOIN events e ON e.event_id = t.event_id WHERE t.fielder_id IS NOT NULL""", con)
con.close()
team_sets = pd.concat([bt, ct, ft]).assign(t=lambda d: d["tid"].map(teams)).groupby("pid")["t"].agg(set).to_dict()
syn_by_name = spl.assign(k=spl["name_full"].map(norm)).groupby("k")["player_id"].agg(list).to_dict()
syn_name = dict(spl.values)
collisions = []


def synergy_id(row, has_data):
    """Synergy player_id for this person, using team to break name collisions."""
    cands = []
    for nm in (row.get("SynergyName"), row.get("TrackmanName"), row.get("NCAAName")):
        if isinstance(nm, str):
            cands = syn_by_name.get(norm(nm), [])
            if cands:
                break
    if len(cands) <= 1:
        return cands[0] if cands else None
    same = [c for c in cands if row["Team"] in team_sets.get(c, set())]
    if len(same) == 1:
        collisions.append((row["NCAAName"], len(cands), "team"))
        return same[0]
    if len(same) > 1:
        with_data = [c for c in same if has_data(c)]
        collisions.append((row["NCAAName"], len(cands), "team+data"))
        return (with_data or same)[0]
    # nobody with this name is known to have played for his team: never borrow a
    # stranger's numbers (e.g. the Texas Ethan Walker vs a Prairie View A&M Ethan Walker)
    collisions.append((row["NCAAName"], len(cands), "UNRESOLVED"))
    return None


# ------------------------------------------------------------------ per-player model totals
ofs = pd.read_csv(VM + "outfield_fielder_rar_v2.csv")
ofs["fid"] = ofs["fielder_id"].map(as_id)
of_tot = ofs.groupby("fid").agg(n=("Chances", "sum"), oaa=("OAA", "sum"))
of_by_name = ofs.assign(k=ofs["fielder_name"].map(norm)).groupby("k")["fid"].agg(lambda s: sorted(set(s)))

ifp = pd.read_pickle(VM + "defense_work/if_processed.pkl")
if_tot = ifp.groupby("fielder_id").agg(n=("Fielded", "size"), oaa=("oaa_play", "sum"))
if_pos = ifp.groupby(["fielder_id", "fielder_position"]).size().reset_index(name="c")
if_pos = if_pos.loc[if_pos.groupby("fielder_id")["c"].idxmax()].set_index("fielder_id")["fielder_position"]

fr = pd.read_csv(VM + "defense_work/catcher_framing_v2.csv").set_index("catcher_id")
th = pd.read_csv(VM + "defense_work/catcher_throwing_v2.csv").set_index("catcher_id")


def entry(row, role, vol, rar, se, src, ident):
    return {"id": ident, "name": row["TrackmanName"] if isinstance(row.get("TrackmanName"), str) else row["NCAAName"],
            "team": team_short(row["Team"]), "role": role, "ip": int(vol), "rar": round(float(rar), 3),
            "se": round(float(se), 3), "nil": int(row["NIL"]), "source": row["source"],
            "sharpe": round(float(rar / se), 2) if se > 0 else 0.0, "dataSource": src}


boards = {"infield": [], "outfield": [], "catching": []}
audit = []
for _, r in people.iterrows():
    pos = positions(r.get("PositionsPlayed"))
    listed = {g for g, s in GROUPS.items() if any(p in s for p, _ in pos)}

    # outfield (TrackMan ids)
    fid = as_id(r.get("TrackmanBatterID"))
    if not (fid and fid in of_tot.index) and isinstance(r.get("TrackmanName"), str):
        alt = of_by_name.get(norm(r["TrackmanName"]), [])
        fid = alt[0] if len(alt) == 1 else fid
    of_n = float(of_tot.loc[fid, "n"]) if fid in of_tot.index else 0.0
    if "outfield" in listed or of_n > 0:
        role = next((p for p, _ in pos if p in GROUPS["outfield"]), "CF")
        if of_n > 0:
            oaa = of_tot.loc[fid, "oaa"]
            rar, se, src = oaa * OF_SLOPE * of_n / (of_n + K_DEF), OF_SLOPE * 0.5 * np.sqrt(of_n), "TrackMan"
        else:
            rar = se = 0.0; src = "none"
        boards["outfield"].append(entry(r, role, of_n, rar, se, src, fid or ("name_" + norm(r["NCAAName"]))))

    # infield + catching (Synergy ids)
    sid = synergy_id(r, lambda c: c in if_tot.index or c in fr.index)
    if_n = float(if_tot.loc[sid, "n"]) if sid in if_tot.index else 0.0
    if "infield" in listed or if_n > 0:
        role = next((p for p, _ in pos if p in GROUPS["infield"]), if_pos.get(sid, "1B"))
        if if_n > 0:
            oaa = if_tot.loc[sid, "oaa"]
            rar, se, src = oaa * IF_SLOPE * if_n / (if_n + K_DEF), IF_SLOPE * 0.5 * np.sqrt(if_n), "Synergy"
        else:
            rar = se = 0.0; src = "none"
        boards["infield"].append(entry(r, role, if_n, rar, se, src, syn_name.get(sid) or r["NCAAName"]))

    c_n = float(fr.loc[sid, "Pitches"]) if sid in fr.index else 0.0
    if "catching" in listed or c_n > 0:
        if c_n > 0:
            rar = fr.loc[sid, "RAR_framing"] * c_n / (c_n + K_FRAME)
            if sid in th.index:
                a = float(th.loc[sid, "Attempts"])
                rar += th.loc[sid, "RAR_throwing"] * a / (a + K_THROW)
            se, src = FR_SLOPE * 0.3 * np.sqrt(c_n), "Synergy"
        else:
            rar = se = 0.0; src = "none"
        boards["catching"].append(entry(r, "C", c_n, rar, se, src, syn_name.get(sid) or r["NCAAName"]))

    if r["source"] == "pool":
        audit.append({"name": r["NCAAName"], "team": r["Team"], "listed": "+".join(sorted(listed)),
                      **{g: any(e["name"] in (r.get("TrackmanName"), r["NCAAName"]) and e["team"] == team_short(r["Team"])
                                for e in boards[g]) for g in GROUPS}})

# unique ids within each board (two people can share a display name)
for g, b in boards.items():
    seen = {}
    for e in b:
        if e["id"] in seen:
            e["id"] = f"{e['id']} ({e['team']})"
        seen[e["id"]] = True
    rars = np.array([e["rar"] for e in b]); sh = np.array([e["sharpe"] for e in b])
    for e in b:
        e["zRar"] = round(float((e["rar"] - rars.mean()) / rars.std()), 4)
        e["zSharpe"] = round(float((e["sharpe"] - sh.mean()) / sh.std()), 4)

for g in GROUPS:
    f = VM + f"draft_board_{g}_data.json"
    if not os.path.exists(f + ".bak_before_full_defense"):
        shutil.copy(f, f + ".bak_before_full_defense")
    json.dump(boards[g], open(f, "w"))

audit = pd.DataFrame(audit)
audit.to_csv("available_defense_audit.csv", index=False)
from collections import Counter
print(f"Shared names: {len(collisions)} -> {dict(Counter(c[2] for c in collisions))}")
print("  unresolved (left with no data):", [c[0] for c in collisions if c[2] == "UNRESOLVED"])
for g in GROUPS:
    b = boards[g]
    need = audit[audit["listed"].str.contains(g)]
    miss = need[~need[g]]
    print(f"{g:9s}: {len(b)} rows ({sum(e['source'] == 'pool' for e in b)} available, "
          f"{sum(e['source'] == 'roster' for e in b)} other-team current); "
          f"available players listed there: {len(need)}, MISSING {len(miss)}; no data: {sum(e['dataSource'] == 'none' for e in b)}")
    assert len(miss) == 0, f"{g}: available players missing: {miss['name'].tolist()[:10]}"
