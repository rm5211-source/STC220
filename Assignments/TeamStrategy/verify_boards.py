"""
verify_boards.py -- check every draft board against the workbook. Run after ANY rebuild:

    python3 rebuild_available_pool.py
    python3 nil_value_rar.py
    python3 compute_redundancy_novelty.py
    python3 rebuild_defense_boards.py
    python3 verify_boards.py          <- exits with an error if anything fails

Every check here is something that actually went wrong at some point:
  completeness     available players missing from a board (396 were, Nov 30)
  playing time     a board using fewer PA / IP than the official 2024-2026 lines
                   (Caglianone had 157 of 316 PA)
  own players      Vanderbilt's kept players listed as draft targets
  NIL              board NIL different from the workbook
  duplicates       the same person twice on one board, or duplicate ids
  seasons          stats from outside 2024-2026
  numbers          missing / non-finite values, SE = 0 with data, runaway Sharpe
                   (a 1.7-IP pitcher once had Sharpe 365,000,000)
  roster files     our roster files out of step with the workbook's Vanderbilt sheet
"""
import json
import math
import re
import sys

import pandas as pd

ROOT, VM = "../../", "var_model/"
SEASONS = {2024, 2025, 2026}
BOARDS = {
    "hitting": ("draft_board_hitters_data.json", "pa", {"C", "1B", "2B", "3B", "SS", "OF", "DH"}),
    "pitching": ("draft_board_data.json", "ip", {"Starter", "Reliever"}),
    "infield": ("draft_board_infield_data.json", "ip", {"1B", "2B", "3B", "SS"}),
    "outfield": ("draft_board_outfield_data.json", "ip", {"LF", "CF", "RF"}),
    "catching": ("draft_board_catching_data.json", "ip", {"C"}),
}
DEF_GROUPS = {"infield": {"1B", "2B", "3B", "SS"}, "outfield": {"LF", "CF", "RF"}, "catching": {"C"}}
CUTS = {  # the live board's DEFAULT_CUTS (8 cuts + 10 transfers)
    "Johnstone, Carter", "Stillman, Aiden", "Reynolds, Korbin", "Taylor, Nate", "Hampton, Will",
    "Cordova, Deegan", "Quillen, Carson", "Sears, Cade", "Kranzler, Alex", "Nye, Austin",
    "Johnstone, Logan", "Guth, Luke", "Whitcomb, Mack", "Shorey, Matthew", "Jensen, Max",
    "Goodin, Tommy", "Bristow, Tristan", "Baird, Tyler"}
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


def tshort(t):
    return TEAM_SHORT.get(t, str(t).replace(" University", "").replace("University of ", ""))


def ip_from_box(ip):
    ip = float(ip)
    return int(ip) + round((ip - int(ip)) * 10) / 3


results = []


def check(name, problems, show=8):
    results.append((name, problems))
    status = "PASS" if not problems else f"FAIL ({len(problems)})"
    print(f"[{status:>9}] {name}")
    for p in problems[:show]:
        print(f"             - {p}")
    if len(problems) > show:
        print(f"             ... and {len(problems) - show} more")


# ------------------------------------------------------------------ load
xl = pd.ExcelFile(ROOT + "FictionalSEC2026_updated.xlsx")
avail = pd.concat([xl.parse(s) for s in ["Pool_2024_25", "Pool_2026", "Transferred2026", "Cut2026"]])
avail = avail.sort_values("Season", ascending=False, kind="stable").drop_duplicates(["NCAAName", "Team"])
avail["NIL"] = pd.to_numeric(avail["NIL"], errors="coerce").fillna(0).astype(int)
# optional: python3 verify_boards.py <folder>  checks board files in another folder (roster files still from var_model/)
BOARD_DIR = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else VM
boards = {k: json.load(open(BOARD_DIR + f)) for k, (f, _, _) in BOARDS.items()}


def keys(p):
    return {(norm(p["name"]), p["team"])}


def person_keys(r):
    out = {(norm(r["NCAAName"]), tshort(r["Team"]))}
    if isinstance(r.get("TrackmanName"), str):
        out.add((norm(r["TrackmanName"]), tshort(r["Team"])))
    return out


on = {k: set().union(*(keys(p) for p in b)) for k, b in boards.items()}
print(f"Workbook: {len(avail)} available players | boards: " +
      ", ".join(f"{k} {len(b)}" for k, b in boards.items()) + "\n")

# ------------------------------------------------------------------ 1. completeness
missing = [f"{r.NCAAName} ({tshort(r.Team)})" for _, r in avail.iterrows()
           if not (person_keys(r) & (on["hitting"] | on["pitching"]))]
check("Every available player is on the Hitting or Pitching board", missing)
for g, pos in DEF_GROUPS.items():
    need = [r for _, r in avail.iterrows() if isinstance(r.PositionsPlayed, str)
            and any(t.strip().rsplit(" ", 1)[0] in pos for t in r.PositionsPlayed.split("/"))]
    miss = [f"{r.NCAAName} ({tshort(r.Team)})" for r in need if not (person_keys(r) & on[g])]
    check(f"Every available player who plays {g} is on the {g.title()} D board ({len(need)})", miss)

# ------------------------------------------------------------------ 2. playing time covers the official lines
for kind, sheet, vol_key, samp_key in (("hitting", "Hitting", "pa", "paSample"), ("pitching", "Pitching", "ip", "ipSample")):
    box = xl.parse(sheet)
    if kind == "hitting":
        box["n"] = box[["AB", "BB", "HBP", "SF", "SH"]].fillna(0).sum(axis=1)
    else:
        box["n"] = box["IP"].fillna(0).map(ip_from_box)
    box = box[box["Season"].isin(SEASONS)].assign(k=lambda d: d["NCAAName"].map(norm), t=lambda d: d["Team"].map(tshort))
    # two different players can share a name in the same season (e.g. Ethan Walker, Texas
    # and Kentucky, 2025): in that season only the row for the board player's team counts
    clash = box.groupby(["k", "Season"])["t"].transform("nunique") > 1
    short = []
    for p in boards[kind]:
        if p.get("source") != "pool":
            continue
        sample = p.get(samp_key, p.get(vol_key))  # older board files only have pa / ip
        if sample is None:
            continue
        rows = box[box["k"] == norm(p["name"])]
        rows = rows[~clash.loc[rows.index] | (rows["t"] == p["team"])]
        official = rows["n"].sum()
        # 0.15 slack: the board stores IP rounded to 0.1 (0.1 IP = 1/3 inning -> 0.3)
        if official > 0 and sample < 0.95 * official - 0.15:
            short.append(f"{p['name']}: board uses {sample} {vol_key.upper()}, official 2024-26 lines {official:.0f}")
    check(f"{kind.title()}: every player's sample includes all of his official 2024-2026 {vol_key.upper()}", short)

# ------------------------------------------------------------------ 3. our own kept players are not draft targets
kept = set()
for f in ["vandy_roster.json", "vandy_hitters_roster.json", "vandy_infield_roster.json",
          "vandy_outfield_roster.json", "vandy_catching_roster.json"]:
    kept |= {norm(r["name"]) for r in json.load(open(VM + f)) if r["name"] not in CUTS}
avail_names = {norm(n) for n in avail["NCAAName"]} | {norm(n) for n in avail["TrackmanName"].dropna()}
own = [f"{k}: {p['name']}" for k, b in boards.items() for p in b
       if p["team"] == "Vanderbilt" and norm(p["name"]) in kept and norm(p["name"]) not in avail_names]
check("No Vanderbilt kept player is listed as a draft target", own)

# ------------------------------------------------------------------ 4. NIL matches the workbook
nil = {}
for _, r in avail.iterrows():
    for k in person_keys(r):
        nil[k] = int(r.NIL)
bad_nil = [f"{k}: {p['name']} board ${p['nil']:,} vs workbook ${nil[(norm(p['name']), p['team'])]:,}"
           for k, b in boards.items() for p in b
           if p.get("source") == "pool" and (norm(p["name"]), p["team"]) in nil
           and p["nil"] != nil[(norm(p["name"]), p["team"])]]
check("NIL on every board matches the workbook", bad_nil)

# ------------------------------------------------------------------ 5. duplicates
dups = []
for k, b in boards.items():
    ids = [str(p["id"]) for p in b]
    dups += [f"{k}: duplicate id {i}" for i in {i for i in ids if ids.count(i) > 1}]
    ppl = [(norm(p["name"]), p["team"]) for p in b]
    dups += [f"{k}: {n} ({t}) listed twice" for n, t in {x for x in ppl if ppl.count(x) > 1}]
check("No duplicate ids or people on any board", dups)

# ------------------------------------------------------------------ 6. seasons
bad_seasons = [f"{k}: {p['name']} uses {p['seasonsUsed']}" for k, b in boards.items() for p in b
               if p.get("seasonsUsed") and not set(p["seasonsUsed"]) <= SEASONS]
check("All stats come from 2024-2026", bad_seasons)

# ------------------------------------------------------------------ 7. numbers
REQ = ["id", "name", "team", "role", "rar", "se", "sharpe", "zRar", "zSharpe", "nil"]
bad = []
for k, (_, vol, roles) in BOARDS.items():
    for p in boards[k]:
        for f in REQ + [vol]:
            v = p.get(f)
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                bad.append(f"{k}: {p.get('name')} missing/invalid {f}")
        if p.get("role") not in roles:
            bad.append(f"{k}: {p.get('name')} has role {p.get('role')!r}")
        if p.get("dataSource") != "none" and (p.get(vol) or 0) > 0 and not p.get("se", 0) > 0:
            bad.append(f"{k}: {p['name']} has data but SE = {p.get('se')}")
        # runaway confidence is the real failure mode (a 1.7-IP pitcher once had Sharpe 3.6e8);
        # a big zRar alone can be a genuinely great player (Gasparino in a tight OF distribution)
        if abs(p.get("sharpe") or 0) > 30 or abs(p.get("zSharpe") or 0) > 8:
            bad.append(f"{k}: {p['name']} runaway confidence (Sharpe {p.get('sharpe')}, zSharpe {p.get('zSharpe')})")
check("Every row is complete, finite, with a valid role and no runaway values", bad)

# ------------------------------------------------------------------ 8. roster files vs workbook
v = xl.parse("Vanderbilt")
sheet = {norm(n) for n in v["TrackmanName"].dropna()} | {norm(n) for n in v["NCAAName"].dropna() if not str(n).startswith("TOTAL")}
files = set()
for f in ["vandy_roster.json", "vandy_hitters_roster.json"]:
    files |= {norm(r["name"]) for r in json.load(open(VM + f)) if r["name"] not in CUTS}
gap = [f"in roster files, not in Vanderbilt sheet: {n}" for n in sorted(files - sheet)]
check("Kept roster in our files matches the workbook's Vanderbilt sheet", gap)

# ------------------------------------------------------------------ summary
failed = [n for n, p in results if p]
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
if failed:
    print("FAILED: " + "; ".join(failed))
    sys.exit(1)
