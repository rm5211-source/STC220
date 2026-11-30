"""
Rebuild the Hitting and Pitching draft boards so EVERY available player appears.

Available pool = union of four sheets in FictionalSEC2026_updated.xlsx:
    Pool_2024_25    original high-school / recruiting pool
    Pool_2026       portal entries + cuts from the 6 student-run teams
    Transferred2026 every transfer (incl. non-student-run teams)
    Cut2026         every cut
Players are merged across sheets by (name, team), so someone listed in two
sheets appears once.

Rules (no one is dropped):
  * Any player with PA > 0 goes on the Hitting board; IP > 0 -> Pitching board.
    Two-way players go on both. A player with neither goes on the board that
    matches their RosterPosition, flagged dataSource = "none".
  * No PA / IP floor. Shrinkage (w = n / (n + K)) already pulls small samples
    toward the league mean.
  * Stats come from the season listed on the player's sheet row.
      1. TrackMan for that season (park-adjusted, same as park_adjust_rebuild.py)
      2. else NCAA box-score stats for that season (Hitting / Pitching sheets),
         same linear weights / TBIP formula, no park adjustment possible
      3. else no data: RAR 0, flagged
  * Entries on the board that are NOT available players ("current" 2026
    roster players from other teams) are left untouched, except duplicates of
    available players, which are removed.
  * SE = sqrt(w) x sampling SD (posterior SD of the shrunk estimate), so Sharpe stays
    bounded for tiny samples. Kept "current" entries are converted to the same formula.
  * zRar / zSharpe are recomputed over each full board, as before.

Writes var_model/draft_board_hitters_data.json and var_model/draft_board_data.json
(backups: *.bak_before_full_pool) and available_pool_audit.csv.
"""
import json
import os
import re
import shutil
import sqlite3

import numpy as np
import pandas as pd

ROOT = "../../"
XLSX = ROOT + "FictionalSEC2026_updated.xlsx"
DB = ROOT + "Data/TM.sqlite"
OUTLINES = ROOT + "StadiumOutlines/"
VM = "var_model/"
POOL_SHEETS = ["Pool_2024_25", "Pool_2026", "Transferred2026", "Cut2026"]

# ---------------------------------------------------------------------------
# Constants (identical to park_adjust_rebuild.py / hitter_linear_weights_rebuild.py)
# ---------------------------------------------------------------------------
LWC = json.load(open(VM + "hitter_lw_constants.json"))
W, SIGMA = LWC["weights"], LWC["sigma"]
K_HIT, MEAN_RATE, REPL_RATE = 277.0, 0.0175, -0.0274
RPT, REPL_TBIP, MEAN_TBIP, K_PIT = 0.395979, 2.778, 2.337951, 164.0
TOTAL_BASES = {"Single": 1, "Double": 2, "Triple": 3, "HomeRun": 4}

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


def no_id(r):
    """Stable text id for players with no TrackMan id (safe for HTML ids and pick keys)."""
    return "ncaa_" + norm(r["NCAAName"]) + "_" + norm(team_short(r["Team"]))


def parse_positions(pos):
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


def hitting_role_info(pos):
    parsed = parse_positions(pos)
    non_pit = [(OF_MAP.get(l, l), p) for l, p in parsed if l not in PIT_SET]
    non_pit = [(l, p) for l, p in non_pit if l in HIT_CATS]
    role = non_pit[0][0] if non_pit else "DH"
    second = next((l for l, p in non_pit[1:] if l != role and p >= 20), None)
    if not second:
        second = next((l for l, p in parsed if l in PIT_SET and p >= 20), None)
    return role, second, any(l in PIT_SET for l, _ in parsed)


def pitching_role_info(pos):
    parsed = parse_positions(pos)
    pit_only = [(l, p) for l, p in parsed if l in PIT_SET]
    role = "Starter" if pit_only and pit_only[0][0] == "SP" else "Reliever"
    second = next((OF_MAP.get(l, l) for l, p in parsed if OF_MAP.get(l, l) in HIT_CATS and p >= 20), None)
    return role, second, any(l not in PIT_SET for l, _ in parsed)


def ip_from_box(ip):
    """NCAA innings like 45.2 mean 45 and 2/3."""
    ip = float(ip)
    whole = int(ip)
    return whole + round((ip - whole) * 10) / 3


# ---------------------------------------------------------------------------
# 1. The available pool: union of all four sheets
# ---------------------------------------------------------------------------
xl = pd.ExcelFile(XLSX)
frames = []
for s in POOL_SHEETS:
    d = xl.parse(s)
    d["sheet"] = s
    frames.append(d)
allrows = pd.concat(frames, ignore_index=True)
allrows["key"] = allrows["NCAAName"].map(norm) + "|" + allrows["Team"].astype(str)
# one person listed for two seasons (e.g. Connor Chisolm 2024 + 2025) -> keep the most recent season
allrows = allrows.sort_values("Season", ascending=False, kind="stable")
pool = (allrows.groupby("key", sort=False)
        .agg(lambda col: col.dropna().iloc[0] if col.notna().any() else None))
pool["sheets"] = allrows.groupby("key", sort=False)["sheet"].agg(lambda s: "+".join(sorted(set(s))))
pool = pool.reset_index()
for c in ("PA", "IP", "NIL"):
    pool[c] = pd.to_numeric(pool[c], errors="coerce").fillna(0)
print(f"Available pool: {len(allrows)} sheet rows -> {len(pool)} unique players")
print(pool["sheets"].value_counts().to_string())

# ---------------------------------------------------------------------------
# 2. TrackMan season tables, park-adjusted (same method as park_adjust_rebuild.py)
# ---------------------------------------------------------------------------
BEARING_GRID = np.arange(-44, 44.01, 1.0)
outl = pd.read_csv(OUTLINES + "stadium_outlines.csv")
fp = outl[outl["outfield_fence"]].copy()
fp["bearing"] = np.degrees(np.arctan2(fp["x_ft"], fp["y_ft"]))
fp["distance"] = np.hypot(fp["x_ft"], fp["y_ft"])
curves = {}
for sid, g in fp.groupby("stadium_id"):
    g = g.groupby("bearing", as_index=False)["distance"].mean().sort_values("bearing")
    if len(g) >= 2:
        curves[sid] = (g["bearing"].values, g["distance"].values)


def fence(sid, b):
    if sid not in curves:
        return np.nan
    xs, ys = curves[sid]
    return np.interp(b, xs, ys, left=np.nan, right=np.nan)


neutral = np.nanmean(np.array([[fence(s, b) for b in BEARING_GRID] for s in curves]), axis=0)
snames = pd.read_csv(OUTLINES + "trackman_stadium_names.csv")
name_to_sid = dict(zip(snames["trackman_stadium"], snames["stadium_id"]))

con = sqlite3.connect(DB)
raw = pd.read_sql_query("""
SELECT GameID, Inning, [Top/Bottom] AS TopBottom, PAofInning, PitchofPA, BatterId, PitcherId,
       PitchCall, PlayResult, KorBB, OutsOnPlay, Stadium, Distance, Bearing, Date
FROM pitches
WHERE Level = 'D1' AND substr(Date,1,4) IN ('2024','2025','2026')
  AND GameID IS NOT NULL AND PAofInning IS NOT NULL AND PitchofPA IS NOT NULL
  AND BatterId IS NOT NULL AND PitcherId IS NOT NULL""", con)
con.close()
raw["PlayResult"] = raw["PlayResult"].str.strip().replace(
    {"SIngle": "Single", "Single ": "Single", "Homerun": "HomeRun", "error": "Error", "Error ": "Error",
     "Sacrificie": "Sacrifice", "Sacrifice ": "Sacrifice", "Out ": "Out", "OUt": "Out"})
raw["PitchCall"] = raw["PitchCall"].str.strip().replace({"Inplay": "InPlay", "inPlay": "InPlay"})
raw["KorBB"] = raw["KorBB"].str.strip().replace({"walk": "Walk", "StrikeOut": "Strikeout"})
raw["Year"] = raw["Date"].str[:4]
pa = raw.loc[raw.groupby(["GameID", "Inning", "TopBottom", "PAofInning", "BatterId"])["PitchofPA"].idxmax()].copy()
del raw

inplay, pr = pa["PitchCall"] == "InPlay", pa["PlayResult"]
outcome = pd.Series("Unresolved", index=pa.index)
outcome[inplay & pr.isin(["Out", "Error", "FieldersChoice"])] = "Out"
outcome[inplay & pr.isin(list(TOTAL_BASES))] = pr[inplay & pr.isin(list(TOTAL_BASES))]
outcome[inplay & (pr == "Sacrifice")] = "Sacrifice"
outcome[pa["PitchCall"] == "HitByPitch"] = "HBP"
outcome[pa["KorBB"] == "Walk"] = "Walk"
outcome[pa["KorBB"] == "Strikeout"] = "Strikeout"
pa["Outcome"] = outcome
pa = pa[pa["Outcome"] != "Unresolved"].copy()

pa["sid"] = pa["Stadium"].map(name_to_sid)
geo = pa[pa["sid"].isin(curves) & pa["Distance"].notna() & pa["Bearing"].notna()
         & (pa["PitchCall"] == "InPlay")].copy()
geo["AF"] = [fence(s, b) for s, b in zip(geo["sid"], geo["Bearing"])]
geo["NF"] = np.interp(geo["Bearing"].values, BEARING_GRID, neutral, left=np.nan, right=np.nan)
geo = geo.dropna(subset=["AF", "NF"])
pa["flip"] = 0
pa.loc[geo.index, "flip"] = (geo["Distance"] > geo["AF"]).astype(int) - (geo["Distance"] > geo["NF"]).astype(int)
pa["run_value"] = pa["Outcome"].map(W) - pa["flip"] * (W["HomeRun"] - W["Out"])
pa["Outs"] = 0
pa.loc[pa["Outcome"] == "Strikeout", "Outs"] = 1
pa.loc[pa["PitchCall"] == "InPlay", "Outs"] = pa.loc[pa["PitchCall"] == "InPlay", "OutsOnPlay"].fillna(0)
pa["Bases"] = pa["Outcome"].map(TOTAL_BASES).fillna(0) + pa["Outcome"].isin(["Walk", "HBP"]).astype(int) \
    - pa["flip"] * 4.0
print(f"{len(pa):,} D1 PAs 2024-2026, {(pa['flip'] != 0).sum():,} park-driven HR/out flips")

pa["park_runs"] = pa["flip"] * (W["HomeRun"] - W["Out"])
pa["park_bases"] = pa["flip"] * 4.0
bat_tm = pa.groupby(["BatterId", "Year"]).agg(PA=("Outcome", "size"), RV=("run_value", "sum"),
                                              Park=("park_runs", "sum"))
pit_tm = pa.groupby(["PitcherId", "Year"]).agg(Outs=("Outs", "sum"), Bases=("Bases", "sum"),
                                               Park=("park_bases", "sum"))
pit_tm["IP"] = pit_tm["Outs"] / 3

# Official NCAA season lines (complete seasons -- TrackMan only has games at TrackMan parks;
# e.g. it has 33 of Florida's 66 games in 2024, so Jac Caglianone showed 157 of his 316 PA).
SEASONS = (2024, 2025, 2026)
ncaa_hit = xl.parse("Hitting")
ncaa_pit = xl.parse("Pitching")
box_hit, box_pit = {}, {}
for d, store in ((ncaa_hit, box_hit), (ncaa_pit, box_pit)):
    for _, row in d.iterrows():
        store.setdefault((norm(row["NCAAName"]), int(row["Season"])), []).append(row)
ambiguous = []


def box_line(store, name, team, season):
    """The player's official line for one season (matched by name; team breaks ties)."""
    rows = store.get((norm(name), season), [])
    if len(rows) > 1:
        same = [r for r in rows if str(r["Team"]) == str(team)]
        if len(same) == 1:
            return same[0]
        ambiguous.append((name, season))
        return None
    return rows[0] if rows else None


def num(row, c):
    v = row.get(c) if hasattr(row, "get") else row[c]
    return float(v) if v is not None and pd.notna(v) else 0.0


# ---------------------------------------------------------------------------
# 3. Per-player RAR, using ALL of 2024-2026
#    rate   = every 2024-2026 season pooled (official box score per season, park-adjusted
#             with TrackMan's park effect per PA / per IP where TrackMan saw his games;
#             TrackMan alone for a season with no official line)
#    volume = his most recent season's PA / IP, so multi-season players are not inflated
#    SE     = posterior SD of the shrunk rate (sqrt(w), w from ALL pooled PA / IP) x volume
# ---------------------------------------------------------------------------
def hitting_stats(name, team, bid):
    n_all = rv_all = last = 0.0
    used, srcs = [], set()
    for s in SEASONS:
        box = box_line(box_hit, name, team, s)
        tm = bat_tm.loc[(int(bid), str(s))] if bid and (int(bid), str(s)) in bat_tm.index else None
        n = 0.0
        if box is not None:
            singles = num(box, "H") - num(box, "2B") - num(box, "3B") - num(box, "HR")
            sac = num(box, "SF") + num(box, "SH")
            outs = num(box, "AB") - num(box, "H") - num(box, "K")
            n = num(box, "AB") + num(box, "BB") + num(box, "HBP") + sac
        if n > 0:
            rv = (singles * W["Single"] + num(box, "2B") * W["Double"] + num(box, "3B") * W["Triple"]
                  + num(box, "HR") * W["HomeRun"] + num(box, "BB") * W["Walk"] + num(box, "HBP") * W["HBP"]
                  + num(box, "K") * W["Strikeout"] + sac * W["Sacrifice"] + outs * W["Out"])
            srcs.add("NCAA")
            if tm is not None and tm["PA"] > 0:
                rv -= tm["Park"] / tm["PA"] * n
                srcs.add("TrackMan park")
        elif tm is not None and tm["PA"] > 0:
            n, rv = float(tm["PA"]), float(tm["RV"])
            srcs.add("TrackMan")
        else:
            continue
        n_all += n; rv_all += rv; last = n; used.append(s)
    if n_all == 0:
        return "none", 0, 0, [], 0.0, 0.0
    w = n_all / (n_all + K_HIT)
    shrunk = w * rv_all / n_all + (1 - w) * MEAN_RATE
    rar = (shrunk - REPL_RATE) * last
    se = last * np.sqrt(w) * SIGMA / np.sqrt(n_all)
    return " + ".join(sorted(srcs)), int(round(last)), int(round(n_all)), used, rar, se


def pitching_stats(name, team, pid):
    n_all = b_all = last = 0.0
    used, srcs = [], set()
    for s in SEASONS:
        box = box_line(box_pit, name, team, s)
        tm = pit_tm.loc[(int(pid), str(s))] if pid and (int(pid), str(s)) in pit_tm.index else None
        n = ip_from_box(num(box, "IP")) if box is not None else 0.0
        if n > 0:
            singles = num(box, "H") - num(box, "2B-A") - num(box, "3B-A") - num(box, "HR-A")
            bases = (singles + 2 * num(box, "2B-A") + 3 * num(box, "3B-A") + 4 * num(box, "HR-A")
                     + num(box, "BB") + num(box, "HB"))
            srcs.add("NCAA")
            if tm is not None and tm["IP"] > 0:
                bases -= tm["Park"] / tm["IP"] * n
                srcs.add("TrackMan park")
        elif tm is not None and tm["IP"] > 0:
            n, bases = float(tm["IP"]), float(tm["Bases"])
            srcs.add("TrackMan")
        else:
            continue
        n_all += n; b_all += bases; last = n; used.append(s)
    if n_all == 0:
        return "none", 0.0, 0.0, [], 0.0, 0.0
    tbip = b_all / n_all
    w = n_all / (n_all + K_PIT)
    shrunk_tbip = w * tbip + (1 - w) * MEAN_TBIP
    rar = RPT * (REPL_TBIP - shrunk_tbip) * last
    # sampling variance uses the SHRUNK TBIP: a 1.7-IP pitcher who allowed nothing has an
    # observed TBIP of 0, which made SE = 0 and Sharpe ~365 million (wrecking every z-score)
    se = RPT * last * np.sqrt(w) * np.sqrt(np.clip(shrunk_tbip, 0.1, 10) / n_all)
    return " + ".join(sorted(srcs)), round(last, 1), round(n_all, 1), used, rar, se


# ---------------------------------------------------------------------------
# 4. Build board entries for every available player
# ---------------------------------------------------------------------------
# Always start from the pre-rebuild board (stable input, so re-running never compounds).
hit_old = json.load(open(VM + "draft_board_hitters_data.json.bak_before_full_pool"))
pit_old = json.load(open(VM + "draft_board_data.json.bak_before_full_pool"))
carry = ("redundancy", "novelty", "closestHeld", "why")
old_hit_by_id = {str(p["id"]): p for p in hit_old}
old_pit_by_id = {str(p["id"]).replace("_pit", ""): p for p in pit_old}

new_hit, new_pit, audit = [], [], []
for _, r in pool.iterrows():
    bid, pid = as_id(r["TrackmanBatterID"]), as_id(r["TrackmanPitcherID"])
    is_pitcher_only = r["RosterPosition"] == "P"
    H = hitting_stats(r["NCAAName"], r["Team"], bid)
    P = pitching_stats(r["NCAAName"], r["Team"], pid)
    on_hit = H[2] > 0 or r["PA"] > 0 or (r["IP"] == 0 and P[2] == 0 and not is_pitcher_only)
    on_pit = P[2] > 0 or r["IP"] > 0 or (r["PA"] == 0 and H[2] == 0 and is_pitcher_only)
    base = {"name": r["NCAAName"], "team": team_short(r["Team"]), "nil": int(r["NIL"]),
            "source": "pool", "entry": r["sheets"], "season": int(r["Season"])}
    hsrc = psrc = ""
    if on_hit:
        hsrc, n_pa, n_sample, seasons, rar, se = H
        role, second, also = hitting_role_info(r["PositionsPlayed"])
        e = {"id": bid or no_id(r), **base, "role": role, "secondPos": second,
             "alsoPitches": bool(also), "pa": n_pa, "paSample": n_sample, "seasonsUsed": seasons,
             "rar": round(float(rar), 3),
             "se": round(float(se), 3), "sharpe": round(float(rar / se), 2) if se > 0 else 0.0,
             "dataSource": hsrc}
        old = old_hit_by_id.get(e["id"], {})
        e.update({k: old.get(k) for k in carry})
        new_hit.append(e)
    if on_pit:
        psrc, n_ip, n_sample, seasons, rar, se = P
        role, second, also = pitching_role_info(r["PositionsPlayed"])
        pit_id = pid or no_id(r)
        if pid and pid == bid and on_hit:
            pit_id = pid + "_pit"  # same convention as the existing two-way entries
        e = {"id": pit_id, **base, "role": role, "ip": n_ip, "ipSample": n_sample, "seasonsUsed": seasons,
             "rar": round(float(rar), 3),
             "se": round(float(se), 3), "sharpe": round(float(rar / se), 2) if se > 0 else 0.0,
             "secondPos": second, "alsoHits": bool(also), "dataSource": psrc}
        old = old_pit_by_id.get(pit_id.replace("_pit", ""), {})
        e.update({k: old.get(k) for k in carry})
        new_pit.append(e)
    audit.append({"name": r["NCAAName"], "team": r["Team"], "sheets": r["sheets"], "season": r["Season"],
                  "PA_sheet": r["PA"], "IP_sheet": r["IP"], "NIL": r["NIL"],
                  "hitting_board": on_hit, "hitting_data": hsrc,
                  "pitching_board": on_pit, "pitching_data": psrc})

# ---------------------------------------------------------------------------
# 5. Keep true "current" (non-available) entries; drop any that duplicate a pool player
# ---------------------------------------------------------------------------
pool_names = {norm(n) for n in pool["NCAAName"]} | {norm(n) for n in pool["TrackmanName"].dropna()}
pool_ids = {i for i in pool["TrackmanBatterID"].map(as_id).tolist() + pool["TrackmanPitcherID"].map(as_id).tolist() if i}


def is_pool_dupe(p):
    return norm(p["name"]) in pool_names or str(p["id"]).replace("_pit", "") in pool_ids


kept_hit = [p for p in hit_old if p.get("source") != "pool" and not is_pool_dupe(p)]
kept_pit = [p for p in pit_old if p.get("source") != "pool" and not is_pool_dupe(p)]
removed = [(p["name"], p["team"]) for p in hit_old + pit_old if p.get("source") != "pool" and is_pool_dupe(p)]
print(f"\nNon-pool ('current') entries kept: {len(kept_hit)} hitters, {len(kept_pit)} pitchers; "
      f"removed {len(removed)} that were really available players")

# Current-roster (other teams') entries: recompute with the SAME all-2024-2026 method,
# matched to their All2026 row by name.
all26 = xl.parse("All2026")
by_name26 = {}
for _, row in all26.iterrows():
    for nm in (row["NCAAName"], row["TrackmanName"]):
        if isinstance(nm, str):
            by_name26.setdefault(norm(nm), row)
unmatched = 0
for board, kind in ((kept_hit, "hit"), (kept_pit, "pit")):
    for p in board:
        row = by_name26.get(norm(p["name"]))
        if row is None:
            unmatched += 1
            continue
        if kind == "hit":
            src, vol, n_s, seasons, rar, se = hitting_stats(row["NCAAName"], row["Team"], as_id(row["TrackmanBatterID"]))
            p["pa"], p["paSample"] = vol, n_s
        else:
            src, vol, n_s, seasons, rar, se = pitching_stats(row["NCAAName"], row["Team"], as_id(row["TrackmanPitcherID"]))
            p["ip"], p["ipSample"] = vol, n_s
        p["rar"], p["se"] = round(float(rar), 3), round(float(se), 3)
        p["sharpe"] = round(float(rar / se), 2) if se > 0 else 0.0
        p["dataSource"], p["seasonsUsed"] = src, seasons
print(f"Current-roster entries recomputed; {unmatched} not found in All2026 (left as they were)")

hit_board, pit_board = kept_hit + new_hit, kept_pit + new_pit
for board in (hit_board, pit_board):
    rars = np.array([p["rar"] for p in board])
    sh = np.array([p["sharpe"] for p in board])
    for p in board:
        p["zRar"] = round(float((p["rar"] - rars.mean()) / rars.std()), 4)
        p["zSharpe"] = round(float((p["sharpe"] - sh.mean()) / sh.std()), 4)

for f in ("draft_board_hitters_data.json", "draft_board_data.json"):
    if not os.path.exists(VM + f + ".bak_before_full_pool"):
        shutil.copy(VM + f, VM + f + ".bak_before_full_pool")
json.dump(hit_board, open(VM + "draft_board_hitters_data.json", "w"))
json.dump(pit_board, open(VM + "draft_board_data.json", "w"))

# ---------------------------------------------------------------------------
# 6. Audit: every available player must be on at least one board
# ---------------------------------------------------------------------------
audit = pd.DataFrame(audit)
audit.to_csv("available_pool_audit.csv", index=False)
missing = audit[~(audit["hitting_board"] | audit["pitching_board"])]
print(f"\nAvailable players: {len(audit)}   on a board: {len(audit) - len(missing)}   MISSING: {len(missing)}")
print(f"Hitting board: {len(hit_board)} ({len(new_hit)} available + {len(kept_hit)} current)")
print(f"Pitching board: {len(pit_board)} ({len(new_pit)} available + {len(kept_pit)} current)")
print("Hitting data source:", audit.loc[audit.hitting_board, "hitting_data"].value_counts().to_dict())
print(f"Ambiguous name/season box-score matches skipped: {len(ambiguous)}", sorted(set(ambiguous))[:10])
print("Pitching data source:", audit.loc[audit.pitching_board, "pitching_data"].value_counts().to_dict())
assert len(missing) == 0, "Some available players are not on any board"
