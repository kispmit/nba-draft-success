#!/usr/bin/env python3
"""
NBA draft success dataset scraper (drafts 2010-2023).

Steps:
  draft   -> data/draft.csv    every pick: year, pick, player, bbref id, college
  nba     -> data/nba.csv      NBA minutes + win shares in first 3 seasons, link to college page
  college -> data/college.csv  last NCAA season: per-game + advanced stats
  merge   -> data/dataset.csv  everything joined on (draft_year, pick)

Usage:
  pip install requests beautifulsoup4 lxml pandas
  python scrape.py              # run all steps
  python scrape.py nba          # run one step

Raw HTML is cached in cache/, so a crash or Ctrl+C just resumes on rerun.
Sports-Reference sites ban IPs that send >20 requests/min, hence DELAY.
"""
import hashlib
import re
import sys
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

YEARS = range(2010, 2024)
DELAY = 4.0  # seconds between real requests (cache hits are free)
BBREF = "https://www.basketball-reference.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (student research project, University of Tartu)"}

CACHE = Path("cache")
DATA = Path("data")
CACHE.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

_last_request = 0.0


# ---------- fetching ----------

def get(url):
    """Return page HTML (cached), None on 404."""
    global _last_request
    path = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".html")
    miss = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".404")
    if path.exists():
        return path.read_text(encoding="utf-8")
    if miss.exists():
        return None
    for _ in range(5):
        wait = DELAY - (time.time() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()
        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            text = r.content.decode("utf-8", errors="replace")
            path.write_text(text, encoding="utf-8")
            return text
        if r.status_code == 404:
            miss.touch()
            return None
        if r.status_code == 429:
            pause = int(r.headers.get("Retry-After", 3600))
            print(f"  429 rate-limited, sleeping {pause}s")
            time.sleep(pause)
            continue
        print(f"  HTTP {r.status_code} for {url}, retrying in 30s")
        time.sleep(30)
    raise RuntimeError(f"giving up on {url}")


# ---------- parsing helpers ----------

def soup_of(html):
    # Sports-Reference hides many tables inside HTML comments; unwrap them.
    return BeautifulSoup(re.sub(r"<!--|-->", "", html), "lxml")


def find_table(soup, include, exclude=()):
    for t in soup.find_all("table", id=True):
        tid = t["id"]
        if include in tid and not any(x in tid for x in exclude):
            return t
    return None


def table_rows(table):
    """Rows as dicts keyed by data-stat; links stored under '<stat>_href'."""
    out = []
    if table is None:
        return out
    for tr in table.select("tbody tr"):
        if "thead" in (tr.get("class") or []):
            continue
        row = {}
        for cell in tr.find_all(["th", "td"]):
            stat = cell.get("data-stat")
            if not stat:
                continue
            row[stat] = cell.get_text(strip=True)
            a = cell.find("a")
            if a and a.get("href"):
                row[stat + "_href"] = a["href"]
        if row:
            out.append(row)
    return out


def season_start(row):
    """'2015-16' -> 2015, anything else (Career, blank) -> None."""
    s = row.get("season") or row.get("year_id") or ""
    m = re.match(r"^(\d{4})-\d{2}", s)
    return int(m.group(1)) if m else None


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fix_text(s):
    """Repair UTF-8 text that was decoded as latin-1 ('VuÄeviÄ' -> 'Vučević')."""
    try:
        return str(s).encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return str(s)


def cbb_slug(name):
    s = re.sub(r"[^a-z0-9 \-]", "", name.lower().replace(".", "").replace("'", ""))
    return "-".join(s.split()) + "-1"


# ---------- steps ----------

def step_draft():
    recs = []
    for y in YEARS:
        t = soup_of(get(f"{BBREF}/draft/NBA_{y}.html")).find("table", id="stats")
        n = 0
        for r in table_rows(t):
            pick = num(r.get("pick_overall"))
            if pick is None or not r.get("player"):
                continue
            href = r.get("player_href")  # missing = never played in the NBA
            recs.append({
                "draft_year": y,
                "pick": int(pick),
                "player": fix_text(r["player"]),
                "player_id": href.split("/")[-1].removesuffix(".html") if href else None,
                "nba_team": r.get("team_id"),
                "college": r.get("college_name") or None,
            })
            n += 1
        print(f"draft {y}: {n} picks")
    pd.DataFrame(recs).to_csv(DATA / "draft.csv", index=False)


def first3(rows, draft_year, stat):
    """Sum a stat over the first 3 seasons; per season take max row (TOT/2TM beats single teams)."""
    per_season = {}
    for r in rows:
        y = season_start(r)
        v = num(r.get(stat))
        if y is None or v is None or not (draft_year <= y <= draft_year + 2):
            continue
        per_season[y] = max(per_season.get(y, 0.0), v)
    return sum(per_season.values()), len(per_season)


def step_nba():
    draft = pd.read_csv(DATA / "draft.csv")
    recs = []
    for i, d in enumerate(draft.itertuples(), 1):
        rec = {"draft_year": d.draft_year, "pick": d.pick,
               "nba_mp_3y": 0.0, "nba_seasons_3y": 0, "nba_ws_3y": 0.0, "cbb_url": None}
        if isinstance(d.player_id, str):
            html = get(f"{BBREF}/players/{d.player_id[0]}/{d.player_id}.html")
            if html:
                soup = soup_of(html)
                totals = table_rows(find_table(soup, "totals", exclude=("playoffs", "college")))
                adv = table_rows(find_table(soup, "advanced", exclude=("playoffs", "college")))
                rec["nba_mp_3y"], rec["nba_seasons_3y"] = first3(totals, d.draft_year, "mp")
                rec["nba_ws_3y"], _ = first3(adv, d.draft_year, "ws")
                a = soup.find("a", href=re.compile(r"sports-reference\.com/cbb/players/"))
                rec["cbb_url"] = a["href"] if a else None
        recs.append(rec)
        if i % 25 == 0:
            print(f"nba: {i}/{len(draft)}")
    pd.DataFrame(recs).to_csv(DATA / "nba.csv", index=False)


# Barttorvik player-season CSVs have no header row. Column order as used by the
# public Barttorvik player dataset; check the John Wall row printed below.
TORVIK_COLS = [
    "player_name", "team", "conf", "GP", "Min_per", "ORtg", "usg", "eFG", "TS_per",
    "ORB_per", "DRB_per", "AST_per", "TO_per", "FTM", "FTA", "FT_per", "twoPM", "twoPA",
    "twoP_per", "TPM", "TPA", "TP_per", "blk_per", "stl_per", "ftr", "yr", "ht", "num",
    "porpag", "adjoe", "pfr", "year", "pid", "type", "rec_rank", "ast_tov", "rimmade",
    "rim_att", "midmade", "mid_att", "rim_pct", "mid_pct", "dunksmade", "dunk_att",
    "dunk_pct", "pick", "drtg", "adrtg", "dporpag", "stops", "bpm", "obpm", "dbpm",
    "gbpm", "mp", "ogbpm", "dgbpm", "oreb", "dreb", "treb", "ast", "stl", "blk", "pts",
]
TORVIK_DIR = DATA / "torvik"


def norm(s):
    s = unicodedata.normalize("NFKD", fix_text(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv"})


# Basketball-Reference college name -> Barttorvik team name
TEAM_ALIASES = {
    "unc": "north carolina", "ole miss": "mississippi", 
    "texas el paso": "utep", "umass": "massachusetts", "ohio university": "ohio",
    "central florida": "ucf", "uconn": "connecticut", "lsu": "lsu", "vcu": "vcu",
    "smu": "smu", "byu": "byu", "usc": "usc", "ucla": "ucla", "unlv": "unlv",
    "pitt": "pittsburgh", "nc state": "north carolina st", "miami fl": "miami fl",
}
# draft name -> name used on Barttorvik, when even the last name differs
NAME_ALIASES = {"dewan hernandez": "dewan huell"}


def norm_team(t):
    t = norm(t).replace(" state", " st")
    return TEAM_ALIASES.get(t, t)


def team_sim(a, b):
    return SequenceMatcher(None, norm_team(a), norm_team(b)).ratio()


def load_torvik():
    """One CSV per season (year 2010 = 2009-10 season). Downloads, or uses files saved by hand."""
    TORVIK_DIR.mkdir(exist_ok=True)
    frames = []
    for y in range(2009, 2024):
        f = TORVIK_DIR / f"{y}.csv"
        if not f.exists():
            url = f"https://barttorvik.com/getadvstats.php?year={y}&csv=1"
            txt = get(url)
            if not txt or txt.lstrip().startswith("<"):
                print(f"  {y}: download blocked -> open {url} in a browser, save it as {f}")
                continue
            f.write_text(txt, encoding="utf-8")
        df = pd.read_csv(f, header=None, encoding_errors="replace", low_memory=False)
        extra = [f"extra_{i}" for i in range(df.shape[1] - len(TORVIK_COLS))]
        df.columns = (TORVIK_COLS + extra)[: df.shape[1]]
        df["season"] = y
        frames.append(df)
    tv = pd.concat(frames, ignore_index=True)
    tv["key"] = tv["player_name"].map(norm)
    sample = tv[(tv["key"] == "john wall") & (tv["season"] == 2010)]
    print("sanity check (John Wall 2009-10, should be Kentucky ~16.6 ppg):")
    print(sample.iloc[:, :12].to_string(index=False) if len(sample) else "  not found!")
    return tv


def step_college():
    draft = pd.read_csv(DATA / "draft.csv")
    df = draft[draft["college"].notna()]  # NCAA players only
    tv = load_torvik()
    recs = []
    for d in df.itertuples():
        key = NAME_ALIASES.get(norm(d.player), norm(d.player))
        pool = tv[tv["season"] <= d.draft_year]
        cand = pool[pool["key"] == key]
        how = "exact"
        if cand.empty:  # nickname: Mo Bamba / Mohamed Bamba, Bam / Edrice Adebayo
            last = key.split()[-1] if key else ""
            cand = pool[pool["key"].str.split().str[-1] == last]
            cand = cand[[team_sim(t, d.college) >= 0.7 for t in cand["team"]]]
            how = "last_name+school"
        rec = {"draft_year": d.draft_year, "pick": d.pick, "cbb_found": False}
        if len(cand):
            cand = cand.assign(team_sim=[team_sim(t, d.college) for t in cand["team"]])
            if "pid" in cand and cand["pid"].nunique() > 1:  # namesakes: keep best team match
                cand = cand[cand["pid"] == cand.sort_values("team_sim").iloc[-1]["pid"]]
            last = cand.sort_values("season").iloc[-1]
            rec.update({"cbb_found": True, "match_type": how,
                        "college_seasons": cand["season"].nunique(),
                        "last_college_season": int(last["season"]),
                        "team_match": round(float(last["team_sim"]), 2)})
            rec.update({"tv_" + k: last[k] for k in last.index
                        if k not in ("key", "team_sim", "season")})
        recs.append(rec)
    out = pd.DataFrame(recs)
    out.to_csv(DATA / "college.csv", index=False)
    print(f"college: matched {out['cbb_found'].sum()}/{len(out)} NCAA picks")


def step_merge():
    df = (pd.read_csv(DATA / "draft.csv")
          .merge(pd.read_csv(DATA / "nba.csv"), on=["draft_year", "pick"], how="left")
          .merge(pd.read_csv(DATA / "college.csv"), on=["draft_year", "pick"], how="left"))
    df.to_csv(DATA / "dataset.csv", index=False)
    print(f"dataset: {len(df)} rows, {df['college'].notna().sum()} NCAA, "
          f"{df['cbb_found'].eq(True).sum()} with college stats")


STEPS = {"draft": step_draft, "nba": step_nba, "college": step_college, "merge": step_merge}

if __name__ == "__main__":
    for name in (sys.argv[1:] or STEPS):
        print(f"== {name} ==")
        STEPS[name]()