#!/usr/bin/env python3
"""
EDA for the NBA draft success dataset (data/dataset.csv from scrape.py).

Usage:
  pip install pandas matplotlib
  python eda.py

Writes plots + tables to eda/ and prints the numbers for the HW7 report.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

THRESHOLDS = [500, 1000, 2000, 3000]  # candidate success thresholds (NBA minutes, seasons 1-3)
MAIN = 2000                           # threshold used for the success plots
TRAIN_END = 2016                      # temporal split: train <= 2016, test >= 2017
KEY_STATS = {                         # Barttorvik columns worth comparing
    "tv_usg": "Usage %", "tv_ORtg": "Offensive rating", "tv_TS_per": "True shooting %",
    "tv_bpm": "Box plus/minus", "tv_AST_per": "Assist %", "tv_DRB_per": "Def. rebound %",
    "tv_blk_per": "Block %", "tv_stl_per": "Steal %", "tv_Min_per": "Minutes %",
    "tv_rec_rank": "Recruiting rank (RSCI-style)", "college_seasons": "College seasons",
}

OUT = Path("eda")
OUT.mkdir(exist_ok=True)
df = pd.read_csv("data/dataset.csv", low_memory=False)
df["ncaa"] = df["college"].notna()
df["success"] = df["nba_mp_3y"] >= MAIN
for c in KEY_STATS:
    if c in df:
        df[c] = pd.to_numeric(df[c], errors="coerce")
ncaa = df[df["ncaa"] & df["cbb_found"].eq(True)]

line = "-" * 60
print(line)
print(f"Picks: {len(df)}  |  NCAA: {df['ncaa'].sum()}  |  NCAA with college stats: {len(ncaa)}")
print(f"Never played an NBA minute: {(df['nba_mp_3y'] == 0).sum()}")
print(f"Train (<= {TRAIN_END}): {(df['draft_year'] <= TRAIN_END).sum()} picks, "
      f"test (>= {TRAIN_END + 1}): {(df['draft_year'] > TRAIN_END).sum()} picks")

# ---- 1. minutes distribution + threshold options ----
print(line + "\nShare of players reaching each threshold (minutes in seasons 1-3):")
rows = []
for t in THRESHOLDS:
    rows.append({"threshold": t,
                 "all_picks": round((df["nba_mp_3y"] >= t).mean(), 3),
                 "ncaa_picks": round((ncaa["nba_mp_3y"] >= t).mean(), 3)})
thr = pd.DataFrame(rows)
print(thr.to_string(index=False))
thr.to_csv(OUT / "thresholds.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(df["nba_mp_3y"], bins=40, color="#4C72B0")
for t in THRESHOLDS:
    ax.axvline(t, ls="--", lw=1, color="#C44E52" if t == MAIN else "grey")
ax.set(title="NBA minutes in first three seasons (all 836 picks)",
       xlabel="Minutes, seasons 1-3", ylabel="Players")
fig.tight_layout()
fig.savefig(OUT / "01_minutes_hist.png", dpi=150)

# ---- 2. success rate by draft position ----
bins = [0, 10, 20, 30, 45, 60]
labels = ["1-10", "11-20", "21-30", "31-45", "46-60"]
df["pick_bin"] = pd.cut(df["pick"], bins=bins, labels=labels)
by_pick = df.groupby("pick_bin", observed=True)["success"].agg(["mean", "size"])
print(line + f"\nSuccess rate (>= {MAIN} min) by pick range:")
print(by_pick.round(3).to_string())
by_pick.to_csv(OUT / "success_by_pick.csv")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(by_pick.index.astype(str), by_pick["mean"], color="#55A868")
ax.set(title=f"Share reaching {MAIN} NBA minutes in 3 seasons, by pick",
       xlabel="Draft pick", ylabel="Success rate", ylim=(0, 1))
fig.tight_layout()
fig.savefig(OUT / "02_success_by_pick.png", dpi=150)

# ---- 3. success rate by draft year (is it stable over time?) ----
by_year = df.groupby("draft_year")["success"].mean()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(by_year.index, by_year.values, marker="o")
ax.axvline(TRAIN_END + 0.5, ls="--", color="grey")
ax.text(TRAIN_END + 0.6, 0.95, "test", va="top")
ax.text(TRAIN_END + 0.4, 0.95, "train", va="top", ha="right")
ax.set(title=f"Success rate (>= {MAIN} min) by draft year", xlabel="Draft year",
       ylabel="Success rate", ylim=(0, 1))
fig.tight_layout()
fig.savefig(OUT / "03_success_by_year.png", dpi=150)

# ---- 4. missing values ----
miss = ncaa.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0].round(3)
print(line + "\nColumns with missing values (NCAA players with stats), top 15:")
print(miss.head(15).to_string())
miss.to_csv(OUT / "missing_values.csv", header=["share_missing"])

# ---- 5. key stats: successful vs not ----
stats = [c for c in KEY_STATS if c in ncaa and ncaa[c].notna().sum() > 50]
comp = ncaa.groupby("success")[stats].median().T
comp.columns = ["not successful", "successful"]
comp.index = [KEY_STATS[c] for c in comp.index]
print(line + f"\nMedian college stats, successful (>= {MAIN} min) vs not:")
print(comp.round(1).to_string())
comp.to_csv(OUT / "stats_by_success.csv")

n = len(stats)
cols = 4
fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(14, 3.2 * ((n + cols - 1) // cols)))
for ax, c in zip(axes.flat, stats):
    data = [ncaa.loc[~ncaa["success"], c].dropna(), ncaa.loc[ncaa["success"], c].dropna()]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks([1, 2], ["no", "yes"])
    ax.set_title(KEY_STATS[c], fontsize=10)
for ax in list(axes.flat)[n:]:
    ax.axis("off")
fig.suptitle(f"College stats by NBA success (>= {MAIN} min in 3 seasons)")
fig.tight_layout()
fig.savefig(OUT / "04_stats_by_success.png", dpi=150)

# ---- 6. correlation with minutes (Spearman, robust to skew) ----
corr = ncaa[stats + ["pick", "nba_mp_3y"]].corr(method="spearman")["nba_mp_3y"].drop("nba_mp_3y")
corr = corr.sort_values()
corr.index = [KEY_STATS.get(c, "Draft pick") for c in corr.index]
print(line + "\nSpearman correlation with NBA minutes (seasons 1-3):")
print(corr.round(2).to_string())

fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(corr.index, corr.values, color=["#C44E52" if v < 0 else "#4C72B0" for v in corr.values])
ax.axvline(0, color="black", lw=0.8)
ax.set(title="Spearman correlation with NBA minutes (seasons 1-3)", xlabel="rho")
fig.tight_layout()
fig.savefig(OUT / "05_correlations.png", dpi=150)

print(line + f"\nPlots and tables written to {OUT.resolve()}")