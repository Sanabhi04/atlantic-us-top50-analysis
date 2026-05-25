"""
============================================================
  Atlantic Recording Corporation
  United States Top 50 Playlist — Performance & Trend Analysis
============================================================
  Author  : Data Analytics Team
  Dataset : Atlantic_United_States.csv  (27,800 records)
  Columns : date, position, song, artist, popularity,
            duration_ms, album_type, total_tracks,
            is_explicit, album_cover_url
============================================================
"""

# ── Standard library ────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ──────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # headless / no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy import stats

# ── Output folder ────────────────────────────────────────────
import os
OUTPUT_DIR = "atlantic_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Global style ─────────────────────────────────────────────
PALETTE     = ["#1DB954", "#FF6B35", "#2D4059", "#F5A623",
               "#9B59B6", "#E74C3C", "#3498DB", "#1ABC9C"]
BG_COLOR    = "#0D1117"
TEXT_COLOR  = "#E6EDF3"
GRID_COLOR  = "#21262D"
ACCENT      = "#1DB954"

plt.rcParams.update({
    "figure.facecolor"  : BG_COLOR,
    "axes.facecolor"    : "#161B22",
    "axes.edgecolor"    : GRID_COLOR,
    "axes.labelcolor"   : TEXT_COLOR,
    "axes.titlecolor"   : TEXT_COLOR,
    "axes.titlesize"    : 13,
    "axes.titleweight"  : "bold",
    "axes.grid"         : True,
    "grid.color"        : GRID_COLOR,
    "grid.linewidth"    : 0.6,
    "xtick.color"       : TEXT_COLOR,
    "ytick.color"       : TEXT_COLOR,
    "text.color"        : TEXT_COLOR,
    "legend.facecolor"  : "#21262D",
    "legend.edgecolor"  : GRID_COLOR,
    "font.family"       : "DejaVu Sans",
    "figure.dpi"        : 150,
})

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  ✔  Saved → {path}")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 1 — DATA INGESTION & VALIDATION                ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 1 — DATA INGESTION & VALIDATION")
print("═"*60)

# ── 1.1  Load ────────────────────────────────────────────────
df_raw = pd.read_csv("Atlantic_United_States.csv")
print(f"\n  Raw rows loaded : {len(df_raw):,}")
print(f"  Columns         : {df_raw.columns.tolist()}")

# ── 1.2  Parse & sort dates ──────────────────────────────────
df_raw["date"] = pd.to_datetime(df_raw["date"], dayfirst=True)
df_raw.sort_values(["date", "position"], inplace=True)
df_raw.reset_index(drop=True, inplace=True)

# ── 1.3  Validate rank range (1–50) ─────────────────────────
out_of_range = df_raw[~df_raw["position"].between(1, 50)]
print(f"\n  [VALIDATION] Positions outside 1–50 : {len(out_of_range)}")

# ── 1.4  Duplicate song-date check ──────────────────────────
dupes = df_raw.duplicated(subset=["date", "song"], keep=False)
print(f"  [VALIDATION] Duplicate song-date rows : {dupes.sum()}")

# ── 1.5  Missing values ──────────────────────────────────────
missing = df_raw.isnull().sum()
print(f"\n  Missing values per column:\n{missing[missing > 0].to_string() or '  None'}")

# ── 1.6  Standardise artist names ───────────────────────────
df_raw["artist"] = (
    df_raw["artist"]
    .str.strip()
    .str.title()
    .str.replace(r"\s+", " ", regex=True)
)

# ── 1.7  Feature engineering ─────────────────────────────────
df_raw["duration_min"] = df_raw["duration_ms"] / 60_000

# Work on a clean copy
df = df_raw.copy()

print(f"\n  Date range  : {df['date'].min().date()}  →  {df['date'].max().date()}")
print(f"  Unique dates: {df['date'].nunique()}")
print(f"  Unique songs: {df['song'].nunique()}")
print(f"  Unique artists: {df['artist'].nunique()}")

# ── 1.8  Summary bar — data quality ─────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
fig.suptitle("Dataset Overview — Atlantic US Top 50", fontsize=15, fontweight="bold", y=1.02)
labels  = ["Total Records", "Unique Songs", "Unique Artists", "Unique Dates"]
values  = [len(df), df["song"].nunique(), df["artist"].nunique(), df["date"].nunique()]
colors  = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]]
bars    = ax.barh(labels, values, color=colors, height=0.55)
for bar, val in zip(bars, values):
    ax.text(bar.get_width() + max(values)*0.01, bar.get_y() + bar.get_height()/2,
            f"{val:,}", va="center", fontsize=11, color=TEXT_COLOR)
ax.set_xlabel("Count")
ax.set_xlim(0, max(values) * 1.15)
ax.invert_yaxis()
plt.tight_layout()
save(fig, "01_dataset_overview.png")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 2 — FEATURE ENGINEERING                        ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 2 — FEATURE ENGINEERING")
print("═"*60)

# Days on Chart per song
days_on_chart = (
    df.groupby("song")["date"]
    .nunique()
    .rename("days_on_chart")
)

# Average, best rank, volatility
rank_stats = df.groupby("song")["position"].agg(
    avg_rank   = "mean",
    best_rank  = "min",
    rank_vol   = "std"
).fillna(0)

# Popularity: mean & rolling trend score (last 7 appearances vs first 7)
def trend_score(series):
    """Positive = rising, Negative = falling."""
    arr = series.values
    if len(arr) < 4:
        return 0.0
    half = max(len(arr) // 2, 2)
    return float(np.mean(arr[-half:]) - np.mean(arr[:half]))

pop_stats = df.groupby("song")["popularity"].agg(
    avg_popularity = "mean",
    pop_trend      = trend_score
)

# Combine into song-level master table
song_df = (
    days_on_chart.to_frame()
    .join(rank_stats)
    .join(pop_stats)
    .join(df.groupby("song")[["artist","album_type","is_explicit","duration_min","total_tracks"]].first())
    .reset_index()
)

print(f"\n  Song-level feature table shape: {song_df.shape}")
print(song_df[["song","days_on_chart","avg_rank","best_rank","rank_vol","avg_popularity","pop_trend"]].head(8).to_string(index=False))


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 3 — PLAYLIST RANKING ANALYSIS                  ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 3 — PLAYLIST RANKING ANALYSIS")
print("═"*60)

# ── 3.1  Daily rank distribution (violin) ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Playlist Ranking Distribution & Position Heatmap", fontsize=14, fontweight="bold")

# Violin of position distribution across all days
parts = axes[0].violinplot(
    [df[df["date"] == d]["position"].values for d in df["date"].unique()[:30]],
    showmedians=True
)
for pc in parts["bodies"]:
    pc.set_facecolor(ACCENT)
    pc.set_alpha(0.6)
axes[0].set_title("Daily Position Distribution (first 30 days)")
axes[0].set_xlabel("Day index")
axes[0].set_ylabel("Chart Position")
axes[0].invert_yaxis()

# Heatmap: week × position bucket
df["week"]     = df["date"].dt.isocalendar().week.astype(int)
df["pos_band"] = pd.cut(df["position"], bins=[0,10,20,30,40,50],
                         labels=["1–10","11–20","21–30","31–40","41–50"])
heat_data = df.pivot_table(index="pos_band", columns="week", values="popularity",
                            aggfunc="mean")
sns.heatmap(heat_data, ax=axes[1], cmap="YlGn", linewidths=0.3,
            cbar_kws={"label": "Avg Popularity"})
axes[1].set_title("Avg Popularity by Week & Position Band")
axes[1].set_xlabel("ISO Week")
axes[1].set_ylabel("Position Band")
plt.tight_layout()
save(fig, "02_ranking_distribution.png")

# ── 3.2  Rank movement: entry vs exit ───────────────────────
first_appearance = df.groupby("song")["date"].min().rename("entry_date")
last_appearance  = df.groupby("song")["date"].max().rename("exit_date")
movement_df = first_appearance.to_frame().join(last_appearance)
movement_df["lifespan_days"] = (movement_df["exit_date"] - movement_df["entry_date"]).dt.days

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Song Entry / Exit & Lifespan Analysis", fontsize=14, fontweight="bold")

entry_counts = movement_df.resample("W-MON", on="entry_date").size()
exit_counts  = movement_df.resample("W-MON", on="exit_date").size()
axes[0].fill_between(entry_counts.index, entry_counts.values, alpha=0.6,
                      color=PALETTE[0], label="New entries")
axes[0].fill_between(exit_counts.index, exit_counts.values, alpha=0.6,
                      color=PALETTE[1], label="Exits")
axes[0].set_title("Weekly Song Entries vs Exits")
axes[0].set_xlabel("Week")
axes[0].set_ylabel("Songs")
axes[0].legend()

axes[1].hist(movement_df["lifespan_days"], bins=40, color=PALETTE[2],
             edgecolor=BG_COLOR, alpha=0.85)
axes[1].axvline(movement_df["lifespan_days"].median(), color=ACCENT,
                linestyle="--", linewidth=1.8, label=f"Median: {movement_df['lifespan_days'].median():.0f}d")
axes[1].set_title("Distribution of Song Lifespan on Chart")
axes[1].set_xlabel("Days on Chart")
axes[1].set_ylabel("Number of Songs")
axes[1].legend()
plt.tight_layout()
save(fig, "03_entry_exit_lifespan.png")

# ── 3.3  Fast risers & slow decliners ───────────────────────
# Fast riser: best_rank in top 5, entered chart after rank 20
risers = song_df[
    (song_df["best_rank"] <= 5) & (song_df["avg_rank"] > 15)
].nlargest(10, "days_on_chart")

decliners = song_df[
    (song_df["avg_rank"] > 25) & (song_df["rank_vol"] < 5) & (song_df["days_on_chart"] > 30)
].nlargest(10, "days_on_chart")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("Fast Risers & Slow Decliners", fontsize=14, fontweight="bold")

if not risers.empty:
    axes[0].barh(risers["song"].str[:30], risers["best_rank"], color=PALETTE[0], alpha=0.85)
    axes[0].set_title("Fast Risers — Best Rank Achieved (Top 5)")
    axes[0].set_xlabel("Best Rank (lower = better)")
    axes[0].invert_xaxis()
    axes[0].invert_yaxis()

if not decliners.empty:
    axes[1].barh(decliners["song"].str[:30], decliners["avg_rank"],
                  color=PALETTE[1], alpha=0.85)
    axes[1].set_title("Slow Decliners — High Avg Rank, Low Volatility")
    axes[1].set_xlabel("Average Rank")
    axes[1].invert_yaxis()

plt.tight_layout()
save(fig, "04_risers_decliners.png")

print(f"\n  Songs identified as fast risers : {len(risers)}")
print(f"  Songs identified as slow decliners : {len(decliners)}")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 4 — SONG-LEVEL PERFORMANCE                     ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 4 — SONG-LEVEL PERFORMANCE ANALYSIS")
print("═"*60)

# ── 4.1  Longest chart presence ─────────────────────────────
top_longevity = song_df.nlargest(15, "days_on_chart")

fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(top_longevity["song"].str[:35], top_longevity["days_on_chart"],
               color=PALETTE[0], alpha=0.85)
for bar, val in zip(bars, top_longevity["days_on_chart"]):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
            f"{val}d", va="center", fontsize=9, color=TEXT_COLOR)
ax.set_title("Top 15 Songs — Longest Chart Presence")
ax.set_xlabel("Days on Chart")
ax.invert_yaxis()
plt.tight_layout()
save(fig, "05_longest_chart_presence.png")

# ── 4.2  Peak rank vs longevity scatter ─────────────────────
fig, ax = plt.subplots(figsize=(11, 7))
sc = ax.scatter(
    song_df["best_rank"], song_df["days_on_chart"],
    c=song_df["avg_popularity"], cmap="YlGn",
    s=60, alpha=0.75, edgecolors="none"
)
plt.colorbar(sc, ax=ax, label="Avg Popularity")
ax.set_title("Peak Rank vs Chart Longevity (coloured by popularity)")
ax.set_xlabel("Best Rank Achieved (1 = #1)")
ax.set_ylabel("Days on Chart")
ax.invert_xaxis()

# Annotate top 10 longest
for _, row in top_longevity.head(10).iterrows():
    ax.annotate(row["song"][:20],
                (row["best_rank"], row["days_on_chart"]),
                fontsize=7, color=TEXT_COLOR, alpha=0.85,
                xytext=(4, 2), textcoords="offset points")
plt.tight_layout()
save(fig, "06_peak_rank_vs_longevity.png")

# ── 4.3  Highest avg popularity ─────────────────────────────
top_pop = song_df.nlargest(15, "avg_popularity")
fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(top_pop["song"].str[:35], top_pop["avg_popularity"],
               color=PALETTE[3], alpha=0.85)
for bar, val in zip(bars, top_pop["avg_popularity"]):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
            f"{val:.1f}", va="center", fontsize=9, color=TEXT_COLOR)
ax.set_title("Top 15 Songs — Highest Average Popularity Score")
ax.set_xlabel("Average Popularity (0–100)")
ax.invert_yaxis()
plt.tight_layout()
save(fig, "07_highest_avg_popularity.png")

print(f"\n  Most days on chart: {top_longevity.iloc[0]['song']}  ({int(top_longevity.iloc[0]['days_on_chart'])} days)")
print(f"  Highest avg popularity: {top_pop.iloc[0]['song']}  ({top_pop.iloc[0]['avg_popularity']:.1f})")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 5 — ARTIST PERFORMANCE ANALYSIS                ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 5 — ARTIST PERFORMANCE ANALYSIS")
print("═"*60)

artist_stats = df.groupby("artist").agg(
    unique_songs   = ("song",  "nunique"),
    total_days     = ("date",  "nunique"),
    avg_popularity = ("popularity", "mean"),
    best_rank      = ("position",   "min"),
    avg_rank       = ("position",   "mean"),
).reset_index()

top_artists = artist_stats.nlargest(15, "total_days")
print(f"\n  Top 5 artists by total days on chart:")
print(top_artists[["artist","unique_songs","total_days","avg_popularity"]].head().to_string(index=False))

# ── 5.1  Artist dominance bar ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Artist Dominance — US Top 50", fontsize=14, fontweight="bold")

axes[0].barh(top_artists["artist"].str[:25], top_artists["total_days"],
             color=PALETTE[4], alpha=0.85)
axes[0].set_title("Top 15 Artists — Total Days on Chart")
axes[0].set_xlabel("Days")
axes[0].invert_yaxis()

axes[1].scatter(
    artist_stats["unique_songs"], artist_stats["total_days"],
    c=artist_stats["avg_popularity"], cmap="plasma",
    s=70, alpha=0.75, edgecolors="none"
)
plt.colorbar(axes[1].collections[0], ax=axes[1], label="Avg Popularity")
axes[1].set_title("Unique Songs vs Total Chart Days")
axes[1].set_xlabel("Unique Songs on Chart")
axes[1].set_ylabel("Total Days on Chart")

# Annotate top 10
for _, row in artist_stats.nlargest(10, "total_days").iterrows():
    axes[1].annotate(row["artist"][:15],
                     (row["unique_songs"], row["total_days"]),
                     fontsize=7, color=TEXT_COLOR, alpha=0.85,
                     xytext=(3, 2), textcoords="offset points")
plt.tight_layout()
save(fig, "08_artist_dominance.png")

# ── 5.2  Artist dominance over time (top 5) ─────────────────
top5_artists = top_artists["artist"].head(5).tolist()
dom_time = (
    df[df["artist"].isin(top5_artists)]
    .groupby(["date", "artist"])["position"]
    .min()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(14, 5))
for i, artist in enumerate(top5_artists):
    sub = dom_time[dom_time["artist"] == artist]
    ax.plot(sub["date"], sub["position"], linewidth=1.5,
            color=PALETTE[i], label=artist, alpha=0.85)
ax.set_title("Top 5 Artists — Best Daily Rank Over Time")
ax.set_xlabel("Date")
ax.set_ylabel("Best Rank (lower = better)")
ax.invert_yaxis()
ax.legend(fontsize=9)
plt.tight_layout()
save(fig, "09_artist_rank_over_time.png")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 6 — POPULARITY SCORE ANALYTICS                 ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 6 — POPULARITY SCORE ANALYTICS")
print("═"*60)

# ── 6.1  Popularity vs rank correlation ─────────────────────
corr, pval = stats.pearsonr(df["position"], df["popularity"])
print(f"\n  Pearson correlation (position vs popularity): r = {corr:.4f}  (p = {pval:.2e})")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Popularity vs Chart Rank Correlation", fontsize=14, fontweight="bold")

axes[0].hexbin(df["position"], df["popularity"], gridsize=30,
               cmap="YlGn", mincnt=1)
axes[0].set_title(f"Hexbin: Position vs Popularity  (r = {corr:.3f})")
axes[0].set_xlabel("Chart Position")
axes[0].set_ylabel("Popularity Score")

# Average popularity by position
pop_by_pos = df.groupby("position")["popularity"].mean()
axes[1].bar(pop_by_pos.index, pop_by_pos.values, color=PALETTE[0], alpha=0.8)
z = np.polyfit(pop_by_pos.index, pop_by_pos.values, 1)
p = np.poly1d(z)
axes[1].plot(pop_by_pos.index, p(pop_by_pos.index), "--", color=PALETTE[1],
             linewidth=2, label="Trend line")
axes[1].set_title("Average Popularity by Chart Position")
axes[1].set_xlabel("Chart Position")
axes[1].set_ylabel("Avg Popularity")
axes[1].legend()
plt.tight_layout()
save(fig, "10_popularity_vs_rank.png")

# ── 6.2  Popularity distribution by tier ────────────────────
df["tier"] = pd.cut(df["position"], bins=[0,10,20,50],
                     labels=["Top 10","Top 11–20","Top 21–50"])

fig, ax = plt.subplots(figsize=(11, 5))
for i, tier in enumerate(["Top 10","Top 11–20","Top 21–50"]):
    sub = df[df["tier"] == tier]["popularity"]
    ax.hist(sub, bins=30, alpha=0.6, color=PALETTE[i],
            label=f"{tier}  (μ={sub.mean():.1f})", density=True)
ax.set_title("Popularity Distribution — Top 10 vs Top 20 vs Top 50")
ax.set_xlabel("Popularity Score")
ax.set_ylabel("Density")
ax.legend()
plt.tight_layout()
save(fig, "11_popularity_distribution_tiers.png")

# ── 6.3  Rank volatility vs popularity stability ─────────────
fig, ax = plt.subplots(figsize=(10, 6))
pop_stability = df.groupby("song")["popularity"].std().rename("pop_std").fillna(0)
combined = song_df.set_index("song").join(pop_stability)

sc = ax.scatter(
    combined["rank_vol"], combined["pop_std"],
    c=combined["days_on_chart"], cmap="coolwarm",
    s=50, alpha=0.7, edgecolors="none"
)
plt.colorbar(sc, ax=ax, label="Days on Chart")
ax.set_title("Rank Volatility vs Popularity Stability")
ax.set_xlabel("Rank Volatility (Std Dev of Position)")
ax.set_ylabel("Popularity Instability (Std Dev of Popularity)")
plt.tight_layout()
save(fig, "12_volatility_vs_stability.png")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 7 — CONTENT ATTRIBUTE ANALYSIS                 ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 7 — CONTENT ATTRIBUTE ANALYSIS")
print("═"*60)

# ── 7.1  Explicit vs non-explicit ───────────────────────────
expl_stats = df.groupby("is_explicit")[["popularity","position"]].mean().reset_index()
expl_stats["label"] = expl_stats["is_explicit"].map({True: "Explicit", False: "Non-Explicit"})

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Explicit vs Non-Explicit Song Performance", fontsize=14, fontweight="bold")

axes[0].bar(expl_stats["label"], expl_stats["popularity"],
            color=[PALETTE[1], PALETTE[0]], alpha=0.85)
axes[0].set_title("Average Popularity")
axes[0].set_ylabel("Popularity Score")

axes[1].bar(expl_stats["label"], expl_stats["position"],
            color=[PALETTE[1], PALETTE[0]], alpha=0.85)
axes[1].set_title("Average Chart Position (lower = better)")
axes[1].set_ylabel("Avg Position")
axes[1].invert_yaxis()

expl_count = df.drop_duplicates("song").groupby("is_explicit").size()
axes[2].pie(expl_count.values,
            labels=["Non-Explicit","Explicit"],
            colors=[PALETTE[0], PALETTE[1]],
            autopct="%1.1f%%", startangle=90,
            textprops={"color": TEXT_COLOR})
axes[2].set_title("Share of Unique Songs")
plt.tight_layout()
save(fig, "13_explicit_analysis.png")

t_stat, p_val = stats.ttest_ind(
    df[df["is_explicit"]]["popularity"],
    df[~df["is_explicit"]]["popularity"]
)
print(f"\n  [T-TEST] Explicit vs Non-Explicit popularity: t={t_stat:.3f}, p={p_val:.4f}")

# ── 7.2  Album type comparison ───────────────────────────────
album_stats = df.groupby("album_type")[["popularity","position"]].mean().reset_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Performance by Album Type", fontsize=14, fontweight="bold")

axes[0].bar(album_stats["album_type"], album_stats["popularity"],
            color=PALETTE[:3], alpha=0.85)
axes[0].set_title("Average Popularity by Album Type")
axes[0].set_ylabel("Avg Popularity")

axes[1].bar(album_stats["album_type"], album_stats["position"],
            color=PALETTE[:3], alpha=0.85)
axes[1].set_title("Average Chart Position by Album Type")
axes[1].set_ylabel("Avg Position (lower = better)")
axes[1].invert_yaxis()
plt.tight_layout()
save(fig, "14_album_type_performance.png")

# ── 7.3  Duration impact ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Song Duration Impact on Popularity & Rank", fontsize=14, fontweight="bold")

axes[0].hexbin(df["duration_min"], df["popularity"], gridsize=25, cmap="YlGn", mincnt=1)
axes[0].set_title("Duration vs Popularity")
axes[0].set_xlabel("Duration (minutes)")
axes[0].set_ylabel("Popularity Score")

# Duration buckets
df["dur_bucket"] = pd.cut(df["duration_min"],
                           bins=[0, 2, 3, 4, 5, 100],
                           labels=["<2 min","2–3 min","3–4 min","4–5 min",">5 min"])
dur_pop = df.groupby("dur_bucket", observed=True)["popularity"].mean()
axes[1].bar(dur_pop.index.astype(str), dur_pop.values,
            color=PALETTE[5], alpha=0.85)
axes[1].set_title("Avg Popularity by Duration Bucket")
axes[1].set_xlabel("Duration Bucket")
axes[1].set_ylabel("Avg Popularity")
plt.tight_layout()
save(fig, "15_duration_impact.png")

dur_corr, dur_pval = stats.pearsonr(df["duration_min"], df["popularity"])
print(f"  [CORR] Duration vs Popularity: r = {dur_corr:.4f}  (p = {dur_pval:.4f})")

# ── 7.4  Total tracks (album size) vs success ───────────────
fig, ax = plt.subplots(figsize=(11, 5))
ax.hexbin(df["total_tracks"], df["popularity"], gridsize=30, cmap="plasma", mincnt=1)
ax.set_title("Album Size (Total Tracks) vs Song Popularity")
ax.set_xlabel("Total Tracks in Album")
ax.set_ylabel("Popularity Score")
plt.tight_layout()
save(fig, "16_album_size_vs_popularity.png")

tracks_corr, _ = stats.pearsonr(df["total_tracks"], df["popularity"])
print(f"  [CORR] Total tracks vs Popularity: r = {tracks_corr:.4f}")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 8 — EXECUTIVE SUMMARY DASHBOARD                ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 8 — EXECUTIVE SUMMARY DASHBOARD")
print("═"*60)

fig = plt.figure(figsize=(20, 12))
fig.suptitle("Atlantic Recording Corporation — US Top 50 Executive Summary",
             fontsize=18, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.45)

# KPI tiles (top row)
kpis = [
    ("Total Records",      f"{len(df):,}",                    PALETTE[0]),
    ("Unique Songs",       f"{df['song'].nunique():,}",        PALETTE[1]),
    ("Unique Artists",     f"{df['artist'].nunique():,}",      PALETTE[2]),
    ("Avg Popularity",     f"{df['popularity'].mean():.1f}",   PALETTE[3]),
]
for i, (label, value, color) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor(color)
    ax.text(0.5, 0.60, value,   transform=ax.transAxes,
            ha="center", va="center", fontsize=22, fontweight="bold", color="white")
    ax.text(0.5, 0.22, label,   transform=ax.transAxes,
            ha="center", va="center", fontsize=11, color="white", alpha=0.9)
    ax.set_xticks([]); ax.set_yticks([])

# Weekly popularity trend
ax2 = fig.add_subplot(gs[1, :2])
weekly_pop = df.resample("W-MON", on="date")["popularity"].mean()
ax2.plot(weekly_pop.index, weekly_pop.values, color=ACCENT, linewidth=2)
ax2.fill_between(weekly_pop.index, weekly_pop.values, alpha=0.25, color=ACCENT)
ax2.set_title("Weekly Average Popularity Trend")
ax2.set_ylabel("Avg Popularity")

# Top 5 artists by days
ax3 = fig.add_subplot(gs[1, 2:])
top5 = artist_stats.nlargest(5, "total_days")
ax3.barh(top5["artist"].str[:20], top5["total_days"], color=PALETTE[4], alpha=0.85)
ax3.set_title("Top 5 Artists — Total Chart Days")
ax3.set_xlabel("Days")
ax3.invert_yaxis()

# Explicit pie
ax4 = fig.add_subplot(gs[2, 0])
ec = df.drop_duplicates("song").groupby("is_explicit").size()
ax4.pie(ec.values, labels=["Non-Explicit","Explicit"],
        colors=[PALETTE[0], PALETTE[1]], autopct="%1.0f%%", startangle=90,
        textprops={"color": TEXT_COLOR, "fontsize": 9})
ax4.set_title("Explicit Split")

# Album type popularity
ax5 = fig.add_subplot(gs[2, 1])
ax5.bar(album_stats["album_type"], album_stats["popularity"],
        color=PALETTE[:3], alpha=0.85)
ax5.set_title("Avg Pop by Album Type")
ax5.set_ylabel("Popularity")

# Duration distribution
ax6 = fig.add_subplot(gs[2, 2])
ax6.hist(df["duration_min"], bins=40, color=PALETTE[5], alpha=0.8, edgecolor=BG_COLOR)
ax6.axvline(df["duration_min"].median(), color=ACCENT, linestyle="--",
            linewidth=1.8, label=f"Median {df['duration_min'].median():.1f} min")
ax6.set_title("Song Duration Distribution")
ax6.set_xlabel("Duration (min)")
ax6.legend(fontsize=8)

# Popularity tier box
ax7 = fig.add_subplot(gs[2, 3])
tier_data = [df[df["tier"] == t]["popularity"].values for t in ["Top 10","Top 11–20","Top 21–50"]]
bp = ax7.boxplot(tier_data, labels=["T10","T11-20","T21-50"], patch_artist=True,
                  medianprops=dict(color="white", linewidth=2))
for patch, color in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
ax7.set_title("Popularity by Tier")
ax7.set_ylabel("Popularity Score")

save(fig, "00_executive_summary.png")


# ╔══════════════════════════════════════════════════════════╗
# ║  SECTION 9 — EXPORT SUMMARY CSV                         ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  SECTION 9 — EXPORT SUMMARY CSV FILES")
print("═"*60)

# Song-level summary
song_export = song_df[[
    "song","artist","album_type","is_explicit",
    "days_on_chart","avg_rank","best_rank","rank_vol",
    "avg_popularity","pop_trend","duration_min","total_tracks"
]].round(2)
song_export.to_csv(os.path.join(OUTPUT_DIR, "song_summary.csv"), index=False)
print(f"  ✔  song_summary.csv  ({len(song_export):,} rows)")

# Artist-level summary
artist_stats.round(2).to_csv(os.path.join(OUTPUT_DIR, "artist_summary.csv"), index=False)
print(f"  ✔  artist_summary.csv  ({len(artist_stats):,} rows)")


# ╔══════════════════════════════════════════════════════════╗
# ║  FINAL SUMMARY PRINT                                    ║
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "═"*60)
print("  ANALYSIS COMPLETE")
print("═"*60)
print(f"\n  Output folder : {os.path.abspath(OUTPUT_DIR)}/")
print("\n  Charts generated:")
charts = [
    "00_executive_summary.png        — Full KPI dashboard",
    "01_dataset_overview.png         — Dataset size overview",
    "02_ranking_distribution.png     — Daily rank violin + heatmap",
    "03_entry_exit_lifespan.png      — Entry / exit / lifespan",
    "04_risers_decliners.png         — Fast risers & slow decliners",
    "05_longest_chart_presence.png   — Top 15 by days on chart",
    "06_peak_rank_vs_longevity.png   — Peak rank vs longevity scatter",
    "07_highest_avg_popularity.png   — Top 15 avg popularity",
    "08_artist_dominance.png         — Artist dominance overview",
    "09_artist_rank_over_time.png    — Top 5 artist rank trend",
    "10_popularity_vs_rank.png       — Popularity-rank correlation",
    "11_popularity_distribution_tiers.png — Popularity by tier",
    "12_volatility_vs_stability.png  — Rank vol vs pop stability",
    "13_explicit_analysis.png        — Explicit performance",
    "14_album_type_performance.png   — Album type breakdown",
    "15_duration_impact.png          — Duration impact",
    "16_album_size_vs_popularity.png — Album size vs popularity",
]
for c in charts:
    print(f"    {c}")

print("\n  CSVs exported:")
print("    song_summary.csv     — Per-song metrics")
print("    artist_summary.csv   — Per-artist metrics")
print("\n  Done ✔\n")
