#!/usr/bin/env python3
"""
🎬 Movie Analytics Programme
Data sourced from Kaggle: rounakbanik/the-movies-dataset
"""

import sys
import json
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
DATA_DIR       = Path("data")
REPORTS_DIR    = Path("reports")
FIGURES_DIR    = REPORTS_DIR / "figures"

PALETTE = {
    "bg":        "#0d0d14",
    "surface":   "#16161f",
    "accent":    "#e8c547",
    "accent2":   "#e87b47",
    "text":      "#f0eee8",
    "muted":     "#6b6878",
    "red":       "#e84747",
    "green":     "#47e89c",
    "blue":      "#478ee8",
}

# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────
def header(title: str):
    width = 70
    print(f"\n{'─'*width}")
    print(f"  🎬  {title.upper()}")
    print(f"{'─'*width}")

def subheader(title: str):
    print(f"\n  ▶  {title}")
    print(f"  {'─'*50}")

def info(msg: str):  print(f"  ℹ  {msg}")
def ok(msg: str):    print(f"  ✓  {msg}")
def warn(msg: str):  print(f"  ⚠  {msg}")
def err(msg: str):   print(f"  ✗  {msg}"); sys.exit(1)

def fmt_num(n, decimals=2):
    if pd.isna(n): return "N/A"
    if abs(n) >= 1_000_000_000: return f"${n/1e9:.{decimals}f}B"
    if abs(n) >= 1_000_000:     return f"${n/1e6:.{decimals}f}M"
    if abs(n) >= 1_000:         return f"${n/1e3:.{decimals}f}K"
    return f"{n:.{decimals}f}"

# ─────────────────────────────────────────────────────────────────
# 1. DATA ACQUISITION
# ─────────────────────────────────────────────────────────────────
def acquire_data():
    header("Data Acquisition")
    DATA_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    movies_csv  = DATA_DIR / "movies_metadata.csv"
    credits_csv = DATA_DIR / "credits.csv"

    if all(f.exists() for f in [movies_csv, credits_csv]):
        ok("Datasets found in data/ — skipping download.")
        return

    err(
        "Dataset CSVs not found in data/.\n"
        "  -> Download the ZIP from your browser (must be logged in to Kaggle):\n"
        "     https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset\n"
        "  -> Then run:\n"
        "     mkdir -p data && mv ~/Downloads/the-movies-dataset.zip data/\n"
        "     cd data && unzip the-movies-dataset.zip && cd .."
    )

# ─────────────────────────────────────────────────────────────────
# 2. LOADING & CLEANING
# ─────────────────────────────────────────────────────────────────
def load_and_clean():
    header("Loading & Cleaning")

    # ── movies_metadata ──────────────────────────────────────────
    info("Loading movies_metadata.csv …")
    movies = pd.read_csv(
        DATA_DIR / "movies_metadata.csv",
        low_memory=False,
        on_bad_lines="skip",
    )
    info(f"Raw rows: {len(movies):,}")

    # Keep useful columns
    keep = [
        "id","title","release_date","budget","revenue",
        "runtime","vote_average","vote_count","genres",
        "production_companies","production_countries",
        "spoken_languages","original_language","popularity",
        "overview","status","adult",
    ]
    movies = movies[[c for c in keep if c in movies.columns]].copy()

    # Parse dates & numeric
    movies["release_date"] = pd.to_datetime(movies["release_date"], errors="coerce")
    movies["year"]         = movies["release_date"].dt.year
    movies["decade"]       = (movies["year"] // 10 * 10).astype("Int64")

    for col in ["budget","revenue","runtime","vote_average","vote_count","popularity"]:
        movies[col] = pd.to_numeric(movies[col], errors="coerce")

    # Remove bad IDs
    movies = movies[pd.to_numeric(movies["id"], errors="coerce").notna()]
    movies["id"] = movies["id"].astype(int)

    # Zero-budget / zero-revenue → NaN (they are really unknown)
    movies.loc[movies["budget"]  < 1_000, "budget"]  = np.nan
    movies.loc[movies["revenue"] < 1_000, "revenue"] = np.nan

    # ROI
    movies["roi"] = (movies["revenue"] - movies["budget"]) / movies["budget"] * 100

    # Parse JSON-like columns
    def extract_names(cell, key="name"):
        try:
            lst = json.loads(str(cell).replace("'", '"'))
            return [d[key] for d in lst if isinstance(d, dict) and key in d]
        except Exception:
            return []

    movies["genre_list"]   = movies["genres"].apply(extract_names)
    movies["company_list"] = movies["production_companies"].apply(extract_names)
    movies["country_list"] = movies["production_countries"].apply(extract_names)
    movies["lang_list"]    = movies["spoken_languages"].apply(extract_names)

    # Adult filter
    movies = movies[movies["adult"].astype(str).str.lower() != "true"]

    # Status filter
    released = movies[movies["status"] == "Released"].copy()
    ok(f"Clean released rows: {len(released):,}")

    # ── credits ──────────────────────────────────────────────────
    credits_path = DATA_DIR / "credits.csv"
    credits = None
    if credits_path.exists():
        info("Loading credits.csv …")
        credits = pd.read_csv(credits_path, low_memory=False)
        credits["id"] = pd.to_numeric(credits["id"], errors="coerce").astype("Int64")

        def extract_director(crew_str):
            try:
                crew = json.loads(str(crew_str).replace("'", '"'))
                for member in crew:
                    if isinstance(member, dict) and member.get("job") == "Director":
                        return member.get("name")
            except Exception:
                pass
            return None

        credits["director"] = credits["crew"].apply(extract_director)

        def top_cast(cast_str, n=5):
            try:
                cast = json.loads(str(cast_str).replace("'", '"'))
                return [m["name"] for m in cast[:n] if isinstance(m, dict)]
            except Exception:
                return []

        credits["top_cast"] = credits["cast"].apply(top_cast)
        credits = credits[["id","director","top_cast"]]
        released["id_int"] = released["id"]
        released = released.merge(credits, left_on="id_int", right_on="id", how="left", suffixes=("","_c"))
        ok("Credits merged.")

    # ── ratings ──────────────────────────────────────────────────
    ratings_path = DATA_DIR / "ratings.csv"
    ratings = None
    if ratings_path.exists():
        info("Loading ratings.csv (may take a moment) …")
        ratings = pd.read_csv(ratings_path, low_memory=False)
        ok(f"Ratings rows: {len(ratings):,}")

    return released, ratings

# ─────────────────────────────────────────────────────────────────
# 3. ANALYTICS
# ─────────────────────────────────────────────────────────────────
def run_analytics(df: pd.DataFrame, ratings: pd.DataFrame | None):
    header("Analytics Summary")

    # ── Overview ─────────────────────────────────────────────────
    subheader("Dataset Overview")
    total     = len(df)
    with_budg = df["budget"].notna().sum()
    with_rev  = df["revenue"].notna().sum()
    date_span = f"{int(df['year'].min())} – {int(df['year'].max())}"

    rows = [
        ("Total released films",    f"{total:,}"),
        ("Films with budget data",  f"{with_budg:,}  ({with_budg/total*100:.1f}%)"),
        ("Films with revenue data", f"{with_rev:,}  ({with_rev/total*100:.1f}%)"),
        ("Year range",              date_span),
        ("Unique languages",        f"{df['original_language'].nunique()}"),
        ("Unique genres",           f"{len({g for gl in df['genre_list'] for g in gl})}"),
    ]
    for label, val in rows:
        print(f"     {label:<35} {val}")

    # ── Top Grossing ─────────────────────────────────────────────
    subheader("Top 10 Highest-Grossing Films")
    top_gross = (
        df.dropna(subset=["revenue"])
          .nlargest(10, "revenue")[["title","year","revenue","budget","vote_average"]]
          .reset_index(drop=True)
    )
    top_gross.index += 1
    top_gross["revenue"] = top_gross["revenue"].apply(fmt_num)
    top_gross["budget"]  = top_gross["budget"].apply(fmt_num)
    top_gross["year"]    = top_gross["year"].astype("Int64")
    print(top_gross.to_string())

    # ── Best ROI ─────────────────────────────────────────────────
    subheader("Top 10 Best ROI Films (min budget $1M)")
    best_roi = (
        df[df["budget"] >= 1_000_000]
          .dropna(subset=["roi"])
          .nlargest(10, "roi")[["title","year","budget","revenue","roi"]]
          .reset_index(drop=True)
    )
    best_roi.index += 1
    best_roi["budget"]  = best_roi["budget"].apply(fmt_num)
    best_roi["revenue"] = best_roi["revenue"].apply(fmt_num)
    best_roi["roi"]     = best_roi["roi"].apply(lambda x: f"{x:,.0f}%")
    print(best_roi.to_string())

    # ── Genre Stats ───────────────────────────────────────────────
    subheader("Genre Performance")
    genre_rows = []
    exploded = df.explode("genre_list").rename(columns={"genre_list": "genre"})
    exploded = exploded[exploded["genre"].notna() & (exploded["genre"] != "")]
    for genre, grp in exploded.groupby("genre"):
        genre_rows.append({
            "genre":       genre,
            "count":       len(grp),
            "avg_rating":  grp["vote_average"].mean(),
            "avg_revenue": grp["revenue"].mean(),
            "avg_roi":     grp["roi"].mean(),
        })
    genre_df = (
        pd.DataFrame(genre_rows)
          .sort_values("count", ascending=False)
          .head(15)
          .reset_index(drop=True)
    )
    genre_df.index += 1
    genre_df["avg_rating"]  = genre_df["avg_rating"].round(2)
    genre_df["avg_revenue"] = genre_df["avg_revenue"].apply(fmt_num)
    genre_df["avg_roi"]     = genre_df["avg_roi"].apply(lambda x: f"{x:,.1f}%" if pd.notna(x) else "N/A")
    print(genre_df.to_string())

    # ── Directors ─────────────────────────────────────────────────
    if "director" in df.columns:
        subheader("Top 10 Directors by Total Revenue")
        dir_df = (
            df.dropna(subset=["director","revenue"])
              .groupby("director")
              .agg(films=("title","count"), total_revenue=("revenue","sum"),
                   avg_rating=("vote_average","mean"))
              .query("films >= 3")
              .nlargest(10, "total_revenue")
              .reset_index()
        )
        dir_df.index += 1
        dir_df["total_revenue"] = dir_df["total_revenue"].apply(fmt_num)
        dir_df["avg_rating"]    = dir_df["avg_rating"].round(2)
        print(dir_df.to_string())

    # ── Decade Trends ─────────────────────────────────────────────
    subheader("Production Trends by Decade")
    decade_df = (
        df.dropna(subset=["decade"])
          .groupby("decade")
          .agg(films=("title","count"),
               avg_budget=("budget","mean"),
               avg_revenue=("revenue","mean"),
               avg_rating=("vote_average","mean"))
          .reset_index()
          .query("decade >= 1960")
    )
    decade_df["avg_budget"]  = decade_df["avg_budget"].apply(fmt_num)
    decade_df["avg_revenue"] = decade_df["avg_revenue"].apply(fmt_num)
    decade_df["avg_rating"]  = decade_df["avg_rating"].round(2)
    decade_df["decade"]      = decade_df["decade"].astype(int).astype(str) + "s"
    print(decade_df.to_string(index=False))

    # ── Language share ────────────────────────────────────────────
    subheader("Top Languages by Film Count")
    lang = (
        df["original_language"]
          .value_counts()
          .head(10)
          .reset_index()
    )
    lang.columns = ["language","count"]
    lang["share"] = (lang["count"] / lang["count"].sum() * 100).round(1)
    print(lang.to_string(index=False))

    return genre_df, exploded, decade_df

# ─────────────────────────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────
def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["surface"],
        "axes.edgecolor":    PALETTE["muted"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["muted"],
        "ytick.color":       PALETTE["muted"],
        "text.color":        PALETTE["text"],
        "grid.color":        PALETTE["muted"],
        "grid.alpha":        0.25,
        "grid.linestyle":    "--",
        "font.family":       "DejaVu Sans",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

def save_fig(name: str):
    path = FIGURES_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    ok(f"Saved → {path}")


def plot_dashboard(df, exploded, ratings):
    header("Generating Visualisations")
    apply_dark_style()

    # ── Fig 1: Master Dashboard ───────────────────────────────────
    fig = plt.figure(figsize=(20, 14), facecolor=PALETTE["bg"])
    fig.suptitle("🎬  Movie Analytics Dashboard", fontsize=22,
                 fontweight="bold", color=PALETTE["accent"], y=0.98)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    gold  = PALETTE["accent"]
    amber = PALETTE["accent2"]
    blue  = PALETTE["blue"]
    green = PALETTE["green"]

    # ── Panel A: Films per year ──────────────────────────────────
    ax_a = fig.add_subplot(gs[0, :2])
    yearly = df.groupby("year").size().reset_index(name="count")
    yearly = yearly[yearly["year"].between(1960, 2020)]
    ax_a.fill_between(yearly["year"], yearly["count"], alpha=0.3, color=gold)
    ax_a.plot(yearly["year"], yearly["count"], color=gold, lw=1.8)
    ax_a.set_title("Films Released per Year", color=PALETTE["text"], fontweight="bold")
    ax_a.set_xlabel("Year"); ax_a.set_ylabel("Count")
    ax_a.grid(True)

    # ── Panel B: Language Pie ────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 2])
    lang_counts = df["original_language"].value_counts().head(7)
    others = df["original_language"].value_counts().iloc[7:].sum()
    lang_counts["Other"] = others
    colors = [gold, amber, blue, green,
              PALETTE["red"], "#c47ae8", "#e8478b", PALETTE["muted"]]
    wedges, texts, autotexts = ax_b.pie(
        lang_counts, labels=lang_counts.index,
        autopct="%1.0f%%", colors=colors[:len(lang_counts)],
        textprops={"color": PALETTE["text"], "fontsize": 8},
        pctdistance=0.82, startangle=140,
    )
    for at in autotexts: at.set_fontsize(7)
    ax_b.set_title("Language Distribution", color=PALETTE["text"], fontweight="bold")

    # ── Panel C: Genre counts ────────────────────────────────────
    ax_c = fig.add_subplot(gs[1, 0])
    genre_counts = (
        exploded.groupby("genre").size()
                .nlargest(12).sort_values()
    )
    cmap_g = LinearSegmentedColormap.from_list("gold", [amber, gold])
    bar_colors = [cmap_g(i/len(genre_counts)) for i in range(len(genre_counts))]
    bars = ax_c.barh(genre_counts.index, genre_counts.values, color=bar_colors, height=0.7)
    ax_c.set_title("Films by Genre", color=PALETTE["text"], fontweight="bold")
    ax_c.set_xlabel("Count")
    for bar in bars:
        ax_c.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
                  f"{int(bar.get_width()):,}", va="center",
                  fontsize=7, color=PALETTE["muted"])

    # ── Panel D: Avg Rating by Genre ────────────────────────────
    ax_d = fig.add_subplot(gs[1, 1])
    genre_rating = (
        exploded.groupby("genre")["vote_average"]
                .mean().dropna().nlargest(12).sort_values()
    )
    ax_d.barh(genre_rating.index, genre_rating.values,
              color=blue, alpha=0.85, height=0.7)
    ax_d.set_xlim(0, 10)
    ax_d.axvline(genre_rating.mean(), color=gold, ls="--", lw=1.2, label="Mean")
    ax_d.set_title("Avg Rating by Genre", color=PALETTE["text"], fontweight="bold")
    ax_d.set_xlabel("Avg Vote (0–10)")
    ax_d.legend(fontsize=8)

    # ── Panel E: Budget vs Revenue scatter ───────────────────────
    ax_e = fig.add_subplot(gs[1, 2])
    scatter_df = df.dropna(subset=["budget","revenue"])
    scatter_df = scatter_df[
        (scatter_df["budget"].between(1e5, 4e8)) &
        (scatter_df["revenue"].between(1e5, 2.5e9))
    ].sample(min(2000, len(scatter_df)), random_state=42)
    sc = ax_e.scatter(
        scatter_df["budget"] / 1e6, scatter_df["revenue"] / 1e6,
        c=scatter_df["vote_average"], cmap="plasma",
        alpha=0.5, s=12, linewidths=0,
    )
    ax_e.set_xlabel("Budget ($M)"); ax_e.set_ylabel("Revenue ($M)")
    ax_e.set_title("Budget vs Revenue", color=PALETTE["text"], fontweight="bold")
    plt.colorbar(sc, ax=ax_e, label="Avg Rating", shrink=0.8)
    # Break-even line
    lim = max(ax_e.get_xlim()[1], ax_e.get_ylim()[1])
    ax_e.plot([0, lim], [0, lim], color=PALETTE["red"], ls="--", lw=1, alpha=0.6)

    # ── Panel F: Avg Budget & Revenue by Decade ─────────────────
    ax_f = fig.add_subplot(gs[2, :2])
    decade_data = (
        df[df["year"].between(1960, 2020)]
          .dropna(subset=["decade"])
          .groupby("decade")
          .agg(avg_budget=("budget","mean"), avg_revenue=("revenue","mean"))
          .dropna() / 1e6
    )
    x = np.arange(len(decade_data))
    w = 0.38
    ax_f.bar(x - w/2, decade_data["avg_budget"], width=w, label="Avg Budget", color=amber, alpha=0.9)
    ax_f.bar(x + w/2, decade_data["avg_revenue"], width=w, label="Avg Revenue", color=green, alpha=0.9)
    ax_f.set_xticks(x)
    ax_f.set_xticklabels([f"{int(d)}s" for d in decade_data.index], rotation=30)
    ax_f.set_ylabel("USD ($M)")
    ax_f.set_title("Avg Budget vs Revenue by Decade", color=PALETTE["text"], fontweight="bold")
    ax_f.legend(fontsize=9)
    ax_f.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:.0f}M"))
    ax_f.grid(True, axis="y")

    # ── Panel G: Runtime distribution ───────────────────────────
    ax_g = fig.add_subplot(gs[2, 2])
    runtime = df["runtime"].dropna()
    runtime = runtime[(runtime > 40) & (runtime < 300)]
    ax_g.hist(runtime, bins=50, color=gold, edgecolor=PALETTE["surface"], lw=0.3, alpha=0.9)
    ax_g.axvline(runtime.median(), color=PALETTE["red"], ls="--", lw=1.5,
                 label=f"Median: {runtime.median():.0f} min")
    ax_g.set_xlabel("Runtime (min)"); ax_g.set_ylabel("Count")
    ax_g.set_title("Runtime Distribution", color=PALETTE["text"], fontweight="bold")
    ax_g.legend(fontsize=9)

    save_fig("01_dashboard")

    # ── Fig 2: Top Grossing Films ─────────────────────────────────
    fig2, ax = plt.subplots(figsize=(14, 7), facecolor=PALETTE["bg"])
    top10 = df.dropna(subset=["revenue"]).nlargest(15, "revenue")
    labels = top10["title"].str[:28] + " (" + top10["year"].astype("Int64").astype(str) + ")"
    values = top10["revenue"] / 1e6

    cmap2 = LinearSegmentedColormap.from_list("fire", [amber, gold, "#fff"])
    bar_cols = [cmap2(i/len(values)) for i in range(len(values))]
    bars = ax.barh(labels[::-1], values[::-1], color=bar_cols[::-1], height=0.72)
    for bar in bars:
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
                f"${bar.get_width():,.0f}M", va="center", fontsize=9, color=PALETTE["text"])
    ax.set_xlabel("Box Office Revenue (USD Millions)")
    ax.set_title("🏆  Top 15 Highest-Grossing Films of All Time",
                 color=PALETTE["accent"], fontsize=15, fontweight="bold", pad=12)
    ax.set_xlim(0, values.max() * 1.22)
    fig2.tight_layout()
    save_fig("02_top_grossing")

    # ── Fig 3: ROI Leaders ────────────────────────────────────────
    fig3, ax = plt.subplots(figsize=(14, 7), facecolor=PALETTE["bg"])
    roi_df = (
        df[df["budget"] >= 1_000_000]
          .dropna(subset=["roi"])
          .nlargest(15, "roi")
    )
    roi_labels = roi_df["title"].str[:28] + " (" + roi_df["year"].astype("Int64").astype(str) + ")"
    roi_vals = roi_df["roi"]
    cmap3 = LinearSegmentedColormap.from_list("roi", [green, "#a8ffce"])
    rc = [cmap3(i/len(roi_vals)) for i in range(len(roi_vals))]
    bars3 = ax.barh(roi_labels[::-1], roi_vals[::-1], color=rc[::-1], height=0.72)
    for bar in bars3:
        ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():,.0f}%", va="center", fontsize=9, color=PALETTE["text"])
    ax.set_xlabel("Return on Investment (%)")
    ax.set_title("💰  Top 15 Highest ROI Films (min budget $1M)",
                 color=PALETTE["accent"], fontsize=15, fontweight="bold", pad=12)
    ax.set_xlim(0, roi_vals.max() * 1.22)
    fig3.tight_layout()
    save_fig("03_roi_leaders")

    # ── Fig 4: Ratings heatmap by genre & decade ─────────────────
    if exploded["decade"].notna().sum() > 0:
        fig4, ax4 = plt.subplots(figsize=(14, 8), facecolor=PALETTE["bg"])
        top_genres = (
            exploded["genre"].value_counts().head(12).index.tolist()
        )
        heat_df = (
            exploded[
                exploded["genre"].isin(top_genres) &
                exploded["decade"].between(1960, 2020)
            ]
            .groupby(["genre","decade"])["vote_average"]
            .mean()
            .unstack("decade")
        )
        heat_df.columns = [f"{int(c)}s" for c in heat_df.columns]
        sns.heatmap(
            heat_df, ax=ax4, annot=True, fmt=".1f",
            cmap=sns.color_palette("YlOrBr", as_cmap=True),
            linewidths=0.4, linecolor=PALETTE["bg"],
            cbar_kws={"label": "Avg Rating"},
        )
        ax4.set_title("📊  Avg Rating by Genre & Decade",
                      color=PALETTE["accent"], fontsize=15, fontweight="bold", pad=12)
        ax4.set_xlabel("Decade"); ax4.set_ylabel("Genre")
        plt.setp(ax4.get_xticklabels(), color=PALETTE["text"])
        plt.setp(ax4.get_yticklabels(), color=PALETTE["text"])
        fig4.tight_layout()
        save_fig("04_genre_decade_heatmap")

    info(f"All figures saved in → {FIGURES_DIR}/")


# ─────────────────────────────────────────────────────────────────
# 5. EXPORT REPORT
# ─────────────────────────────────────────────────────────────────
def export_report(df):
    header("Exporting CSV Reports")
    exports = {
        "top_grossing.csv": (
            df.dropna(subset=["revenue"])
              .nlargest(50, "revenue")[["title","year","budget","revenue","vote_average","roi"]]
        ),
        "top_roi.csv": (
            df[df["budget"] >= 1_000_000]
              .dropna(subset=["roi"])
              .nlargest(50, "roi")[["title","year","budget","revenue","roi","vote_average"]]
        ),
        "genre_summary.csv": (
            df.explode("genre_list")
              .rename(columns={"genre_list":"genre"})
              .groupby("genre")
              .agg(
                  count=("title","count"),
                  avg_rating=("vote_average","mean"),
                  avg_budget=("budget","mean"),
                  avg_revenue=("revenue","mean"),
                  avg_roi=("roi","mean"),
              )
              .round(2)
              .sort_values("count", ascending=False)
        ),
        "yearly_trends.csv": (
            df[df["year"].between(1960, 2023)]
              .groupby("year")
              .agg(
                  films=("title","count"),
                  avg_rating=("vote_average","mean"),
                  avg_budget=("budget","mean"),
                  avg_revenue=("revenue","mean"),
              )
              .round(2)
        ),
    }
    for fname, frame in exports.items():
        out = REPORTS_DIR / fname
        frame.to_csv(out)
        ok(f"Saved → {out}  ({len(frame):,} rows)")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    print("\n" + "═"*70)
    print("  🎬   MOVIE ANALYTICS PROGRAMME")
    print("  Dataset: The Movies Dataset (Kaggle – rounakbanik)")
    print("═"*70)

    acquire_data()
    df, ratings = load_and_clean()
    genre_df, exploded, decade_df = run_analytics(df, ratings)
    plot_dashboard(df, exploded, ratings)
    export_report(df)

    header("Complete")
    ok(f"Reports  → {REPORTS_DIR}/")
    ok(f"Figures  → {FIGURES_DIR}/")
    print()


if __name__ == "__main__":
    main()
