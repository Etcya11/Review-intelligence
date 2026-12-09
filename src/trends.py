"""Step 4: sentiment, urgency and spikes over time.

    python -m src.trends

Outputs (all in data/processed/):
  app_weekly.parquet    reviews, average rating and negative share per app per week
  theme_weekly.parquet  each theme's share of an app's reviews per week
  app_theme.parquet     per app and theme: share, rating, recent growth,
                        how much more or less often it appears than at
                        competitors, and a priority score
  spikes.parquet        weeks where a theme jumped well above its own baseline,
                        linked to the app version released just before

Shares are used instead of raw counts because review volume itself moves a
lot from week to week; a theme going from 3% to 9% of reviews is the signal.
"""
import numpy as np
import pandas as pd

from src.common import config, processed

RECENT_WEEKS = 4
UPDATE_WINDOW_DAYS = 14


def version_info(df: pd.DataFrame) -> pd.DataFrame:
    """Dominant app version per app-week and whether it is newly released."""
    known = df[df["reviewCreatedVersion"] != "unknown"]
    first_seen = (known.groupby(["app", "reviewCreatedVersion"])["at"].min()
                  .rename("version_first_seen").reset_index())
    dom = (known.groupby(["app", "week"])["reviewCreatedVersion"]
           .agg(lambda s: s.value_counts().index[0]).rename("top_version").reset_index())
    dom = dom.merge(first_seen, left_on=["app", "top_version"],
                    right_on=["app", "reviewCreatedVersion"], how="left")
    week_end = dom["week"] + pd.Timedelta(days=6)
    dom["new_version"] = (week_end - dom["version_first_seen"]).dt.days <= UPDATE_WINDOW_DAYS
    return dom[["app", "week", "top_version", "version_first_seen", "new_version"]]


def app_weekly(df: pd.DataFrame) -> pd.DataFrame:
    w = df.groupby(["app", "week"]).agg(
        reviews=("reviewId", "size"), avg_rating=("score", "mean"),
        neg_share=("sentiment", lambda s: (s == "negative").mean())).reset_index()
    return w.merge(version_info(df), on=["app", "week"], how="left")


def theme_weekly(df: pd.DataFrame) -> pd.DataFrame:
    totals = df.groupby(["app", "week"]).size().rename("app_total")
    counts = df.groupby(["app", "theme_id", "week"]).agg(
        count=("reviewId", "size"), avg_rating=("score", "mean")).reset_index()
    # fill missing weeks with zero so baselines are honest
    weeks = sorted(df["week"].unique())
    full = pd.MultiIndex.from_product(
        [df["app"].unique(), df["theme_id"].unique(), weeks],
        names=["app", "theme_id", "week"]).to_frame(index=False)
    tw = full.merge(counts, how="left").fillna({"count": 0})
    tw = tw.merge(totals.reset_index(), on=["app", "week"], how="left")
    tw = tw[tw["app_total"].fillna(0) > 0]
    tw["share"] = tw["count"] / tw["app_total"]
    return tw.sort_values(["app", "theme_id", "week"]).reset_index(drop=True)


def detect_spikes(tw: pd.DataFrame, themes: pd.DataFrame, aw: pd.DataFrame) -> pd.DataFrame:
    n = config.SPIKE_BASELINE_WEEKS
    tw = tw[tw["theme_id"] != -1].copy()
    g = tw.groupby(["app", "theme_id"])["share"]
    tw["baseline"] = g.transform(lambda s: s.shift(1).rolling(n, min_periods=3).mean())
    tw["base_std"] = g.transform(lambda s: s.shift(1).rolling(n, min_periods=3).std())
    floor = 0.01  # avoid dividing by ~0 for rare themes
    tw["z"] = (tw["share"] - tw["baseline"]) / tw["base_std"].clip(lower=floor)
    tw["lift"] = tw["share"] / tw["baseline"].clip(lower=floor)
    # binomial test: chance of seeing this many reviews (or more) out of
    # app_total if the theme's share were still at its baseline
    from scipy.stats import binom
    p0 = tw["baseline"].clip(lower=0.002).fillna(1.0)
    tw["p_value"] = binom.sf(tw["count"] - 1, tw["app_total"].astype(int), p0)
    if config.SPIKE_METHOD == "binomial":
        unusual = tw["p_value"] <= config.SPIKE_P
    else:
        unusual = tw["z"] >= config.SPIKE_Z
    s = tw[unusual & tw["baseline"].notna() & (tw["lift"] >= config.SPIKE_MIN_LIFT)
           & (tw["count"] >= config.SPIKE_MIN_REVIEWS) & (tw["app_total"] >= 30)].copy()
    s = s.merge(themes[["theme_id", "name", "type", "severity"]], on="theme_id")
    s = s.merge(aw[["app", "week", "top_version", "new_version"]], on=["app", "week"], how="left")
    s["after_update"] = s["new_version"].fillna(False).astype(bool)
    s["alert"] = np.where(s["type"] == "complaint", "complaint spike", "theme spike")
    return s.sort_values(["week", "z"], ascending=[False, False]).reset_index(drop=True)


def app_theme(df: pd.DataFrame, themes: pd.DataFrame) -> pd.DataFrame:
    last = df["week"].max()
    recent_cut = last - pd.Timedelta(weeks=RECENT_WEEKS - 1)
    df = df.assign(recent=df["week"] >= recent_cut)
    app_n = df.groupby("app").size().rename("app_n")
    app_recent = df[df["recent"]].groupby("app").size().rename("app_recent_n")
    app_old = df[~df["recent"]].groupby("app").size().rename("app_old_n")

    at = df.groupby(["app", "theme_id"]).agg(
        count=("reviewId", "size"), avg_rating=("score", "mean"),
        neg_share=("sentiment", lambda s: (s == "negative").mean()),
        recent_count=("recent", "sum")).reset_index()
    at = at.join(app_n, on="app").join(app_recent, on="app").join(app_old, on="app")
    at["share"] = at["count"] / at["app_n"]
    at["recent_share"] = at["recent_count"] / at["app_recent_n"]
    old_share = (at["count"] - at["recent_count"]) / at["app_old_n"].replace(0, np.nan)
    at["growth"] = (at["recent_share"] - old_share) / old_share.clip(lower=0.005)
    at["growth"] = at["growth"].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1, 5)

    # how often a theme comes up at this app vs the average competitor
    cat_share = at.groupby("theme_id")["share"].transform("mean")
    at["vs_competitors"] = at["share"] / cat_share.clip(lower=1e-6)

    at = at.merge(themes[["theme_id", "name", "type", "severity", "product_area"]],
                  on="theme_id", how="left")
    sev = at["severity"].where(at["type"] == "complaint", 0).clip(lower=1)
    at["priority"] = (at["share"] * 100 * sev * at["neg_share"]
                      * (1 + at["growth"].clip(lower=0))).round(2)
    at.loc[at["type"] != "complaint", "priority"] = 0
    return at.drop(columns=["app_n", "app_recent_n", "app_old_n", "recent_count"])


def main():
    df = pd.read_parquet(processed("reviews.parquet"))
    themes = pd.read_parquet(processed("themes.parquet"))
    aw = app_weekly(df)
    tw = theme_weekly(df)
    at = app_theme(df, themes)
    sp = detect_spikes(tw, themes, aw)

    aw.to_parquet(processed("app_weekly.parquet"), index=False)
    tw.to_parquet(processed("theme_weekly.parquet"), index=False)
    at.to_parquet(processed("app_theme.parquet"), index=False)
    sp.to_parquet(processed("spikes.parquet"), index=False)
    print(f"{df['week'].nunique()} weeks, {len(at):,} app-theme rows, {len(sp)} spikes")
    if len(sp):
        print(sp[["app", "week", "name", "share", "baseline", "top_version",
                  "after_update"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
