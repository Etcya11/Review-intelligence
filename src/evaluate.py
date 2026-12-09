"""Backtest: measure whether the tool actually works on your real data.

    python -m src.evaluate                 # spike backtest + theme report
    python -m src.evaluate --stability     # also re-cluster with 3 seeds (slower)
    python -m src.evaluate --score-audit   # after you fill in the audit sheet

Writes reports/evaluation.md. Four checks:

1. Spike recall (injection backtest). Real data has no answer key, so we plant
   one: pick a real app, theme and week, add extra copies of that theme's real
   reviews to that week, and see whether detection catches it. Repeated
   hundreds of times at different spike sizes, this gives a detection rate
   per size, measured on real background noise.
2. False alarms. How many app-theme-weeks get flagged on the untouched data.
   Every flag there needs checking by reading reviews; none are guaranteed real.
3. Theme quality, by hand. Exports reports/theme_audit.csv with 10 random reviews
   per theme. Mark each row 1 (fits the theme name) or 0, then run
   --score-audit to get purity per theme. This is the honest measure: a person
   judging whether the theme names describe the reviews.
4. Stability (optional). Clusters again with different random seeds and
   compares with the adjusted Rand index. High = themes are a property of the
   data; low = they are an artefact of one run.
"""
import argparse

import numpy as np
import pandas as pd

from src.common import config, path, processed
from src.trends import app_weekly, detect_spikes, theme_weekly

LIFTS = [0.5, 1.0, 2.0, 3.0]   # planted extra volume, as a multiple of the theme's usual weekly count
TRIALS = 60


def eligible_cells(df: pd.DataFrame, tw: pd.DataFrame):
    """App-theme-weeks with enough history to test: past the baseline window,
    a theme that normally appears (>= 3 reviews/week on average)."""
    weeks = sorted(df["week"].unique())
    test_weeks = set(weeks[config.SPIKE_BASELINE_WEEKS:])
    avg = (tw[tw["theme_id"] != -1].groupby(["app", "theme_id"])["count"].mean()
           .rename("avg_count").reset_index())
    avg = avg[avg["avg_count"] >= 3]
    cells = tw.merge(avg, on=["app", "theme_id"])
    cells = cells[cells["week"].isin(test_weeks) & (cells["app_total"] >= 30)]
    return cells[["app", "theme_id", "week", "avg_count"]].reset_index(drop=True)


def inject(df, app, theme, week, n, rng):
    pool = df[(df["app"] == app) & (df["theme_id"] == theme) & (df["week"] != week)]
    extra = pool.sample(n, replace=True, random_state=int(rng.integers(1e9))).copy()
    extra["week"] = week
    extra["reviewId"] = [f"inj{i}" for i in range(n)]
    return pd.concat([df, extra], ignore_index=True)


def spike_backtest(df, themes, rng):
    tw = theme_weekly(df)
    cells = eligible_cells(df, tw)
    if cells.empty:
        return None, None, 0
    base = detect_spikes(tw, themes, app_weekly(df))
    false_alarm = len(base) / len(cells)
    flagged = set(zip(base["app"], base["theme_id"], base["week"]))

    rows = []
    for lift in LIFTS:
        sample = cells.sample(min(TRIALS, len(cells)), random_state=int(rng.integers(1e9)))
        for _, c in sample.iterrows():
            if (c.app, c.theme_id, c.week) in flagged:
                continue  # already a spike; would inflate recall
            n = max(1, int(round(lift * c.avg_count)))
            mod = inject(df, c.app, c.theme_id, c.week, n, rng)
            sp = detect_spikes(theme_weekly(mod), themes, app_weekly(mod))
            hit = ((sp["app"] == c.app) & (sp["theme_id"] == c.theme_id)
                   & (sp["week"] == c.week)).any()
            rows.append({"lift": lift, "app": c.app, "added": n,
                         "avg_count": c.avg_count, "detected": hit})
    return pd.DataFrame(rows), false_alarm, len(cells)


def audit_sheet(df, themes, k=10):
    rows = []
    for _, t in themes[themes["theme_id"] != -1].iterrows():
        g = df[df["theme_id"] == t.theme_id]
        for _, r in g.sample(min(k, len(g)), random_state=config.RANDOM_STATE).iterrows():
            rows.append({"theme_id": t.theme_id, "theme": t["name"], "type": t["type"],
                         "app": r.app, "stars": r.score, "review": r.text_en[:300],
                         "fits (1/0)": ""})
    out = path(f"{config.REPORTS_DIR}/theme_audit.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    return out, len(rows)


def score_audit():
    a = pd.read_csv(path(f"{config.REPORTS_DIR}/theme_audit.csv"))
    a = a[pd.to_numeric(a["fits (1/0)"], errors="coerce").notna()]
    if a.empty:
        raise SystemExit("Fill the 'fits (1/0)' column in reports/theme_audit.csv first.")
    a["fit"] = a["fits (1/0)"].astype(int)
    per = a.groupby("theme")["fit"].agg(["mean", "size"]).sort_values("mean")
    print(per.to_string())
    print(f"\nOverall purity: {a['fit'].mean():.0%} of {len(a)} judged reviews fit their theme")


def stability():
    from sklearn.metrics import adjusted_rand_score
    from src import cluster
    E = np.load(path(config.EMBED_PATH))
    runs = []
    for seed in (1, 2, 3):
        config.RANDOM_STATE = seed
        Z = cluster.reduce(E)
        lab = cluster.find_clusters(Z)
        cents = cluster.centroids(E, lab)
        lab = cluster.merge_similar(E, lab, cents)
        runs.append(lab)
    pairs = [(0, 1), (0, 2), (1, 2)]
    return [adjusted_rand_score(runs[i], runs[j]) for i, j in pairs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stability", action="store_true")
    ap.add_argument("--score-audit", action="store_true")
    a = ap.parse_args()
    if a.score_audit:
        return score_audit()

    df = pd.read_parquet(processed("reviews.parquet"))
    themes = pd.read_parquet(processed("themes.parquet"))
    spikes = pd.read_parquet(processed("spikes.parquet"))
    rng = np.random.default_rng(config.RANDOM_STATE)
    L = [f"# Evaluation", f"*{len(df):,} reviews, {df['week'].nunique()} weeks, "
         f"{(themes['theme_id'] != -1).sum()} themes, embeddings: {config.EMBED_BACKEND}*", ""]

    print("Running spike injection backtest")
    res, fa, n_cells = spike_backtest(df, themes, rng)
    L += ["## 1. Spike detection recall (planted spikes on real data)", ""]
    if res is None or res.empty:
        L += ["Not enough weeks of history to test (need more than "
              f"{config.SPIKE_BASELINE_WEEKS} weeks per app).", ""]
    else:
        summ = res.groupby("lift").agg(trials=("detected", "size"),
                                       recall=("detected", "mean"),
                                       median_added=("added", "median"))
        L += ["| Planted spike | Trials | Detected | Median reviews added |",
              "|---|---|---|---|"]
        for lift, r in summ.iterrows():
            L.append(f"| +{lift:.0%} of usual weekly volume | {int(r.trials)} | "
                     f"{r.recall:.0%} | {r.median_added:.0f} |")
        big = res[res["avg_count"] >= 20].groupby("lift")["detected"].mean()
        small = res[res["avg_count"] < 20].groupby("lift")["detected"].mean()
        L += ["", "Split by how common the theme normally is:", "",
              "| Planted spike | Themes with 20+ reviews/week | Themes with fewer |",
              "|---|---|---|"]
        for lift in summ.index:
            L.append(f"| +{lift:.0%} | {big.get(lift, float('nan')):.0%} | "
                     f"{small.get(lift, float('nan')):.0%} |")
        L += ["", "Read as: if a complaint suddenly gets this much bigger in one week, "
              "this is how often the tool flags it.", ""]
        print(summ.to_string())

    L += ["## 2. Flags on untouched data", "",
          f"{len(spikes)} spikes flagged across {n_cells:,} testable app-theme-weeks "
          f"({(fa or 0):.1%}). Each one should be checked by reading its reviews; "
          "a flag means unusual, not necessarily important.", ""]
    for _, s in spikes.head(10).iterrows():
        L.append(f"- {s.app}, week of {s.week:%d %b %Y}: **{s['name']}** "
                 f"{s.share:.1%} vs usual {s.baseline:.1%} ({int(s['count'])} reviews)")
    L.append("")

    out, n = audit_sheet(df, themes)
    L += ["## 3. Theme quality (manual audit)", "",
          f"Audit sheet with {n} reviews written to `{out.relative_to(out.parents[1])}`. "
          "Mark each row 1 or 0, then run `python -m src.evaluate --score-audit`.", ""]
    th = themes[themes["theme_id"] != -1]
    noise = (df["theme_id"] == -1).mean()
    L += [f"- Reviews not assigned to any theme: {noise:.1%}",
          f"- Largest theme holds {th['size'].max() / len(df):.1%} of reviews "
          "(above about 25% usually means clustering failed to separate topics)", ""]
    if (th["type"] != "mixed").any():
        g = th.groupby("type").apply(lambda x: np.average(x["avg_rating"], weights=x["size"]),
                                     include_groups=False)
        L += ["Sanity check, average star rating by theme type "
              "(complaints should sit well below praise):", ""]
        L += [f"- {k}: {v:.2f}" for k, v in g.items()] + [""]

    if a.stability:
        print("Re-clustering with 3 seeds")
        ari = stability()
        L += ["## 4. Stability across random seeds", "",
              f"Adjusted Rand index between runs: {', '.join(f'{x:.2f}' for x in ari)} "
              f"(mean {np.mean(ari):.2f}). Above 0.6 is reasonably stable; below 0.4 "
              "means themes change a lot between runs.", ""]

    rep = path(f"{config.REPORTS_DIR}/evaluation.md")
    rep.write_text("\n".join(L), encoding="utf-8")
    print(f"Saved {rep}")


if __name__ == "__main__":
    main()
