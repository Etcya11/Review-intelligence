"""Step 6: write the one-page insight memo.

    python -m src.memo

Picks the top 3 issues per app by priority score (share of reviews x
severity x negativity x recent growth), adds supporting numbers and example
reviews, and asks the LLM for one concrete recommendation per issue.
Saves reports/insight_memo.md. Without an LLM key the recommendation lines
are left as TODO for you to write, which is also a good exercise.
"""
from datetime import date

import pandas as pd

from src import llm
from src.common import config, path, processed

PROMPT = """You are advising the product team of {app}, an Indian {category} app.
Issue from Play Store reviews: "{name}" ({summary})
It appears in {share:.1f}% of {app}'s reviews ({vs:.1f}x the competitor average),
average rating {rating:.1f}/5, recent trend {growth:+.0%}.
Example reviews:
{examples}

Return JSON: {{"recommendation": "<one or two sentences: a specific, practical action
the team could take this quarter, and what metric would show it worked>"}}"""


def top_issues(at: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    c = at[(at["type"] == "complaint") & (at["count"] >= 10)]
    return (c.sort_values("priority", ascending=False)
            .groupby("app", group_keys=False).head(n))


def examples_for(reviews, app, theme_id, k=3):
    r = reviews[(reviews["app"] == app) & (reviews["theme_id"] == theme_id)]
    r = r.sort_values(["thumbsUpCount", "at"], ascending=False).head(k)
    return [t[:220] for t in r["text_en"]]


def main():
    at = pd.read_parquet(processed("app_theme.parquet"))
    themes = pd.read_parquet(processed("themes.parquet")).set_index("theme_id")
    reviews = pd.read_parquet(processed("reviews.parquet"))
    spikes = pd.read_parquet(processed("spikes.parquet"))
    aw = pd.read_parquet(processed("app_weekly.parquet"))
    issues = top_issues(at)

    start, end = reviews["at"].min(), reviews["at"].max()
    lines = [f"# {config.CATEGORY} apps: what users are telling you",
             f"*{len(reviews):,} Play Store reviews, {start:%d %b %Y} to {end:%d %b %Y}. "
             f"Generated {date.today():%d %b %Y}.*", ""]

    # headline table
    summ = reviews.groupby("app").agg(reviews=("reviewId", "size"),
                                      rating=("score", "mean"),
                                      negative=("sentiment", lambda s: (s == "negative").mean()))
    lines += ["| App | Reviews | Avg rating | 1 to 2 stars |", "|---|---|---|---|"]
    for app, r in summ.sort_values("rating", ascending=False).iterrows():
        lines.append(f"| {app} | {int(r.reviews):,} | {r.rating:.2f} | {r.negative:.0%} |")
    lines.append("")

    for app in summ.sort_values("rating").index:
        lines.append(f"## {app}")
        app_issues = issues[issues["app"] == app]
        if app_issues.empty:
            lines += ["No complaint theme stands out.", ""]
            continue
        for i, (_, r) in enumerate(app_issues.iterrows(), 1):
            th = themes.loc[r.theme_id]
            ex = examples_for(reviews, app, r.theme_id)
            rec = "TODO: write your recommendation"
            if llm.available():
                try:
                    rec = llm.ask_json(PROMPT.format(
                        app=app, category=config.CATEGORY, name=r["name"],
                        summary=th["summary"], share=r.share * 100,
                        vs=r.vs_competitors, rating=r.avg_rating, growth=r.growth,
                        examples="\n".join(f"- {e}" for e in ex)))["recommendation"]
                except Exception as e:
                    print(f"  recommendation failed for {app}/{r['name']}: {e}")
            trend = ("rising" if r.growth > 0.25 else "falling" if r.growth < -0.25
                     else "steady")
            lines += [
                f"**{i}. {r['name']}**"
                + (f" ({th['product_area']})" if th["product_area"] != "other" else "") + "  ",
                f"{r.share:.1%} of reviews, {r.vs_competitors:.1f}x competitors, "
                f"avg {r.avg_rating:.1f} stars, {trend} over the last 4 weeks.  ",
                f"> \"{ex[0]}\"" if ex else "",
                f"",
                f"*Recommendation:* {rec}", ""]
        sp = spikes[(spikes["app"] == app) & (spikes["type"] == "complaint")]
        if len(sp):
            s = sp.iloc[0]
            upd = f" right after version {s.top_version}" if s.after_update else ""
            lines += [f"*Spike to watch:* **{s['name']}** jumped to {s.share:.1%} of reviews "
                      f"in the week of {s.week:%d %b}{upd} (baseline {s.baseline:.1%}).", ""]

    out = path(f"{config.REPORTS_DIR}/insight_memo.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
