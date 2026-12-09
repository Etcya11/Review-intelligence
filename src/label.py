"""Step 3: name each theme with the LLM.

    python -m src.label

For every theme the LLM sees its keywords, star mix and about 15 example
reviews, and returns a short name, a type (complaint, praise, feature
request or mixed), a one-line summary and, for complaints, a severity score.
Themes the LLM gives the same name are merged.

With no LLM key, themes are named from their top keywords and typed from
their average rating, so the rest of the pipeline still runs.
"""
import json

import pandas as pd

from src import llm
from src.common import config, path, processed

PROMPT = """You are a product analyst reading Play Store reviews of Indian {category} apps.
Below is one group of similar reviews found by clustering.

Distinctive keywords: {keywords}
Reviews in group: {size}   Average rating: {avg_rating} / 5   Share 1-2 stars: {neg_pct}%

Example reviews:
{examples}

Return JSON with exactly these keys:
  "name": 2 to 5 word theme name a product manager would use, specific not generic
          (good: "UPI payment failed, money debited"; bad: "Payment issues")
  "type": one of "complaint", "praise", "feature_request", "mixed"
  "summary": one plain sentence on what users are saying
  "severity": integer 1 to 5 for how badly this hurts users and trust
              (5 = money lost or locked out; 1 = cosmetic). Use 0 if not a complaint.
  "product_area": one of "payments", "refunds", "login and KYC", "rewards and offers",
              "customer support", "app performance", "UI and usability", "bills and recharge",
              "credit and loans", "security and fraud", "other"
"""

TYPES = {"complaint", "praise", "feature_request", "mixed"}


def fallback_label(th: dict) -> dict:
    kw = th["keywords"][:3] or ["misc"]
    r = th["avg_rating"]
    typ = "complaint" if r <= 2.5 else "praise" if r >= 4 else "mixed"
    return {"name": " / ".join(kw).title(), "type": typ,
            "summary": "Reviews mentioning " + ", ".join(th["keywords"][:6]) + ".",
            "severity": 3 if typ == "complaint" else 0, "product_area": "other"}


def llm_label(th: dict) -> dict:
    examples = "\n".join(f"- {e}" for e in th["examples"])
    out = llm.ask_json(PROMPT.format(
        category=config.CATEGORY, keywords=", ".join(th["keywords"]),
        size=th["size"], avg_rating=th["avg_rating"],
        neg_pct=round(th["neg_share"] * 100), examples=examples))
    out["type"] = out.get("type", "mixed") if out.get("type") in TYPES else "mixed"
    out["severity"] = int(out.get("severity", 0) or 0)
    out.setdefault("product_area", "other")
    out.setdefault("summary", "")
    out["name"] = str(out.get("name", "")).strip() or fallback_label(th)["name"]
    return out


def main():
    themes = json.loads(path("data/interim/theme_candidates.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(path("data/interim/reviews_clustered.parquet"))
    use_llm = llm.available()
    print(f"Labelling {len(themes)} themes with "
          f"{llm.provider() if use_llm else 'keyword fallback (no LLM key)'}")

    rows = []
    for i, th in enumerate(themes, 1):
        try:
            lab = llm_label(th) if use_llm else fallback_label(th)
        except llm.FatalLLMError as e:
            print(f"\n  LLM unusable, naming the remaining themes from keywords.\n  {e}\n"
                  "  Check GROQ_API_KEY in .env and GROQ_MODEL in config.py.\n")
            use_llm = False
            lab = fallback_label(th)
        except Exception as e:
            print(f"  theme {th['theme_id']}: LLM failed ({e}); using keywords")
            lab = fallback_label(th)
        rows.append({**{k: th[k] for k in ("theme_id", "keywords")}, **lab})
        print(f"  {i:>3}/{len(themes)}  {lab['type']:<15} {lab['name']}")

    labels = pd.DataFrame(rows)
    # merge themes the LLM named identically: keep the lowest id as canonical
    labels["key"] = labels["name"].str.lower().str.strip()
    canon = labels.groupby("key")["theme_id"].transform("min")
    remap = dict(zip(labels["theme_id"], canon))
    merged = (labels["theme_id"] != canon).sum()
    if merged:
        print(f"  merged {merged} duplicate-named themes")
    df["theme_id"] = df["theme_id"].map(lambda t: remap.get(t, t))
    labels = labels[labels["theme_id"] == canon].drop(columns="key")

    # theme -1 holds reviews that fit no theme
    labels = pd.concat([labels, pd.DataFrame([{
        "theme_id": -1, "keywords": [], "name": "Other / unclustered", "type": "other",
        "summary": "Reviews that did not fit any theme.", "severity": 0,
        "product_area": "other"}])], ignore_index=True)

    stats = df.groupby("theme_id").agg(
        size=("content", "size"), avg_rating=("score", "mean"),
        neg_share=("sentiment", lambda s: (s == "negative").mean()),
        helpful_votes=("thumbsUpCount", "sum")).reset_index()
    themes_df = labels.merge(stats, on="theme_id", how="left").fillna(
        {"size": 0, "avg_rating": 0, "neg_share": 0, "helpful_votes": 0})
    themes_df["keywords"] = themes_df["keywords"].map(lambda k: ", ".join(k))
    themes_df["size"] = themes_df["size"].astype(int)
    themes_df = themes_df.sort_values("size", ascending=False)

    reviews_out = df[["reviewId", "app", "at", "week", "score", "sentiment",
                      "thumbsUpCount", "reviewCreatedVersion", "lang",
                      "content", "text_en", "theme_id"]].copy()
    reviews_out["content"] = reviews_out["content"].str.slice(0, 600)
    reviews_out["text_en"] = reviews_out["text_en"].str.slice(0, 600)

    themes_df.to_parquet(processed("themes.parquet"), index=False)
    reviews_out.to_parquet(processed("reviews.parquet"), index=False)
    print(f"Saved {len(themes_df)} themes and {len(reviews_out):,} reviews "
          f"to {config.PROCESSED_DIR}/")


if __name__ == "__main__":
    main()
