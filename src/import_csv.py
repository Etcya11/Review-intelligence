"""Import an existing review CSV (Kaggle, GitHub, an earlier scrape) instead of
collecting fresh reviews. Any file made with google-play-scraper works.

    python -m src.import_csv path/to/PaytmIndia.csv --app Paytm
    python -m src.import_csv file.csv --app "Google Pay" --start 2021-07-29 --end 2021-11-18

Keeps only review text, rating, helpful votes, app version and date. Reviewer
names and photos are dropped and review IDs are hashed, exactly like collect.py.
"""
import argparse
import hashlib

import pandas as pd

from src.common import ROOT, config, slug

COLS = {"reviewId": ["reviewId", "review_id", "id"],
        "content": ["content", "review", "text", "review_text"],
        "score": ["score", "rating", "stars"],
        "thumbsUpCount": ["thumbsUpCount", "thumbs_up", "helpful"],
        "reviewCreatedVersion": ["reviewCreatedVersion", "version", "app_version"],
        "at": ["at", "date", "timestamp", "review_date"]}


def load(path: str, app: str, start=None, end=None) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame()
    for col, options in COLS.items():
        hit = next((c for c in options if c in raw.columns), None)
        if hit:
            out[col] = raw[hit]
    for need in ("content", "score", "at"):
        if need not in out:
            raise SystemExit(f"{path} has no {need} column (looked for {COLS[need]})")
    if "reviewId" not in out:
        out["reviewId"] = raw.index.astype(str) + "|" + out["content"].astype(str)
    out["reviewId"] = out["reviewId"].map(lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:16])
    out["thumbsUpCount"] = out.get("thumbsUpCount", 0)
    out["reviewCreatedVersion"] = out.get("reviewCreatedVersion", None)
    out["at"] = pd.to_datetime(out["at"], errors="coerce")
    out = out.dropna(subset=["at"])
    if start:
        out = out[out["at"] >= pd.Timestamp(start)]
    if end:
        out = out[out["at"] <= pd.Timestamp(end) + pd.Timedelta(days=1)]
    out.insert(0, "app", app)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--app", required=True)
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    df = load(a.csv, a.app, a.start, a.end)
    dest = ROOT / config.RAW_DIR / f"{slug(a.app)}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    print(f"{a.app}: {len(df):,} reviews ({df['at'].min():%d %b %Y} to "
          f"{df['at'].max():%d %b %Y}) saved to {dest}")


if __name__ == "__main__":
    main()
