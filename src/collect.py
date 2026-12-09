"""Step 1a: download public Play Store reviews for every app in config.APPS.

    python -m src.collect

Fetches newest first and stops once reviews are older than config.DAYS_BACK
days or config.MAX_FETCH_PER_APP is reached. Running it again later merges
new reviews into the existing file, so you can build up history over time.

Reviewer names and profile pictures are never stored, and review IDs are
hashed so they cannot be traced back to a person.
"""
import hashlib
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, reviews

from src.common import config, slug

BATCH = 200
KEEP = ["reviewId", "content", "score", "thumbsUpCount",
        "reviewCreatedVersion", "at"]


def _hash(x) -> str:
    return hashlib.sha256(str(x).encode()).hexdigest()[:16]


def fetch_app(app_name: str, package: str) -> pd.DataFrame:
    cutoff = datetime.now() - timedelta(days=config.DAYS_BACK)
    rows, token, failures = [], None, 0
    while len(rows) < config.MAX_FETCH_PER_APP:
        try:
            batch, token = reviews(
                package, lang=config.LANG, country=config.COUNTRY,
                sort=Sort.NEWEST, count=BATCH, continuation_token=token,
            )
            failures = 0
        except Exception as e:
            failures += 1
            if failures > 5:
                print(f"\n  {app_name}: giving up after repeated errors ({e!r})")
                break
            print(f"\n  {app_name}: error {e!r}, retrying in {10 * failures}s")
            time.sleep(10 * failures)
            continue
        if not batch:
            break
        rows.extend({k: r.get(k) for k in KEEP} for r in batch)
        oldest = batch[-1]["at"]
        print(f"  {app_name}: {len(rows):,} reviews, back to {oldest:%d %b %Y}",
              end="\r")
        if oldest < cutoff or token is None or token.token is None:
            break
        time.sleep(0.5)
    print()

    df = pd.DataFrame(rows, columns=KEEP)
    df["reviewId"] = df["reviewId"].map(_hash)
    df.insert(0, "app", app_name)
    return df


def main():
    out = Path(config.RAW_DIR)
    out.mkdir(parents=True, exist_ok=True)
    for name, package in config.APPS.items():
        path = out / f"{slug(name)}.csv"
        print(f"Fetching {name} ({package})")
        new = fetch_app(name, package)
        if path.exists():
            old = pd.read_csv(path)
            new = pd.concat([old, new]).drop_duplicates("reviewId", keep="last")
        new.to_csv(path, index=False)
        dates = pd.to_datetime(new["at"])
        print(f"  saved {len(new):,} rows ({dates.min():%d %b} to "
              f"{dates.max():%d %b %Y}) to {path}")


if __name__ == "__main__":
    main()
