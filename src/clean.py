"""Step 1b: clean raw reviews into one analysis-ready file.

    python -m src.clean

  1. merge all app CSVs in data/raw/
  2. normalise whitespace, drop empty reviews
  3. remove duplicates (copy-paste and bot reviews)
  4. drop very short reviews (fewer than config.MIN_WORDS words)
  5. detect language: English kept, Hindi (Devanagari) kept and flagged for
     translation, everything else dropped
  6. take a balanced sample per app, spread evenly across weeks, so one huge
     app or one busy week does not dominate the themes
"""
import re
import sys

import pandas as pd

from src.common import ROOT, config, path, star_sentiment

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")
# Common English words. Romanised Hinglish ("paisa nahi aaya") contains few
# of these, which separates it from English without a heavy language model.
EN_WORDS = set("""the a an is are was were be been to of and or but not no
in on at for with from this that it my me i you your app money payment
pay paid bank account upi transaction failed refund not working please
very good bad worst best after update login otp issue problem customer
service support time even still why how what when can cant cannot dont
does did have has had will would should just only also all very great
easy use using card cashback reward rewards fast slow""".split())


# Common romanised Hindi words. A review with several of these is Hinglish.
HINGLISH = set("""hai hain nahi nhi nahin ho hota hoti kya kyu kyun kab kaise mera meri mere
mujhe muje aap ap apka apko tum ye yeh wo woh se ka ki ke ko me mai main bhi par pr
paisa paise paisaa raha rahi rahe gaya gayi gaye kar karo karna karte kiya diya liya
tha thi the aur lekin sab bahut bhut bohot accha acha achha bekar bakwas jaldi abhi
kuch koi wala wali bhai sir ji hua hui""".split())


def hinglish_ratio(text: str) -> float:
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in HINGLISH for w in words) / len(words) if words else 0.0


def script_of(text: str) -> str:
    dev = len(DEVANAGARI.findall(text))
    lat = len(LATIN.findall(text))
    if dev > lat:
        return "devanagari"
    return "latin" if lat else "other"


def english_ratio(text: str) -> float:
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in EN_WORDS for w in words) / len(words) if words else 0.0


def balanced_sample(df: pd.DataFrame, per_app: int) -> pd.DataFrame:
    """Sample up to per_app reviews per app, spread evenly across weeks."""
    parts = []
    for _, g in df.groupby("app"):
        if len(g) <= per_app:
            parts.append(g)
            continue
        weeks = g["week"].nunique()
        quota = max(1, per_app // weeks)
        # shuffle, then keep the first `quota` rows of each week
        s = (g.sample(frac=1, random_state=config.RANDOM_STATE)
             .groupby("week").head(quota))
        # top up from leftovers if some weeks had fewer than the quota
        if len(s) < per_app:
            rest = g.drop(s.index)
            s = pd.concat([s, rest.sample(min(len(rest), per_app - len(s)),
                                          random_state=config.RANDOM_STATE)])
        parts.append(s)
    return pd.concat(parts)


def clean(df: pd.DataFrame, per_app: int | None = None) -> pd.DataFrame:
    per_app = per_app or config.SAMPLE_PER_APP
    log = [("raw", len(df))]
    df = df.copy()
    df["content"] = (df["content"].fillna("").astype(str)
                     .str.replace(r"\s+", " ", regex=True).str.strip())
    df = df[df["content"] != ""]
    log.append(("non-empty", len(df)))

    df = df.drop_duplicates(subset=["reviewId"])
    df = df.drop_duplicates(subset=["app", "content"])
    log.append(("deduplicated", len(df)))

    df["n_words"] = df["content"].str.split().str.len()
    df = df[df["n_words"] >= config.MIN_WORDS]
    log.append((f">= {config.MIN_WORDS} words", len(df)))

    df["script"] = df["content"].map(script_of)
    en = ((df["script"] == "latin") & (df["content"].map(english_ratio) >= 0.2)
          & (df["content"].map(hinglish_ratio) < 0.15))
    hi = df["script"] == "devanagari"
    df["lang"] = "other"
    df.loc[en, "lang"] = "en"
    df.loc[hi, "lang"] = "hi"
    df = df[df["lang"].isin(["en", "hi"])].copy()
    log.append(("English or Hindi", len(df)))

    df["at"] = pd.to_datetime(df["at"])
    df["week"] = df["at"].dt.to_period("W-SUN").dt.start_time
    df = balanced_sample(df, per_app)
    log.append(("balanced sample", len(df)))
    assert df["week"].notna().all(), "week column lost during sampling"

    df["score"] = df["score"].astype(int)
    df["sentiment"] = df["score"].map(star_sentiment)
    df["reviewCreatedVersion"] = df["reviewCreatedVersion"].fillna("unknown").astype(str)
    df["text_en"] = df["content"]          # filled in by translate.py for Hindi
    df = df.drop(columns=["script"]).sort_values("at").reset_index(drop=True)

    print("\nCleaning summary")
    for stage, n in log:
        print(f"  {stage:<20}{n:>8,}")
    summary = df.groupby("app").agg(reviews=("content", "size"),
                                    avg_rating=("score", "mean"),
                                    hindi=("lang", lambda s: (s == "hi").sum()),
                                    first=("at", "min"), last=("at", "max"))
    summary["avg_rating"] = summary["avg_rating"].round(2)
    print("\nPer app after cleaning\n" + summary.to_string())
    return df


def main():
    files = sorted((ROOT / config.RAW_DIR).glob("*.csv"))
    if not files:
        sys.exit(f"No CSVs in {config.RAW_DIR}. Run python -m src.collect first.")
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = clean(raw)
    out.to_parquet(path(config.CLEAN_PATH), index=False)
    print(f"\nSaved {len(out):,} reviews to {config.CLEAN_PATH}")


if __name__ == "__main__":
    main()
