"""Step 2b: group similar reviews into themes.

    python -m src.cluster

Pipeline (the same idea BERTopic uses, written out so every step is visible):
  1. UMAP squeezes the embeddings to a few dimensions so density is meaningful
  2. HDBSCAN finds dense groups; it picks the number of themes by itself and
     marks reviews that fit nowhere as noise
  3. noise reviews close enough to a theme centre are folded back in
  4. c-TF-IDF finds the words that set each theme apart from the others
  5. the reviews nearest each theme centre are kept as examples for the LLM

Clustering runs on all apps together, so "refund delays" means the same
theme for PhonePe and for Paytm and the apps can be compared directly.
"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

from src.common import config, path

EXTRA_STOP = {"app", "apps", "application", "phonepe", "paytm", "gpay", "google",
              "pay", "cred", "bhim", "please", "plz", "pls", "use", "using",
              "really", "just", "dont", "don", "ve", "im"}


def reduce(E: np.ndarray) -> np.ndarray:
    import umap
    return umap.UMAP(n_components=config.UMAP_DIMS, n_neighbors=config.UMAP_NEIGHBORS,
                     min_dist=0.0, metric="cosine",
                     random_state=config.RANDOM_STATE).fit_transform(E)


def find_clusters(Z: np.ndarray) -> np.ndarray:
    size = max(config.MIN_CLUSTER_SIZE_FLOOR, int(len(Z) * config.MIN_CLUSTER_FRACTION))
    print(f"  HDBSCAN with min_cluster_size={size}")
    # "leaf" picks the fine-grained clusters at the bottom of HDBSCAN's tree.
    # The default "eom" tends to return one giant cluster on real review data,
    # which forms one dense cloud rather than separate blobs. merge_similar()
    # then joins leaves that are really the same theme.
    return HDBSCAN(min_cluster_size=size, min_samples=config.MIN_SAMPLES,
                   cluster_selection_method=config.CLUSTER_SELECTION).fit_predict(Z)


def centroids(E: np.ndarray, labels: np.ndarray) -> dict[int, np.ndarray]:
    out = {}
    for t in sorted(set(labels) - {-1}):
        c = E[labels == t].mean(axis=0)
        out[t] = c / (np.linalg.norm(c) + 1e-9)
    return out


def spread(E, labels, cents) -> dict[int, np.ndarray]:
    """Similarity of each theme's members to their own centre."""
    return {t: E[labels == t] @ c for t, c in cents.items()}


def merge_similar(E, labels: np.ndarray, cents: dict[int, np.ndarray]) -> np.ndarray:
    """Join themes whose centres are as close to each other as a typical member
    is to its own centre, then cap the count. The threshold is relative, so it
    works for any embedding model (their similarity scales differ a lot)."""
    from sklearn.cluster import AgglomerativeClustering
    ids = np.array(list(cents))
    if len(ids) < 3:
        return labels
    C = np.stack([cents[i] for i in ids])
    sp = spread(E, labels, cents)
    typical = np.median([np.median(sp[i]) for i in ids])
    thresh = max(config.MERGE_SIM_FLOOR, typical)
    groups = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=1 - thresh).fit_predict(C)
    if groups.max() + 1 > config.MAX_THEMES:
        groups = AgglomerativeClustering(n_clusters=config.MAX_THEMES, metric="cosine",
                                         linkage="average").fit_predict(C)
    print(f"  merge threshold {thresh:.3f} (typical member-to-centre similarity)")
    remap = {int(i): int(g) for i, g in zip(ids, groups)}
    return np.array([remap.get(int(l), -1) for l in labels])


def rescue_outliers(E, labels, cents) -> np.ndarray:
    """Give a noise review to its nearest theme only if it is at least as close
    as that theme's weaker members (config.RESCUE_PERCENTILE of member similarity)."""
    labels = labels.copy()
    ids = np.array(list(cents))
    C = np.stack([cents[i] for i in ids])
    sp = spread(E, labels, cents)
    cut = np.array([np.percentile(sp[i], config.RESCUE_PERCENTILE) for i in ids])
    noise = np.where(labels == -1)[0]
    if len(noise):
        sims = E[noise] @ C.T
        best = sims.argmax(axis=1)
        ok = sims[np.arange(len(noise)), best] >= cut[best]
        labels[noise[ok]] = ids[best[ok]]
    return labels


def ctfidf_keywords(texts: pd.Series, labels: np.ndarray, top_n: int = 10):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop = list(ENGLISH_STOP_WORDS | EXTRA_STOP)
    docs = pd.Series(texts.values).groupby(labels).apply(" ".join)
    docs = docs[docs.index != -1]
    cv = CountVectorizer(ngram_range=(1, 2), stop_words=stop, min_df=2,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    X = cv.fit_transform(docs.values).astype(float).toarray()
    tf = X / (X.sum(axis=1, keepdims=True) + 1e-9)
    avg_words = X.sum() / len(docs)
    idf = np.log(1 + avg_words / (X.sum(axis=0) + 1e-9))
    score = tf * idf
    vocab = np.array(cv.get_feature_names_out())
    return {int(t): vocab[score[i].argsort()[::-1][:top_n]].tolist()
            for i, t in enumerate(docs.index)}


def representatives(df, E, labels, cents, n_close: int, n_random: int = 5):
    reps = {}
    rng = np.random.default_rng(config.RANDOM_STATE)
    for t, c in cents.items():
        idx = np.where(labels == t)[0]
        order = idx[np.argsort(-(E[idx] @ c))]
        close = order[:n_close]
        pool = np.setdiff1d(idx, close)
        rand = rng.choice(pool, min(n_random, len(pool)), replace=False) if len(pool) else []
        reps[int(t)] = [df["text_en"].iat[i][:400] for i in list(close) + list(rand)]
    return reps


def main():
    df = pd.read_parquet(path(config.CLEAN_PATH))
    E = np.load(path(config.EMBED_PATH))
    assert len(df) == len(E), "Embeddings are out of date; rerun python -m src.embed"

    print("Reducing dimensions with UMAP")
    Z = reduce(E)
    print("Clustering")
    labels = find_clusters(Z)
    n_noise = (labels == -1).sum()
    cents = centroids(E, labels)
    n_raw = len(cents)
    labels = merge_similar(E, labels, cents)
    cents = centroids(E, labels)
    labels = rescue_outliers(E, labels, cents)
    cents = centroids(E, labels)
    print(f"  {n_raw} raw clusters merged into {len(cents)} themes; {n_noise:,} noise reviews, "
          f"{(labels == -1).sum():,} still unassigned after rescue")

    df["theme_id"] = labels
    keywords = ctfidf_keywords(df["text_en"], labels)
    reps = representatives(df, E, labels, cents,
                           n_close=config.SAMPLES_PER_THEME_FOR_LLM - 5)

    themes = []
    for t in cents:
        g = df[df["theme_id"] == t]
        themes.append({
            "theme_id": int(t), "size": len(g),
            "avg_rating": round(g["score"].mean(), 2),
            "neg_share": round((g["sentiment"] == "negative").mean(), 3),
            "keywords": keywords.get(int(t), []),
            "examples": reps[int(t)],
            "apps": g["app"].value_counts().to_dict(),
        })
    themes.sort(key=lambda x: -x["size"])

    df.to_parquet(path("data/interim/reviews_clustered.parquet"), index=False)
    path("data/interim/theme_candidates.json").write_text(
        json.dumps(themes, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Top themes by size:")
    for th in themes[:10]:
        print(f"  #{th['theme_id']:<3} {th['size']:>6,}  {', '.join(th['keywords'][:5])}")


if __name__ == "__main__":
    main()
