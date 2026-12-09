"""Step 2a: turn every review into an embedding vector.

    python -m src.embed

Uses a multilingual sentence-transformers model by default (about 120 MB,
downloaded once; roughly 5 to 10 minutes for 40k reviews on a laptop CPU).
EMBED_BACKEND=tfidf gives a fast, lower-quality fallback for testing.
"""
import numpy as np
import pandas as pd

from src.common import config, path


def embed_texts(texts: list[str]) -> np.ndarray:
    if config.EMBED_BACKEND == "tfidf":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                            stop_words="english").fit_transform(texts)
        k = min(128, X.shape[1] - 1)
        Z = TruncatedSVD(k, random_state=config.RANDOM_STATE).fit_transform(X)
        return normalize(Z).astype(np.float32)

    if config.EMBED_BACKEND == "spacy":
        # averaged word vectors: no PyTorch needed, weaker than sentence models
        import spacy
        nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "tagger",
                                                     "lemmatizer", "attribute_ruler"])
        E = np.stack([d.vector for d in nlp.pipe(texts, batch_size=512)])
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        return (E / np.where(norms == 0, 1, norms)).astype(np.float32)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBED_MODEL)
    return model.encode(texts, batch_size=64, show_progress_bar=True,
                        normalize_embeddings=True).astype(np.float32)


def main():
    df = pd.read_parquet(path(config.CLEAN_PATH))
    print(f"Embedding {len(df):,} reviews with {config.EMBED_BACKEND}")
    E = embed_texts(df["text_en"].tolist())
    np.save(path(config.EMBED_PATH), E)
    print(f"Saved embeddings {E.shape} to {config.EMBED_PATH}")


if __name__ == "__main__":
    main()
