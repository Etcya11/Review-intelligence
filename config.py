"""Project settings. Every script reads from this file, so this is the only
place you need to edit to change the category, apps, model or thresholds."""
import os

# ---------------------------------------------------------------- category
CATEGORY = "UPI and payments"

# Play Store package IDs (the part after id= in the Play Store URL)
APPS = {
    "PhonePe": "com.phonepe.app",
    "Google Pay": "com.google.android.apps.nbu.paisa.user",
    "Paytm": "net.one97.paytm",
    "CRED": "com.dreamplug.androidapp",
    "BHIM": "in.org.npci.upiapp",
}

# ---------------------------------------------------------------- collection
LANG = "en"
COUNTRY = "in"
DAYS_BACK = 120            # stop fetching an app once reviews are older than this
MAX_FETCH_PER_APP = 60_000  # hard cap per app per run (big apps hit this first)

# ---------------------------------------------------------------- cleaning
MIN_WORDS = 4               # drop "good", "nice app", "worst" and similar
SAMPLE_PER_APP = int(os.getenv("SAMPLE_PER_APP", 8_000))     # balanced sample per app, spread evenly across weeks

# ---------------------------------------------------------------- embeddings
# "sentence-transformers" for real runs. "tfidf" (word matching) and "spacy"
# (averaged word vectors, needs en_core_web_md) are lighter fallbacks used for
# quick tests on machines without PyTorch.
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "sentence-transformers")
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# multilingual model, so Hindi and English reviews about the same problem
# land close together even before translation

# ---------------------------------------------------------------- clustering
UMAP_DIMS = 5
UMAP_NEIGHBORS = 15
MIN_CLUSTER_FRACTION = 0.003  # smallest theme = 0.3% of reviews
MIN_CLUSTER_SIZE_FLOOR = 15
CLUSTER_SELECTION = "leaf"   # "leaf" (fine themes) or "eom" (HDBSCAN default, coarser)
MIN_SAMPLES = 5              # HDBSCAN: lower = fewer reviews marked as noise
MERGE_SIM_FLOOR = 0.6        # never merge themes less similar than this
RESCUE_PERCENTILE = 25       # noise joins a theme if as close as its bottom 25% of members
MAX_THEMES = 40              # then cap the total so the dashboard stays readable
SAMPLES_PER_THEME_FOR_LLM = 15
RANDOM_STATE = 42

# ---------------------------------------------------------------- LLM
# Set one of these in a .env file or your shell:
#   GROQ_API_KEY=...     (free tier, fast; uses GPT-OSS 120B)
#   GEMINI_API_KEY=...   (free tier; uses Gemini Flash)
# With neither set, themes are named from keywords and the pipeline still runs.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")   # auto | groq | gemini | none
# Groq retired llama-3.3-70b-versatile on 16 Aug 2026; check console.groq.com/docs/models
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
TRANSLATE_HINDI = True

# ---------------------------------------------------------------- trends
SPIKE_BASELINE_WEEKS = 6    # weeks of history to compare against
SPIKE_METHOD = os.getenv("SPIKE_METHOD", "binomial")  # "binomial" or "zscore"
SPIKE_P = float(os.getenv("SPIKE_P", 0.001))  # binomial: max p-value for a spike
SPIKE_Z = 2.5               # zscore: how many std devs above baseline counts as a spike
SPIKE_MIN_REVIEWS = int(os.getenv("SPIKE_MIN_REVIEWS", 8))  # ignore spikes with tiny counts
SPIKE_MIN_LIFT = 1.5        # share must be at least 1.5x its baseline

# ---------------------------------------------------------------- paths
RAW_DIR = os.getenv("RAW_DIR", "data/raw")   # tests use data/sample_raw
CLEAN_PATH = "data/clean/reviews_clean.parquet"
EMBED_PATH = "data/interim/embeddings.npy"
CACHE_DIR = "data/cache"
PROCESSED_DIR = "data/processed"   # small files the dashboard reads; committed to git
REPORTS_DIR = "reports"
