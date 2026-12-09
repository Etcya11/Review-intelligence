# Review Intelligence Tool

Turns tens of thousands of Play Store reviews for competing Indian apps into a clear picture of what users love, what they complain about, which features they want, and which problems suddenly spike after an app update. A product manager can open the dashboard and understand in five minutes what would otherwise take a week of reading.

**Category:** UPI and payments (PhonePe, Google Pay, Paytm, CRED, BHIM). Change it in `config.py`.

<!-- After deploying, add:  **Live demo:** https://your-app.streamlit.app -->

## Screenshots

<!-- Save screenshots from your own run into docs/screenshots/ with these names. -->

| Overview and alerts | Competitor comparison |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Competitor heatmap](docs/screenshots/comparison.png) |
| **Trend with a detected spike** | **Real reviews behind a theme** |
| ![Trends and spikes](docs/screenshots/trends.png) | ![Read reviews](docs/screenshots/reviews.png) |

## What it does

| Step | Module | What happens |
|---|---|---|
| 1. Collect | `src/collect.py` (or `src/import_csv.py` for an existing CSV) | Downloads public reviews (newest first, last 120 days). Never stores reviewer names; hashes review IDs. Re-running merges new reviews in. |
| 2. Clean | `src/clean.py` | Removes duplicates and one-line reviews, detects English and Hindi, and takes a balanced sample per app spread evenly across weeks. |
| 3. Translate | `src/translate.py` | Translates Hindi (Devanagari) reviews to English with the LLM, in batches. |
| 4. Embed | `src/embed.py` | Encodes each review with a multilingual sentence-transformer, so Hindi and English reviews about the same problem land close together. |
| 5. Cluster | `src/cluster.py` | UMAP to 5 dimensions, HDBSCAN to find themes, merges near-duplicate themes, pulls noise reviews back into close themes, and finds each theme's keywords with c-TF-IDF. Runs on all apps together, so themes can be compared across competitors. |
| 6. Label | `src/label.py` | The LLM reads 15 example reviews per theme and returns a name, a type (complaint, praise, feature request), a summary, a severity score from 1 to 5, and a product area. |
| 7. Trends | `src/trends.py` | Weekly share of each theme per app, spike detection against a rolling 6-week baseline, links each spike to the app version released that week, and calculates a priority score. |
| 8. Memo | `src/memo.py` | One-page `reports/insight_memo.md`: top 3 issues per app with numbers, a real example review and an LLM recommendation. |
| Evaluate | `src/evaluate.py` | Backtest on your real data: spike detection recall from planted spikes, false alarms, a manual theme audit sheet, and stability across random seeds. Writes `reports/evaluation.md`. |
| Dashboard | `app.py` | Streamlit and Plotly: overview and alerts, theme rankings, competitor heatmap, trend lines with version markers, review explorer, memo. |

### Key design decisions (good interview material)

- **Shares, not counts.** Review volume swings week to week, so a theme going from 3% to 9% of an app's reviews is the signal, not raw counts.
- **One clustering for all apps.** "Refund delays" means the same thing at Paytm and PhonePe, which makes the `vs competitors` ratio meaningful.
- **Spikes use a binomial test.** For each app, theme and week: how likely is this many reviews if the theme's share were still at its 6-week baseline? A spike needs p ≤ 0.001, at least 1.5x the baseline share, and 8+ reviews. In a like-for-like test on the same 2021 data, it caught 60% of planted spikes that tripled a theme against 37% for a z-score rule, while raising fewer flags.
- **HDBSCAN in "leaf" mode, then merge.** The default mode put 95% of real reviews in one theme. Leaf mode finds fine clusters; a merge step then joins those whose centres are as close as their own members are, a relative threshold that works with any embedding model.
- **Priority score** = share of reviews x severity x share of 1 to 2 star reviews x (1 + recent growth). It ranks what a product team should fix first, not just what is most common.
- **The LLM only labels; it does not count.** All numbers come from pandas, so they are reproducible. LLM responses are cached on disk, so re-running costs nothing.
- **Works without an API key.** Themes fall back to keyword names, so anyone can clone and run it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-pipeline.txt
cp .env.example .env                   # then add a Groq or Gemini key
```

Free keys: Groq at console.groq.com, Gemini at aistudio.google.com.

## Run

```bash
python -m src.pipeline --collect       # everything, about 30 to 60 minutes the first time
streamlit run app.py
```

Each step can also run on its own (`python -m src.cluster`), and `python -m src.pipeline --from label` resumes from a step.

**Tuning after the first run** (all in `config.py`):
- Too many tiny themes: raise `MIN_CLUSTER_FRACTION` or lower `MAX_THEMES`.
- Two themes that are really the same: lower `MERGE_SIM_FLOOR`, or lower `MAX_THEMES`.
- Too many or too few spikes: adjust `SPIKE_P` (0.01 catches more, flags more) and `SPIKE_MIN_REVIEWS`. Run `python -m src.evaluate` after each change to see the trade-off.
- Big apps get thousands of reviews a day, so 60,000 reviews may only cover a few weeks for PhonePe. `collect` prints the date range per app. To build up longer history, run `python -m src.collect` once a week; it merges new reviews into the old ones.

## Backtest on real reviews

`python -m src.evaluate` measures whether the tool works on the data you have, with no answer key needed. See the module docstring for how each check works.

**Results on 2021 data.** Run on the public [raghualajpur/UPI-APP-REVIEWS](https://github.com/raghualajpur/UPI-APP-REVIEWS) dataset (Paytm, Google Pay and PhonePe reviews scraped in 2021, 29 Jul to 18 Nov): 24,572 reviews after cleaning and sampling, 17 weeks, 40 themes, MiniLM sentence embeddings and GPT-OSS 120B theme names. Full report: `reports/backtest_2021.md`.

| Check | Result |
|---|---|
| Planted spike that doubles a common theme (20+ reviews/week) | caught 73% of the time |
| Planted spike that triples a common theme | caught 83% of the time |
| Planted spike that quadruples any theme | caught 85% of the time |
| Flags on untouched data | 7 of 587 app-theme-weeks (1.2%), each checked by reading its reviews |
| Avg rating: complaint themes vs praise themes | 1.84 vs 4.72 stars |
| Stability across seeds (adjusted Rand index) | 0.56 (0.40 with TF-IDF embeddings) |
| Reviews not assigned to any theme | 18.6% (a strict rescue rule keeps themes clean; see `RESCUE_PERCENTILE`) |

What the flags found, from review text alone:

- **Paytm, weeks of 20 and 27 Sep 2021:** right after version 9.13.4 arrived, "Payment failures and no support" rose from 2.2% to 4.4% of reviews, with "Cashback not credited" (3.7% to 6.2%) and "Poor customer support experience" (2.5% to 4.2%) rising in the same week.
- **Google Pay, week of 13 Sep 2021:** "Ticket booking and storage failures" jumped from 4.5% to 11.8% right after version 2.134.
- **Paytm, week of 11 Oct 2021:** "Rewards ineffective and missing" rose from 0.4% to 1.6%. The worst-rated day in the dataset is 15 Oct 2021, the IPL final, and its 1 to 2 star reviews are about Paytm's IPL cricket-card cashback game ("scratch card", "better luck", "fake offer").
- **Paytm, week of 25 Oct 2021:** "Positive UI experience" doubled after version 9.16.4, so not every spike is a problem.

To reproduce:
```bash
git clone https://github.com/raghualajpur/UPI-APP-REVIEWS
python -m src.import_csv UPI-APP-REVIEWS/PaytmIndia.csv --app Paytm --start 2021-07-29 --end 2021-11-18
python -m src.import_csv UPI-APP-REVIEWS/GooglePayIndia.csv --app "Google Pay" --start 2021-07-29 --end 2021-11-18
python -m src.import_csv UPI-APP-REVIEWS/PhonePayIndia.csv --app PhonePe
SAMPLE_PER_APP=20000 python -m src.pipeline
python -m src.evaluate --stability
```

## Test

```bash
EMBED_BACKEND=tfidf RAW_DIR=data/sample_raw python -m tests.test_pipeline
```

Runs the whole pipeline on **synthetic** template reviews with a fake LLM, and checks that a planted login spike after version 9.0.0 is detected. It overwrites `data/processed/`, so run the real pipeline again afterwards. Never publish the synthetic output.

## Deploy (Streamlit Community Cloud)

1. Run the real pipeline locally.
2. Commit `data/processed/` and `reports/insight_memo.md`. The full raw dataset, embeddings and LLM cache stay local.
3. Push to GitHub, then at share.streamlit.io choose the repo and `app.py`. It installs only the light `requirements.txt`, so it builds fast and needs no API key.

## Data and ethics

Only public review text, star rating, date and app version are kept. Reviewer names and photos are never collected and review IDs are hashed. The full raw dataset stays local; the repository holds only the processed sample the dashboard needs, which includes review text (truncated to 600 characters) for the evidence tab. Scraping follows the `google-play-scraper` library's public endpoints at a polite rate.

## Project structure

```
app.py                  dashboard
config.py               every setting in one place
src/                    pipeline steps (see table above)
tests/                  synthetic data and end-to-end test
data/processed/         small files the dashboard reads (committed)
reports/insight_memo.md generated memo
```

## License

MIT, see `LICENSE`.
