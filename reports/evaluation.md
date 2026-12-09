# Evaluation
*24,572 reviews, 17 weeks, 40 themes, embeddings: sentence-transformers*

## 1. Spike detection recall (planted spikes on real data)

| Planted spike | Trials | Detected | Median reviews added |
|---|---|---|---|
| +50% of usual weekly volume | 59 | 8% | 7 |
| +100% of usual weekly volume | 59 | 44% | 13 |
| +200% of usual weekly volume | 60 | 68% | 28 |
| +300% of usual weekly volume | 60 | 85% | 39 |

Split by how common the theme normally is:

| Planted spike | Themes with 20+ reviews/week | Themes with fewer |
|---|---|---|
| +50% | 14% | 5% |
| +100% | 73% | 27% |
| +200% | 83% | 62% |
| +300% | 87% | 84% |

Read as: if a complaint suddenly gets this much bigger in one week, this is how often the tool flags it.

## 2. Flags on untouched data

7 spikes flagged across 587 testable app-theme-weeks (1.2%). Each one should be checked by reading its reviews; a flag means unusual, not necessarily important.

- Paytm, week of 25 Oct 2021: **Positive UI experience** 2.5% vs usual 1.2% (30 reviews)
- Paytm, week of 11 Oct 2021: **Rewards ineffective and missing** 1.6% vs usual 0.4% (19 reviews)
- Paytm, week of 27 Sep 2021: **Cashback not credited** 6.2% vs usual 3.7% (75 reviews)
- Paytm, week of 27 Sep 2021: **Payment failures and no support** 4.4% vs usual 2.4% (53 reviews)
- Paytm, week of 27 Sep 2021: **Poor customer support experience** 4.2% vs usual 2.5% (50 reviews)
- Paytm, week of 20 Sep 2021: **Payment failures and no support** 3.7% vs usual 2.2% (44 reviews)
- Google Pay, week of 13 Sep 2021: **Ticket booking and storage failures** 11.8% vs usual 4.5% (19 reviews)

## 3. Theme quality (manual audit)

Audit sheet with 400 reviews written to `reports\theme_audit.csv`. Mark each row 1 or 0, then run `python -m src.evaluate --score-audit`.

- Reviews not assigned to any theme: 18.6%
- Largest theme holds 12.8% of reviews (above about 25% usually means clustering failed to separate topics)

Sanity check, average star rating by theme type (complaints should sit well below praise):

- complaint: 1.84
- mixed: 4.19
- praise: 4.72

## 4. Stability across random seeds

Adjusted Rand index between runs: 0.55, 0.59, 0.54 (mean 0.56). Above 0.6 is reasonably stable; below 0.4 means themes change a lot between runs.
