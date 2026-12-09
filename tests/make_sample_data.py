"""Generate SYNTHETIC reviews for testing the pipeline offline.

    python -m tests.make_sample_data

These are template sentences, not real reviews. They exist only so the
pipeline and dashboard can be tested without internet access. Never use
them in the dashboard you publish or in any results you report.
Writes to data/sample_raw/ and leaves data/raw/ untouched.
"""
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
random.seed(7)

THEMES = {
    "debit_no_credit": (1, ["money got debited from my bank account but the receiver did not get it",
                            "amount deducted but transaction shows failed, refund not received",
                            "payment failed but money debited from account three days ago",
                            "rs 500 debited but merchant says payment not received"]),
    "refund_delay": (1, ["refund still not credited after 7 days, customer care not responding",
                         "waiting for refund for two weeks now, very bad experience",
                         "refund status pending forever, please return my money"]),
    "otp_login": (2, ["otp not coming so i cannot login to my account",
                      "login issue after update, it keeps asking for otp again and again",
                      "unable to login, otp verification failing every time"]),
    "support": (1, ["customer support is useless, only bot replies no human help",
                    "no way to talk to a real person in customer care",
                    "raised a ticket but support closed it without solving"]),
    "slow_app": (2, ["app is very slow and hangs on the home screen",
                     "app crashes when i open scan and pay",
                     "too slow after latest update, takes long to load"]),
    "rewards_love": (5, ["love the cashback and rewards, great offers every week",
                         "got nice cashback on bill payment, rewards are good",
                         "scratch cards and rewards make it fun to use"]),
    "easy_fast": (5, ["very easy to use and payments are super fast",
                      "best app for upi payments, fast and simple interface",
                      "smooth experience, money transfer is instant"]),
    "feature_dark": (3, ["please add dark mode option in the app",
                         "would like an option to split bills with friends",
                         "please add feature to export transaction history as pdf"]),
}
FILLERS = ["", " very disappointed.", " please fix this.", " overall good.", " worst.",
           " fix asap!", " thanks.", " 😡", ""]
PREFIX = ["", "", "hi team, ", "i have been using this for years and ", "today ",
          "again ", "honestly ", "dear support, ", "since last week ", "my father says "]
SUFFIX = ["", "", " order id {n}", " happened {n} times", " rs {n}", " ticket {n}",
          " rating {n} days later", " still waiting since {n} hours"]
HINDI = ["पैसे कट गए लेकिन रिफंड नहीं आया अभी तक", "ऐप बहुत अच्छा है और भुगतान तेज है",
         "ओटीपी नहीं आ रहा है लॉगिन नहीं हो रहा"]

APPS = {"PhonePe": {"debit_no_credit": 3}, "Google Pay": {"easy_fast": 2},
        "Paytm": {"support": 2, "refund_delay": 2}, "CRED": {"rewards_love": 3},
        "BHIM": {"slow_app": 3}}


def main(n_per_app: int = 1500, weeks: int = 14):
    out = ROOT / "data/sample_raw"
    out.mkdir(parents=True, exist_ok=True)
    end = datetime(2026, 12, 6)
    for app, boosts in APPS.items():
        rows = []
        for i in range(n_per_app):
            at = end - timedelta(days=random.random() * weeks * 7)
            week_idx = int((end - at).days // 7)
            version = f"{5 + (weeks - week_idx) // 3}.0.{(weeks - week_idx) % 3}"
            weights = {t: boosts.get(t, 1) for t in THEMES}
            # planted spike: PhonePe login breaks after version 9.0.x
            if app == "PhonePe" and week_idx <= 1:
                weights["otp_login"] = 8
                version = "9.0.0"
            t = random.choices(list(weights), list(weights.values()))[0]
            stars, texts = THEMES[t]
            text = (random.choice(PREFIX) + random.choice(texts) + random.choice(FILLERS)
                    + random.choice(SUFFIX).format(n=random.randint(2, 900)))
            if random.random() < 0.04:
                text = random.choice(HINDI)
            if random.random() < 0.05:
                text = random.choice(["good", "nice app", "worst"])
            score = max(1, min(5, stars + random.choice([0, 0, 0, 1, -1])))
            rows.append({"app": app, "reviewId": f"{app}-{i}", "content": text,
                         "score": score, "thumbsUpCount": random.randint(0, 40),
                         "reviewCreatedVersion": version, "at": at})
        pd.DataFrame(rows).to_csv(out / f"{app.lower().replace(' ', '_')}.csv", index=False)
    print(f"Wrote SYNTHETIC test data to {out}")


if __name__ == "__main__":
    main()
