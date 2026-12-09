"""End-to-end smoke test on SYNTHETIC data with a fake LLM.

    EMBED_BACKEND=tfidf RAW_DIR=data/sample_raw python -m tests.test_pipeline

Checks that every step runs, the planted PhonePe login spike after v9.0.0 is
found, and that the LLM code paths (translation, labelling, memo) work. It
overwrites data/processed/, so rerun the real pipeline afterwards.
"""
import pandas as pd

from src import llm
from src.common import processed


def fake_ask_json(prompt: str):
    if "Translate" in prompt:
        import json, re
        ids = [json.loads(l)["id"] for l in prompt.splitlines() if l.startswith('{"id"')]
        return {"translations": [{"id": i, "en": "translated review text"} for i in ids]}
    if "recommendation" in prompt:
        return {"recommendation": "Fake recommendation."}
    p = prompt.lower()
    name = ("OTP login failures" if "otp" in p.split("example reviews")[0]
            else "Theme " + str(abs(hash(prompt)) % 1000))
    return {"name": name, "type": "complaint", "summary": "Fake summary.",
            "severity": 4, "product_area": "login and KYC"}


def main():
    from tests import make_sample_data
    make_sample_data.main()
    llm.provider = lambda: "fake"
    llm.ask_json = fake_ask_json
    from src import pipeline
    import sys
    sys.argv = ["pipeline"]
    pipeline.main()

    themes = pd.read_parquet(processed("themes.parquet"))
    spikes = pd.read_parquet(processed("spikes.parquet"))
    reviews = pd.read_parquet(processed("reviews.parquet"))
    assert (themes["name"] == "OTP login failures").sum() == 1, "same-name merge failed"
    assert (reviews.loc[reviews["lang"] == "hi", "text_en"] == "translated review text").all()
    hit = spikes[(spikes["app"] == "PhonePe") & (spikes["name"] == "OTP login failures")
                 & (spikes["top_version"] == "9.0.0")]
    assert len(hit), "planted PhonePe login spike not detected"
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
