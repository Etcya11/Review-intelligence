"""Step 1c: translate Hindi (Devanagari) reviews to English with the LLM.

    python -m src.translate

Fills the text_en column. English reviews are left as they are. Skipped
automatically when no LLM key is set; the multilingual embedding model still
groups Hindi reviews with matching English ones, so clustering works either way.
"""
import json

import pandas as pd

from src import llm
from src.common import config, path

BATCH = 25

PROMPT = """Translate each Hindi app review below into natural English.
Keep the meaning, tone and any app or bank names. Do not add anything.
Return JSON: {{"translations": [{{"id": <id>, "en": "<english>"}}, ...]}}

Reviews:
{items}"""


def translate(df: pd.DataFrame) -> pd.DataFrame:
    todo = df.index[(df["lang"] == "hi") & (df["text_en"] == df["content"])]
    if len(todo) == 0:
        print("No Hindi reviews to translate.")
        return df
    if not (config.TRANSLATE_HINDI and llm.available()):
        print(f"Skipping translation of {len(todo):,} Hindi reviews (no LLM key "
              "or TRANSLATE_HINDI is off).")
        return df

    print(f"Translating {len(todo):,} Hindi reviews in batches of {BATCH}")
    for start in range(0, len(todo), BATCH):
        idx = todo[start:start + BATCH]
        items = "\n".join(json.dumps({"id": int(i), "text": df.at[i, "content"]},
                                     ensure_ascii=False) for i in idx)
        try:
            out = llm.ask_json(PROMPT.format(items=items))
            for row in out.get("translations", []):
                i = int(row["id"])
                if i in idx and row.get("en"):
                    df.at[i, "text_en"] = row["en"].strip()
        except Exception as e:
            print(f"  batch {start // BATCH + 1} failed, keeping originals: {e}")
        print(f"  {min(start + BATCH, len(todo)):,}/{len(todo):,}", end="\r")
    print()
    return df


def main():
    p = path(config.CLEAN_PATH)
    df = pd.read_parquet(p)
    df = translate(df)
    df.to_parquet(p, index=False)
    print(f"Updated {config.CLEAN_PATH}")


if __name__ == "__main__":
    main()
