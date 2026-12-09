"""Small LLM wrapper for Groq or Gemini with JSON output, retries and a disk
cache, so re-running the pipeline never pays for the same prompt twice."""
import hashlib
import json
import os
import re
import time

from src.common import config, path

_CACHE_FILE = path(f"{config.CACHE_DIR}/llm_cache.jsonl")
_cache: dict[str, str] | None = None


def provider() -> str:
    p = config.LLM_PROVIDER
    if p != "auto":
        return p
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "none"


def available() -> bool:
    return provider() != "none"


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if _CACHE_FILE.exists():
            for line in _CACHE_FILE.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    _cache[row["k"]] = row["v"]
                except (json.JSONDecodeError, KeyError):
                    pass
    return _cache


def _call_groq(prompt: str) -> str:
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    r = client.chat.completions.create(
        model=config.GROQ_MODEL, temperature=0.2,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return r.choices[0].message.content


def _call_gemini(prompt: str) -> str:
    from google import genai
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    client = genai.Client(api_key=key)
    r = client.models.generate_content(
        model=config.GEMINI_MODEL, contents=prompt,
        config={"temperature": 0.2, "response_mime_type": "application/json"},
    )
    return r.text


class FatalLLMError(RuntimeError):
    """An error retrying cannot fix: bad key, unknown model, no access."""


def _is_fatal(e: Exception) -> bool:
    status = getattr(e, "status_code", None) or getattr(e, "code", None)
    return status in (400, 401, 403, 404) or type(e).__name__ in (
        "AuthenticationError", "PermissionDeniedError", "NotFoundError")


def _parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    return json.loads(text)


def ask_json(prompt: str, retries: int = 4):
    """Send a prompt that asks for JSON; return the parsed object."""
    p = provider()
    if p == "none":
        raise RuntimeError("No LLM key set (GROQ_API_KEY or GEMINI_API_KEY).")
    cache = _load_cache()
    key = hashlib.sha256(f"{p}|{prompt}".encode()).hexdigest()
    if key in cache:
        return _parse_json(cache[key])

    call = _call_groq if p == "groq" else _call_gemini
    last_err = None
    for attempt in range(retries):
        try:
            text = call(prompt)
            result = _parse_json(text)
            cache[key] = text
            with _CACHE_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": text}) + "\n")
            return result
        except Exception as e:  # rate limits, bad JSON, timeouts
            if _is_fatal(e):
                raise FatalLLMError(f"{type(e).__name__}: {e}") from e
            last_err = e
            wait = 5 * 2 ** attempt
            print(f"    LLM error ({type(e).__name__}), retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"LLM failed after {retries} tries: {last_err!r}")
