"""Shared helpers: config import, paths, star-based sentiment."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402

# Load a .env file if python-dotenv is installed (optional)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def path(rel: str) -> Path:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def processed(name: str) -> Path:
    return path(f"{config.PROCESSED_DIR}/{name}")


def star_sentiment(score: int) -> str:
    """Star rating as a sentiment label. Simple, transparent, and for app
    reviews it agrees with model-based sentiment most of the time."""
    if score <= 2:
        return "negative"
    if score == 3:
        return "neutral"
    return "positive"
