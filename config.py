"""Central configuration. Everything can be overridden from the .env file."""
import os
import time

from dotenv import load_dotenv

load_dotenv()

# Models (check https://ai.google.dev/gemini-api/docs/models for current names)
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.8-flash")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

# Paths
DOCS_DIR = os.getenv("DOCS_DIR", "docs")
INDEX_DIR = os.getenv("INDEX_DIR", "index")

# Retrieval
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))       # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))  # characters shared between chunks
TOP_K = int(os.getenv("TOP_K", "4"))

# Agent
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))

# Pricing in USD per 1M tokens. Leave empty to skip cost estimates.
# Fill these from https://ai.google.dev/gemini-api/docs/pricing
PRICE_INPUT_PER_M = os.getenv("PRICE_INPUT_PER_M") or None
PRICE_OUTPUT_PER_M = os.getenv("PRICE_OUTPUT_PER_M") or None


def estimate_cost(input_tokens: int, output_tokens: int):
    """Return the estimated USD cost, or None if prices are not configured."""
    if PRICE_INPUT_PER_M is None or PRICE_OUTPUT_PER_M is None:
        return None
    return (input_tokens * float(PRICE_INPUT_PER_M)
            + output_tokens * float(PRICE_OUTPUT_PER_M)) / 1_000_000


def with_retry(fn, *args, retries: int = 4, **kwargs):
    """Call fn and retry on rate limits / temporary server errors (free tier friendly)."""
    from google.genai import errors

    delay = 5
    for attempt in range(retries + 1):
        try:
            return fn(*args, **kwargs)
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < retries:
                print(f"  [retry] API error {e.code}, waiting {delay}s...")
                time.sleep(delay)
                delay *= 2
                continue
            raise
