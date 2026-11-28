"""Settings. Secrets come from .env (see .env.example); everything else has a default here.
Container-specific values (endpoints, AWS_REGION, DATA_DIR=/data) are set in docker-compose.yml."""

import os
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name) or default


def require(name: str) -> str:
    """Read a required secret; fail with a clear message instead of a KeyError."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set: add it to .env")
    return value


# Input
DATA_DIR = Path(_env("DATA_DIR", "mock-data"))  # base material of the wiki (see base.toml)
BASE_FILE = Path(_env("BASE_FILE", str(Path(__file__).resolve().parent.parent / "base.toml")))

# (1) Raw DB (Garage)
S3_ENDPOINT = _env("S3_ENDPOINT", "http://localhost:3900")
QUEUE_BUCKET = _env("QUEUE_BUCKET", "queue")  # uploads: {course}/{lecture|exercise|reading}/…pdf
S3_BUCKET = _env("S3_BUCKET", "raw")  # done mirror of the queue (same keys)
REPORTS_BUCKET = _env("REPORTS_BUCKET", "reports")  # lecture statistics: {course}/{lecture}.json / .md
QUEUE_SETTLE_SECONDS = int(_env("QUEUE_SETTLE_SECONDS", "0"))  # extra minimum age of a queue file before ingest
WATCH_INTERVAL = float(_env("WATCH_INTERVAL", "2"))  # seconds between queue polls (a listing costs ~10 ms)
PARALLEL_CALLS = int(_env("PARALLEL_CALLS", "16"))  # LLM calls in flight (all documents together)

# (2) Summary DB
MONGO_URI = _env("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = "wiki"

# (3) Graph DB
NEO4J_URI = _env("NEO4J_URI", "bolt://localhost:7687")

# LLM
LLM_PROVIDER = _env("LLM_PROVIDER", "bedrock")  # bedrock | gemini
TASKS = ("summarize", "conceptualize", "judge")

AWS_REGION = _env("AWS_REGION", "eu-central-1")
# Only Claude Haiku 5.5 is invocable for our team (docs/bedrock-notes.md). Override per task when more models are allowed.
BEDROCK_MODEL_ID = _env("BEDROCK_MODEL_ID", "eu.anthropic.claude-haiku-5-5")
BEDROCK_MODEL_IDS = {t: _env(f"BEDROCK_MODEL_ID_{t.upper()}", BEDROCK_MODEL_ID) for t in TASKS}
BEDROCK_EFFORT = _env("BEDROCK_EFFORT")  # low | medium | high | xhigh | max; unset = model default
BEDROCK_MAX_TOKENS = int(_env("BEDROCK_MAX_TOKENS", "16000"))

GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
