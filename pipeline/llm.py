"""Gemini via LangChain, plus PDF upload to the Gemini Files API (handles PDFs up to 50 MB)."""

import time
from functools import cache
from io import BytesIO

from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError

from . import config

# Retry only temporary server errors (5xx, e.g. 503 "high demand").
# Rate limits / exhausted quota (429, GoogleRateLimitError) fail immediately instead of looping.
RETRY = {"retry_if_exception_type": (GoogleAPIError,), "stop_after_attempt": 4, "wait_exponential_jitter": True}


def chat_model() -> ChatGoogleGenerativeAI:
    # max_retries=1: no extra retries inside the Google SDK (it would also retry 429s)
    return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, google_api_key=config.GEMINI_API_KEY, max_retries=1)


@cache
def files_client() -> genai.Client:
    return genai.Client(api_key=config.GEMINI_API_KEY)


def upload_pdf(data: bytes, name: str):
    """Upload PDF bytes to Gemini and wait until the file is ready. Returns the genai File."""
    client = files_client()
    file = client.files.upload(file=BytesIO(data), config={"mime_type": "application/pdf", "display_name": name})
    while file.state.name == "PROCESSING":
        time.sleep(2)
        file = client.files.get(name=file.name)
    if file.state.name != "ACTIVE":
        raise RuntimeError(f"Gemini could not process {name}: {file.state.name}")
    return file


def delete_file(file) -> None:
    files_client().files.delete(name=file.name)
