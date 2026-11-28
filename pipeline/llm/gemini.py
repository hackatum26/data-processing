"""Gemini fallback (LLM_PROVIDER=gemini). Needs the optional extra: uv sync --extra gemini, and GEMINI_API_KEY in .env.

PDFs go through the Gemini Files API (up to 50 MB). Only temporary 5xx errors are retried; rate limits (429) stop the run.
"""

import time
from contextlib import contextmanager
from functools import cache
from io import BytesIO

from langchain_core.messages import AIMessage

from .. import config
from .base import FatalLLMError, ItemError, Usage, scrub


@cache
def _key() -> str:
    return config.require("GEMINI_API_KEY")


@cache
def _files_client():
    from google import genai

    return genai.Client(api_key=_key())


class GeminiProvider:
    name = "gemini"

    def model_id(self, task: str) -> str:
        return config.GEMINI_MODEL

    @cache
    def chat(self, task: str, max_tokens: int | None = None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        # max_retries=1: the Google SDK would also retry 429s; 5xx retries come from _retry() below
        return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, google_api_key=_key(), max_retries=1)

    def _retry(self, runnable):
        from langchain_google_genai.chat_models import GoogleAPIError

        return runnable.with_retry(
            retry_if_exception_type=(GoogleAPIError,), stop_after_attempt=4, wait_exponential_jitter=True
        )

    def invoke_chat(self, task: str, messages, max_tokens: int | None = None):
        return self._retry(self.chat(task, max_tokens)).invoke(messages)

    def structured(self, task: str, schema: type, max_tokens: int = 4000):
        return self._retry(self.chat(task).with_structured_output(schema, include_raw=True))

    @contextmanager
    def pdf_parts(self, data: bytes, name: str):
        client = _files_client()
        file = client.files.upload(file=BytesIO(data), config={"mime_type": "application/pdf", "display_name": name})
        try:
            while file.state.name == "PROCESSING":
                time.sleep(2)
                file = client.files.get(name=file.name)
            if file.state.name != "ACTIVE":
                raise ItemError("failed", f"Gemini could not process {name}: {file.state.name}")
            yield [{"type": "file", "file_id": file.uri, "mime_type": "application/pdf"}]
        finally:
            client.files.delete(name=file.name)

    def cache_marker(self) -> None:
        return None

    def check(self, message: AIMessage) -> None:
        reason = (message.response_metadata or {}).get("finish_reason", "")
        if str(reason).upper() in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT"}:
            raise ItemError("refused", f"model stopped with {reason}")
        if str(reason).upper() == "MAX_TOKENS":
            raise ItemError("truncated", "output hit max_tokens")

    def usage(self, message: AIMessage) -> Usage:
        meta = message.usage_metadata or {}
        details = meta.get("input_token_details") or {}
        return Usage(meta.get("input_tokens", 0), meta.get("output_tokens", 0), details.get("cache_read", 0) or 0, 0)

    def classify(self, exc: BaseException) -> BaseException:
        from langchain_google_genai.chat_models import GoogleRateLimitError

        if isinstance(exc, GoogleRateLimitError):
            return FatalLLMError("Gemini rate limit / quota reached: wait for the reset or enable billing, then rerun")
        return exc if isinstance(exc, (FatalLLMError, ItemError)) else ItemError("failed", scrub(exc))

    def preflight(self, tasks: list[str]) -> None:
        _key()
        return None
