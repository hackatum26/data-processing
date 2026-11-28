"""Provider interface shared by Bedrock (default) and Gemini (fallback), plus error types and secret scrubbing."""

import re
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

KEY_EXPIRED_MSG = (
    "Bedrock API key expired: generate a new one in the console (eu-central-1), put it in .env, rerun the same command"
)

_SECRET_PATTERNS = [re.compile(r"bedrock-api-key-[A-Za-z0-9+/=_-]+"), re.compile(r"AIza[0-9A-Za-z_-]{20,}")]


def scrub(text: object) -> str:
    """Remove API keys from text before it is printed or stored."""
    out = str(text)
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub("***", out)
    return out


class FatalLLMError(Exception):
    """Stops the whole run (no retry, nothing written for the current item). The message is shown to the user as is."""


class AuthKeyError(FatalLLMError):
    """Missing, invalid or expired API key."""


class ModelAccessError(FatalLLMError):
    """The key works but may not use this model."""


class ItemError(Exception):
    """Only the current item failed (validation error, refusal, truncated output); the run continues."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class Provider(Protocol):
    name: str

    def model_id(self, task: str) -> str: ...

    def chat(self, task: str, max_tokens: int | None = None) -> BaseChatModel: ...

    def structured(self, task: str, schema: type, max_tokens: int = 4000): ...

    def pdf_parts(self, data: bytes, name: str) -> AbstractContextManager[list[dict]]:
        """Content blocks that put one PDF into a HumanMessage."""
        ...

    def cache_marker(self) -> dict | None:
        """Block placed after stable content (system prompt + PDF) to cache it, or None if unsupported."""
        ...

    def check(self, message: AIMessage) -> None:
        """Raise ItemError if the response is unusable (refused, truncated)."""
        ...

    def usage(self, message: AIMessage) -> Usage: ...

    def classify(self, exc: BaseException) -> BaseException:
        """Map a provider exception to FatalLLMError / ItemError, or return it unchanged."""
        ...

    def preflight(self, tasks: list[str]) -> None:
        """Fail before any work if the provider can't be used for these tasks."""
        ...
