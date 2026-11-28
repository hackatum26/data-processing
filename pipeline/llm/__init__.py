"""LLM access for the pipeline. `provider()` returns the configured provider (LLM_PROVIDER=bedrock | gemini).

`call()` / `call_structured()` run one LLM call, map provider errors to FatalLLMError / ItemError and log it in `runs`.
"""

import logging
import time
from functools import cache

from .. import config, runs
from .base import (  # noqa: F401
    AuthKeyError,
    FatalLLMError,
    ItemError,
    ModelAccessError,
    Provider,
    Usage,
    scrub,
)

# Never let SDK debug logging print request headers (they carry the API key).
for _name in ("botocore", "boto3", "urllib3", "langchain_aws", "httpx", "google"):
    logging.getLogger(_name).setLevel(logging.WARNING)


@cache
def provider() -> Provider:
    if config.LLM_PROVIDER == "bedrock":
        from .bedrock import BedrockProvider

        return BedrockProvider()
    if config.LLM_PROVIDER == "gemini":
        from .gemini import GeminiProvider

        return GeminiProvider()
    raise SystemExit(f"Unknown LLM_PROVIDER={config.LLM_PROVIDER!r}: use bedrock or gemini")


DROPPED = ("Connection was closed", "Could not connect", "Read timeout", "Connection reset")
RETRIES = 2  # extra attempts after a dropped connection (botocore already retries throttling)


def _run(stage: str, item: str, task: str, fn):
    p = provider()
    for attempt in range(RETRIES + 1):
        start = time.time()
        try:
            result, message = fn(p)
            break
        except Exception as exc:  # noqa: BLE001 - every failure is classified and logged
            mapped = p.classify(exc)
            status = ("auth_expired" if isinstance(mapped, AuthKeyError)
                      else "model_denied" if isinstance(mapped, ModelAccessError)
                      else getattr(mapped, "status", "failed"))
            runs.log(stage, item, p.name, p.model_id(task), Usage(), time.time() - start, status, error=scrub(mapped))
            if status == "failed" and attempt < RETRIES and any(d in str(exc) for d in DROPPED):
                time.sleep(2 * (attempt + 1))
                continue
            if mapped is exc:
                raise
            raise mapped from None
    usage = p.usage(message) if message is not None else Usage()
    try:
        if message is not None:
            p.check(message)
    except ItemError as exc:
        runs.log(stage, item, p.name, p.model_id(task), usage, time.time() - start, exc.status, error=str(exc))
        raise
    runs.log(stage, item, p.name, p.model_id(task), usage, time.time() - start, "ok")
    return result, usage


def call(stage: str, item: str, task: str, messages) -> tuple[str, Usage]:
    """Plain chat call; returns (text, usage)."""

    def fn(p):
        if hasattr(p, "invoke_chat"):
            message = p.invoke_chat(task, messages)
        else:
            message = p.chat(task).invoke(messages)
        return message.text, message

    return _run(stage, item, task, fn)


def call_structured(stage: str, item: str, task: str, schema: type, messages, max_tokens: int = 4000):
    """Structured-output call; returns (parsed pydantic object, usage)."""

    def fn(p):
        out = p.structured(task, schema, max_tokens).invoke(messages)
        if out.get("parsing_error") or out.get("parsed") is None:
            raise ItemError("failed", f"structured output did not parse: {scrub(out.get('parsing_error'))}")
        return out["parsed"], out.get("raw")

    return _run(stage, item, task, fn)
