"""Amazon Bedrock (Converse API) via langchain-aws. Auth: short-term Bedrock API key in AWS_BEARER_TOKEN_BEDROCK.

Facts this relies on are in docs/bedrock-notes.md (key format, error shapes, PDF and caching behaviour).
"""

import base64
import os
import re
import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage

from .. import config
from .base import (
    KEY_EXPIRED_MSG,
    AuthKeyError,
    ItemError,
    ModelAccessError,
    Usage,
    scrub,
)

KEY_ENV = "AWS_BEARER_TOKEN_BEDROCK"
# Throttling / 5xx are retried by botocore; 403s are never retried by botocore (verified).
BOTO_CONFIG = Config(read_timeout=300, connect_timeout=10, retries={"mode": "adaptive", "max_attempts": 8})
_KEY_CODES = {"ExpiredTokenException", "UnrecognizedClientException", "InvalidSignatureException"}
_REFUSALS = {"content_filtered", "guardrail_intervened", "refusal"}


@dataclass
class KeyInfo:
    issued: datetime
    expires: datetime
    region: str

    @property
    def remaining(self) -> timedelta:
        return self.expires - datetime.now(UTC)


def key_info(key: str | None = None) -> KeyInfo | None:
    """Decode issue time, expiry and region from a short-term key (a base64 SigV4 presigned URL). None if not decodable."""
    key = key if key is not None else os.environ.get(KEY_ENV, "")
    try:
        body = key.removeprefix("bedrock-api-key-")
        url = base64.b64decode(body + "=" * (-len(body) % 4)).decode()
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url if "://" in url else "https://" + url).query)
        issued = datetime.strptime(q["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        return KeyInfo(issued, issued + timedelta(seconds=int(q["X-Amz-Expires"][0])), q["X-Amz-Credential"][0].split("/")[2])
    except (ValueError, KeyError, IndexError, UnicodeDecodeError):
        return None


def _client_error(exc: BaseException) -> ClientError | None:
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, ClientError):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


@cache
def _runtime_client():
    return boto3.client("bedrock-runtime", region_name=config.AWS_REGION, config=BOTO_CONFIG)


class BedrockProvider:
    name = "bedrock"

    def model_id(self, task: str) -> str:
        return config.BEDROCK_MODEL_IDS[task]

    @cache
    def chat(self, task: str, max_tokens: int | None = None) -> ChatBedrockConverse:
        extra = {"output_config": {"effort": config.BEDROCK_EFFORT}} if config.BEDROCK_EFFORT else None
        return ChatBedrockConverse(
            model=self.model_id(task),
            region_name=config.AWS_REGION,
            client=_runtime_client(),
            max_tokens=max_tokens or config.BEDROCK_MAX_TOKENS,
            additional_model_request_fields=extra,
        )

    def structured(self, task: str, schema: type, max_tokens: int = 4000):
        # json_schema = Bedrock outputConfig.textFormat; tool-calling would force tool_choice, which Claude 5.5 rejects.
        return self.chat(task, max_tokens).with_structured_output(schema, method="json_schema", include_raw=True)

    @contextmanager
    def pdf_parts(self, data: bytes, name: str):
        safe = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9\s()\[\]-]", " ", name)).strip()[:200] or "Lecture"
        yield [{"type": "file", "mime_type": "application/pdf", "base64": base64.b64encode(data).decode(), "name": safe}]

    def cache_marker(self) -> dict:
        return {"cachePoint": {"type": "default"}}

    def check(self, message: AIMessage) -> None:
        stop = (message.response_metadata or {}).get("stopReason")
        if stop in _REFUSALS:
            raise ItemError("refused", f"model stopped with {stop}")
        if stop == "max_tokens":
            raise ItemError("truncated", "output hit max_tokens")

    def usage(self, message: AIMessage) -> Usage:
        raw = (message.response_metadata or {}).get("usage") or {}
        meta = message.usage_metadata or {}
        details = meta.get("input_token_details") or {}
        return Usage(
            input_tokens=raw.get("inputTokens", meta.get("input_tokens", 0)),
            output_tokens=raw.get("outputTokens", meta.get("output_tokens", 0)),
            cache_read_tokens=raw.get("cacheReadInputTokens", details.get("cache_read", 0)) or 0,
            cache_write_tokens=raw.get("cacheWriteInputTokens", details.get("cache_creation", 0)) or 0,
        )

    def classify(self, exc: BaseException) -> BaseException:
        err = _client_error(exc)
        if err is None:
            if isinstance(exc, BotoCoreError):
                return ItemError("failed", scrub(exc))
            return exc
        code = err.response.get("Error", {}).get("Code", "")
        msg = scrub(err.response.get("Error", {}).get("Message", ""))
        status = err.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if "not authorized to perform" in msg:
            return ModelAccessError(f"Bedrock: this key may not use the model ({code}). Allowed models: see docs/bedrock-notes.md")
        if code in _KEY_CODES or status in (401, 403):  # every other 403 on bedrock-runtime is a key problem
            return AuthKeyError(KEY_EXPIRED_MSG)
        if code == "ValidationException":
            return ItemError("failed", f"{code}: {msg}")
        return exc  # throttling/5xx already retried by botocore -> let it stop the run (resumable)

    def preflight(self, tasks: list[str]) -> KeyInfo | None:
        if not os.environ.get(KEY_ENV):
            raise AuthKeyError(f"{KEY_ENV} is not set: generate a key in the Bedrock console ({config.AWS_REGION}) and put it in .env")
        info = key_info()
        if info:
            if info.region != config.AWS_REGION:
                raise AuthKeyError(
                    f"The Bedrock API key is for {info.region}, but the pipeline uses {config.AWS_REGION}: "
                    f"generate the key in the {config.AWS_REGION} console, put it in .env, rerun the same command"
                )
            if info.remaining.total_seconds() <= 0:
                raise AuthKeyError(KEY_EXPIRED_MSG)
        for model in sorted({self.model_id(t) for t in tasks}):
            try:
                _runtime_client().converse(
                    modelId=model,
                    messages=[{"role": "user", "content": [{"text": "Reply with OK."}]}],
                    inferenceConfig={"maxTokens": 8},
                )
            except Exception as exc:  # noqa: BLE001 - classify everything
                raise self.classify(exc) from None
        return info
