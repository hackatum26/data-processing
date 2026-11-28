"""Phase 0 spike: what does our Bedrock API key allow? Results go into docs/bedrock-notes.md.

    uv run scripts/bedrock_spike.py key                # decode expiry/region of AWS_BEARER_TOKEN_BEDROCK (no calls)
    uv run scripts/bedrock_spike.py models [region..]  # list + probe invocable model ids (1-token calls)
    uv run scripts/bedrock_spike.py errors             # error shapes for a broken key
    uv run scripts/bedrock_spike.py pdf MODEL_ID       # PDF fidelity on 2.1_kNN.pdf, with/without citations
    uv run scripts/bedrock_spike.py structured MODEL_ID
    uv run scripts/bedrock_spike.py cache MODEL_ID

Never prints the key.
"""

import base64
import os
import re
import sys
import time
import urllib.parse
from datetime import UTC, datetime, timedelta

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

KEY_ENV = "AWS_BEARER_TOKEN_BEDROCK"
CANDIDATES = [
    "eu.anthropic.claude-opus-5-5",
    "eu.anthropic.claude-sonnet-5-5",
    "eu.anthropic.claude-haiku-5-5",
    "eu.anthropic.claude-opus-5",
    "eu.anthropic.claude-sonnet-5",
    "global.anthropic.claude-sonnet-5-5",
]
NO_RETRY = Config(retries={"mode": "standard", "max_attempts": 1}, read_timeout=120, connect_timeout=10)


def scrub(text: str) -> str:
    return re.sub(r"bedrock-api-key-[A-Za-z0-9+/=_-]+", "bedrock-api-key-***", str(text))


def key_info() -> dict:
    key = os.environ.get(KEY_ENV, "")
    if not key:
        return {"present": False}
    body = key.removeprefix("bedrock-api-key-")
    raw = base64.b64decode(body + "=" * (-len(body) % 4)).decode()
    q = urllib.parse.parse_qs(urllib.parse.urlparse(raw if "://" in raw else "https://" + raw).query)
    issued = datetime.strptime(q["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    expires = issued + timedelta(seconds=int(q["X-Amz-Expires"][0]))
    region = q["X-Amz-Credential"][0].split("/")[2]
    return {"present": True, "issued": issued, "expires": expires, "region": region,
            "remaining": expires - datetime.now(UTC)}


def converse_ping(region: str, model_id: str) -> str:
    rt = boto3.client("bedrock-runtime", region_name=region, config=NO_RETRY)
    t = time.time()
    try:
        r = rt.converse(modelId=model_id, messages=[{"role": "user", "content": [{"text": "Reply with OK."}]}],
                        inferenceConfig={"maxTokens": 16})
        return f"OK ({time.time() - t:.1f}s, stop={r['stopReason']}, in={r['usage']['inputTokens']} out={r['usage']['outputTokens']})"
    except ClientError as e:
        err = e.response["Error"]
        return f"{err.get('Code')} [{e.response['ResponseMetadata'].get('HTTPStatusCode')}]: {scrub(err.get('Message'))[:160]}"


def cmd_key():
    info = key_info()
    if not info["present"]:
        sys.exit(f"{KEY_ENV} not set")
    print(f"issued  {info['issued']:%Y-%m-%d %H:%M} UTC\nexpires {info['expires']:%Y-%m-%d %H:%M} UTC "
          f"(remaining {info['remaining']})\nregion  {info['region']}")


def cmd_models(regions: list[str]):
    for region in regions:
        print(f"\n== {region}")
        bedrock = boto3.client("bedrock", region_name=region, config=NO_RETRY)
        listed = []
        try:
            profiles = bedrock.list_inference_profiles(maxResults=1000)["inferenceProfileSummaries"]
            listed = sorted(p["inferenceProfileId"] for p in profiles if "anthropic" in p["inferenceProfileId"])
            print(f"list_inference_profiles: {len(profiles)} profiles, anthropic: {listed}")
        except ClientError as e:
            print(f"list_inference_profiles: {e.response['Error'].get('Code')}: {scrub(e.response['Error'].get('Message'))[:160]}")
        for model_id in dict.fromkeys(CANDIDATES + listed):
            print(f"  {model_id:45s} {converse_ping(region, model_id)}")


def cmd_errors():
    region = key_info().get("region", "eu-central-1")
    good = os.environ.get(KEY_ENV)
    for label, value in [("garbage key", "bedrock-api-key-" + base64.b64encode(b"garbage").decode()),
                         ("truncated real key", (good or "")[:-40])]:
        os.environ[KEY_ENV] = value
        attempts = {"n": 0}
        rt = boto3.client("bedrock-runtime", region_name=region,
                          config=Config(retries={"mode": "adaptive", "max_attempts": 8}, read_timeout=60))
        rt.meta.events.register("before-send.*", lambda **kw: attempts.__setitem__("n", attempts["n"] + 1))
        try:
            rt.converse(modelId="eu.anthropic.claude-haiku-5-5", messages=[{"role": "user", "content": [{"text": "hi"}]}],
                        inferenceConfig={"maxTokens": 4})
            print(f"{label}: unexpectedly OK")
        except ClientError as e:
            err = e.response["Error"]
            print(f"{label}: code={err.get('Code')} http={e.response['ResponseMetadata'].get('HTTPStatusCode')} "
                  f"attempts={attempts['n']} msg={scrub(err.get('Message'))[:120]}")
    os.environ[KEY_ENV] = good or ""


# ---------- LangChain checks (ChatBedrockConverse) ----------

KNN_PDF = "mock-data/Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf"
SYSTEM = ("You write detailed lecture notes in Markdown for a university wiki. Keep every definition, formula "
          "(LaTeX, $...$ / $$...$$), algorithm step and result from the given slides. Do not add facts that are not on the slides.")


def chat(model_id: str, **kw):
    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(
        model=model_id, region_name=key_info()["region"], max_tokens=kw.pop("max_tokens", 8000),
        config=Config(read_timeout=300, connect_timeout=10, retries={"mode": "adaptive", "max_attempts": 8}), **kw,
    )


def pdf_block(citations: bool) -> dict:
    data = base64.b64encode(open(KNN_PDF, "rb").read()).decode()
    block = {"type": "file", "mime_type": "application/pdf", "base64": data, "name": "Lecture 2-1 kNN"}
    if citations:
        block["citations"] = {"enabled": True}
    return block


def usage(msg) -> str:
    u = msg.usage_metadata or {}
    d = u.get("input_token_details", {})
    return (f"in={u.get('input_tokens')} out={u.get('output_tokens')} "
            f"cache_read={d.get('cache_read')} cache_write={d.get('cache_creation')}")


def cmd_pdf(model_id: str, out_dir: str):
    from langchain_core.messages import HumanMessage, SystemMessage

    for citations in (False, True):
        t = time.time()
        msg = chat(model_id).invoke([SystemMessage(SYSTEM), HumanMessage([
            pdf_block(citations),
            {"type": "text", "text": "Summarize slides 2-15 of this lecture (k-NN classification & regression)."},
        ])])
        path = f"{out_dir}/knn_haiku_citations_{'on' if citations else 'off'}.md"
        open(path, "w").write(msg.text)
        print(f"citations={'on' if citations else 'off'}: {time.time() - t:.0f}s {usage(msg)} -> {path}")


def cmd_structured(model_id: str):
    from enum import Enum

    from pydantic import BaseModel, ConfigDict

    tree = open(os.environ.get("WIKI_DIR", "../ML-resources/content") + "/tree.txt").read()
    ids = [re.split(r"\s{2,}", line.strip())[1] for line in tree.splitlines()
           if line.strip() and not line.startswith("#") and not line.endswith(":") and "->" not in line
           and len(re.split(r"\s{2,}", line.strip())) >= 2]
    ConceptId = Enum("ConceptId", {i: i for i in ids})
    Role = Enum("Role", {"primary": "primary", "mentioned": "mentioned"})

    class Link(BaseModel):
        model_config = ConfigDict(extra="forbid")
        concept_id: ConceptId
        role: Role

    class SectionConcepts(BaseModel):
        model_config = ConfigDict(extra="forbid")
        links: list[Link]

    print(f"{len(ids)} ids in enum")
    text = open(f"{sys.argv[3]}/knn_haiku_citations_off.md").read() if len(sys.argv) > 3 else "k-NN, distance metrics, LOOCV"
    for attempt in (1, 2):
        t = time.time()
        res = chat(model_id, max_tokens=2000).with_structured_output(SectionConcepts, method="json_schema").invoke(
            f"Which wiki concepts does this lecture section cover?\n\n{text}")
        print(f"call {attempt}: {time.time() - t:.0f}s -> {[(l.concept_id.value, l.role.value) for l in res.links]}")


def cmd_cache(model_id: str):
    from langchain_core.messages import HumanMessage, SystemMessage

    for section in ("slides 2-15", "slides 16-19"):
        t = time.time()
        msg = chat(model_id, max_tokens=300).invoke([SystemMessage(SYSTEM), HumanMessage([
            pdf_block(False), {"cachePoint": {"type": "default"}},
            {"type": "text", "text": f"In one sentence: what is covered on {section}?"},
        ])])
        print(f"{section}: {time.time() - t:.0f}s {usage(msg)}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["key"]
    if cmd == "key":
        cmd_key()
    elif cmd == "models":
        cmd_models(args or [key_info().get("region", "eu-central-1"), "eu-central-1"])
    elif cmd == "errors":
        cmd_errors()
    elif cmd == "pdf":
        cmd_pdf(args[0], args[1])
    elif cmd == "structured":
        cmd_structured(args[0])
    elif cmd == "cache":
        cmd_cache(args[0])
    else:
        sys.exit(f"unknown command {cmd}")
