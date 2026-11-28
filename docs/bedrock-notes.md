# Bedrock notes (Phase 0 spike, 2026-11-28)

Produced with `scripts/bedrock_spike.py` (never prints the key). Re-run it after getting new permissions.

## Access

- Endpoint: `bedrock-runtime`, Converse API, region **eu-central-1**, EU geo inference profiles (`eu.*`).
- Auth: short-term Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK` (12 h). boto3/botocore pick it up from the environment.
- **A short-term key only works in the region it was generated in.** A key generated in eu-north-1 returns
  `AccessDeniedException: Authentication failed` for every call in eu-central-1. Generate keys in the eu-central-1 console.
- **Invocable models: only `eu.anthropic.claude-haiku-5-5`.** 26 other Anthropic profiles (Opus 5.5, Sonnet 5.5, Opus 5,
  Sonnet 5, 4.x, ...) return `not authorized to perform: bedrock:InvokeModel` (team IAM policy). `ListInferenceProfiles` works
  in eu-central-1 (59 profiles). → default `BEDROCK_MODEL_ID=eu.anthropic.claude-haiku-5-5`.

## Key format (verified)

`bedrock-api-key-` + base64 of a SigV4 presigned URL (`bedrock.amazonaws.com/?Action=CallWithBearerToken&...`):
- `X-Amz-Date` = issue time, `X-Amz-Expires` = validity in seconds (43200 = 12 h)
- `X-Amz-Credential` = `<access key>/<date>/<region>/bedrock/aws4_request` → region of the key
So expiry and region can be checked locally without a call (`pipeline/preflight.py`).

## Error shapes (verified)

| Situation | Code | HTTP | Message | Retried by botocore (adaptive, 8) |
|---|---|---|---|---|
| Garbage key | `AccessDeniedException` | 403 | `Missing required parameters in the API Key` | no (1 attempt) |
| Invalid / wrong-region key | `AccessDeniedException` | 403 | `Authentication failed: Please make sure your API Key is valid.` | no |
| Model not allowed for the team | `AccessDeniedException` | 403 | `User: ... is not authorized to perform: bedrock:InvokeModel ...` | no |

Same code for "bad key" and "model not allowed" → classify by message. An expired key could not be tested yet; the local
expiry check covers it, and `ExpiredTokenException` / `UnrecognizedClientException` are treated as key errors too.

## Model behaviour (Haiku 5.5, `2.1_kNN.pdf`, 34 pages)

- PDF via LangChain standard file block (`{"type": "file", "mime_type": "application/pdf", "base64": ..., "name": ...}`)
  → Converse `document`. Works **without** citations: formulas identical to wiki `methods/knn.md`, plots described
  (visual understanding, not text-only). Citations on: same quality, ~2.3k more input tokens → not used.
- ~59k input tokens for 34 pages (~1.75k tokens/page); ~20 s for a 3.8k-token summary.
- Slide footer numbers differ from PDF page numbers → prompts must say "PDF pages a–b".
- Prompt caching: `{"cachePoint": {"type": "default"}}` after the PDF block → 2nd call `cache_read=59248`, 6 s instead of 9 s.
  LangChain's `usage_metadata` showed `cache_creation=0` on the 1st call → read raw usage from `response_metadata` instead.
- Structured output: `with_structured_output(Model, method="json_schema")` with a 119-value enum of wiki ids works,
  ~5 s per call, no noticeable schema compile delay. Pydantic `extra="forbid"` → `additionalProperties: false`.

## End-to-end check (pipeline code, 2026-11-28, Haiku 5.5)

| Call | Input | Output | Latency |
|---|---|---|---|
| summarize lecture ML 2.1 §1 (PDF pages 2–15 of 34) | 59.5k | 4.0k | 17 s |
| summarize exercise 02 (3-page sheet + 9-page solution, 2 PDFs) | 25.3k | 8.0k | 30 s |
| conceptualize (119-id enum, vocabulary cached) | 6.5–9.5k | 0.3–0.9k | 3–6 s |

Exercise output keeps every problem statement, data table and solution step (checked against the PDF).

## Lecture stats calls (Haiku 5.5)

| Lecture | Pages | Input | Output | Latency |
|---|---|---|---|---|
| ML 2.1, page ratings / concepts | 34 | 60k / 61k | 0.8k / 2.3k | 13 s / 14 s |
| I2DL 2, page ratings / concepts | 85 | 146k / 146k | 2.1k / 2.3k | 16 s / 17 s |

Every page was rated (34/34, 85/85). **Prompt caching did not hit between the two calls**: the cached prefix includes the
structured-output schema, so a different schema means a new prefix (calls with the same schema, e.g. conceptualize,
do hit the cache). Kept as two calls anyway for quality; ML + I2DL ≈ 15 lectures × 2 × 60–150k input tokens.

Since 2026-11-29 the page ratings and the concept audit are **one call** (combined schema), so the PDF is read once:
ML 2.1 61k input / 4.8k output / 28 s, I2DL 2 147k / 9.2k / 52 s; all pages rated (34/34, 85/85). Plus a text-only
notes call (~3–4k input, ~2 s).

Since 2026-11-28 (demo speed) the two audits run again as **two parallel calls** on the whole lecture PDF: wall time is
the longer call instead of one long call (I2DL 2: pages 20 s ∥ concepts 24 s + notes 9 s = 34 s, was 55 s), at the
price of reading the PDF twice (~146k input tokens per audit for 85 pages).
