# How the pipeline works

```
 mock-data/ (PDFs)          ML-resources/content (wiki)
 + sources.toml             courses · lectures (§ sections) · tree.txt · methods/*.md · glossary
        │                            │
        ▼                            ▼
   catalog.py ── documents: lecture | exercise (+ solution) | reading, with sections
        │
 (1) upload ───────────► Garage (S3)  raw/{course}/{kind}/…pdf      + MongoDB documents (index)
        │
 (2) summarize ─Bedrock─► MongoDB summaries   (## section → ### block + slide link)
     stats ─────Bedrock─► MongoDB lecture_stats + Garage stats/{course}/{no}.json/.md
        │
 (3) seed ──────────────► Neo4j: wiki tree + Course → Document → Section + wiki COVERS
     conceptualize Bedrock► Neo4j: Section -COVERS{llm}→ Concept
     concepts ──Bedrock──► Neo4j: Term, USES{llm}, ProposedConcept
        │
     eval ──────────────► MongoDB eval_runs (comparison with the wiki)
```

It runs as `docker compose run --rm pipeline <stage> [--only ml/2.1 …]`; `all` runs every stage in this order
(`eval` is separate). `--dry-run` shows the pending work with a token and time estimate.

## Infrastructure (Docker Compose)

| Service | Purpose | Details |
|---|---|---|
| **Garage** v2.6.0 | Raw DB, S3-compatible object storage | Port 3900 (S3 API), path-style addressing, bucket `raw`. `docker/garage/init.sh` sets the node layout, imports the S3 key from `.env` and creates the bucket. Accessed with boto3 using explicit Garage keys, so it never mixes with the Bedrock key. |
| **MongoDB** 8.0 | Summary DB + metadata | Database `wiki`, collections `documents`, `summaries`, `lecture_stats`, `runs`, `eval_runs` |
| **Neo4j** 2026.10 | Graph DB | Bolt 7687, browser at http://localhost:7474 |
| **pipeline** | Python 3.13 + uv + LangChain | Reads `mock-data/` and the wiki as read-only mounts. Secrets come from `.env` via `env_file` and are never baked into the image (`.dockerignore`). |

## Input: three kinds of documents

`pipeline/catalog.py` turns the files into documents with sections:

- **lecture:** sections come from the wiki's `lectures.txt` (`§ 16  Choosing k …`). Pages the wiki marks to skip are
  removed.
- **exercise:** sheets and old or mock exams (`sources.toml`). Each is paired with its solution file by matching names
  (numbers in the name plus word overlap).
- **reading:** books and notes (`sources.toml`). They are split by the PDF's table of contents into sections of at
  most 40 pages; front/back matter is skipped. Opt-in (`--kinds lecture,exercise,reading`) because the books have
  600–1000 pages.

## (1) Raw DB: upload, no LLM

- Each PDF is stored unchanged in Garage under `raw/{course}/{kind}/{path}`, with its SHA-256 hash and page count as
  metadata. If the hash hasn't changed, nothing is uploaded.
- MongoDB `documents` is the index: kind, hashes, pages, sections and the linked solution file. All later stages read
  this index, never the input folders.

## (2) Summary DB: summarize

- **One Bedrock call per section**, and the call only gets that section's pages, cut out with pypdf. The model can't
  drift into neighbouring sections, and each page is read once.
  - Exception: an exercise sheet goes in whole, together with its solution PDF.
- One prompt per kind:
  - keep every definition, formula (LaTeX), algorithm step and result;
  - describe figures;
  - add nothing that isn't on the slides;
  - exercises: problem statement, the concepts it tests and the full solution steps.
- The wiki's own topic names for those pages (the `###` key-point headings of its boxes) are passed as heading
  suggestions.
- The model ends every `###` heading with a page tag `{p. 3–5}`. The code converts it to lecture pages and appends a
  wiki link like `[ML 2.1, S. 10–11](<…#page=10>)` to each block.
- Each section is saved immediately with a fingerprint: PDF hash, page range, prompt version and model.

Document shape: `summaries` `{_id: "ml/2.1", course, kind, title, status, markdown, sections: {"01": {title, start,
end, markdown, blocks: [{heading, start, end, slide_link, markdown}], fingerprint, model, …}}}`.

## Lecture statistics (stats)

For the lecturer, based on the lecture slides only. Two measures, each 1–5 stars in half steps with a short note
explaining the rating:

- **Informativity** (= 1 − redundancy): how much of the slides carries new information. Organizational pages
  (logistics, exam info, title page) and the wiki's skip-pages are excluded.
- **Self-containedness:** how easily the lecture's concepts can be derived from the slides alone (defined, motivated,
  derived completely, notation introduced, example, followable with standard prerequisites; core concepts count twice).

Two calls per lecture:
1. one audit call on the slide PDF that rates every page (category, how much new information it adds) and audits the
   concepts;
2. a text-only call that writes the two "why" notes from the ratings.

The scores are computed in code (raw value r ∈ [0, 1] → 1 + 4r, rounded to half stars; r is kept as `raw`). Results
go to MongoDB `lecture_stats`, plus `stats/{course}/{lecture}.json` and `.md` in Garage. Each lecture is rated once;
model and prompt version are part of the report.

## (3) Graph DB

- **seed** (no LLM): the wiki's 119 ids as `Concept` nodes with `IS_A` (model families), `IN_GROUP` (concept groups),
  `RELATED` and `USES {source:"wiki"}`. Then `Course → Document (:Lecture / :Exercise / :Reading) → Section`. The
  wiki's own slide links become `COVERS {source:"wiki"}`.
- **conceptualize** (LLM, one call per section): which wiki concepts the section covers, each marked primary or
  mentioned. The answer must use the wiki's ids (a fixed list in the schema), so the model can't invent new labels.
- **concepts** (LLM, one call per lecture, on its summaries):
  - glossary terms in the wiki's format (`Term (also …) — definition`), matched to its 187-term glossary;
  - `uses` relations (model → concept, like the wiki's concept matrix);
  - new concepts, stored as `ProposedConcept` for review and never merged automatically.

## Bedrock

- **API:** the Bedrock Converse API through LangChain `ChatBedrockConverse` (langchain-aws), region `eu-central-1`.
- **Model:** `eu.anthropic.claude-haiku-5-5`, the only model our key may use.
- **PDFs:** sent inline as base64 document blocks; Claude reads the text, formulas and figures directly.
- **Structured output:** JSON-schema output (`outputConfig.textFormat`). Pydantic models declare closed objects
  (`additionalProperties: false`) and the wiki ids are an enum.
- **Auth:** a short-term API key in `AWS_BEARER_TOKEN_BEDROCK`, valid 12 h and only in the region it was generated in.
  The key encodes its own expiry and region, so the pipeline checks both locally before making any call.
- **Retries:** botocore retries throttling and server errors (adaptive mode, 8 attempts). Key errors (403) are never
  retried.
- **Limits:** at most 100 PDF pages and 5 documents per request.
- **Caching:** prompt caching (`cachePoint`) only hits when the structured-output schema stays the same.
- **Haiku quirk:** it thinks before answering (about 1k output tokens), so `max_tokens` must leave room for that.

More in [bedrock-notes.md](bedrock-notes.md).

## Reliability

- **Preflight:** before any LLM stage, the pipeline checks that the key exists, isn't expired, is for the right
  region, and that the model answers. It refuses to start a run likely to outlast the key (`--allow-partial`
  overrides this).
- **Resume:** every finished section or lecture is written immediately with its fingerprint, and a rerun skips
  everything already done. When the key expires mid-run, the pipeline stops with
  `Bedrock API key expired: generate a new one in the console (eu-central-1), put it in .env, rerun the same command`.
  Rerunning after a key refresh continues where it stopped, with no rebuild needed.
- **Logging:** every LLM call is logged in `runs` (tokens, latency, status). Prompts, answers and keys are never stored.
- **Configuration:** `.env` holds only secrets. Settings have defaults in `pipeline/config.py`; endpoints, region and
  `WIKI_DIR` are set in `docker-compose.yml`.

## Numbers from ML 2.1 (34 pages, Haiku 5.5)

| Step | Calls | Input tokens | Time |
|---|---|---|---|
| Summaries | 4 | ~60k | ~40 s |
| Stats | 2 | ~64k | ~30 s |
| Section → concept mapping | 4 | ~7k each | ~3 s each |
| Glossary / `uses` / new concepts | 1 | ~14k | ~30 s |

I2DL 2 (85 pages): stats 2 calls, ~151k input tokens, ~54 s.

`eval` for ML 2.1 (a check of the pipeline against the wiki, not part of the lecture statistics):
- Concept recall 1.00, precision 0.22: the wiki links this lecture only to its `knn` and `eval` boxes, so the LLM's
  other correct links count as "extra".
- Glossary: 27 terms, 24 of them already in the wiki glossary.
- Summary checks: no problems.

## Worth knowing

- **Constraints:** Haiku only, ML + I2DL only, and keys that last 12 hours.
- **Wiki dependency:** the wiki repo must be checked out next to this one (`../ML-resources`), because sections, ids,
  glossary and gold links all come from it. The pipeline reads it but never writes to it.
- **Scores are estimates:** the LLM ratings are meant as feedback, and each report says which model and prompt version
  produced it.
- **Open for later:** the API contract with the frontend, export drafts in the wiki's format, a first run of
  `reading`, and a check that the Gemini fallback still works.
