# How the pipeline works

```
 users upload               ML-resources/content (wiki)
 Garage bucket queue/       courses · lectures (§ sections) · tree.txt · methods/*.md · glossary
 {course}/{lecture|exercise|reading}/…pdf
        │                            │
        ▼                            ▼
   ingest.py + catalog.py ── documents: lecture | exercise (+ solution) | reading, with sections
        │
 (1) ingest ───────────► Garage bucket raw/ (same key, done mirror)   + MongoDB documents (index)
        │                 file removed from queue/
 (2) summarize ─Bedrock─► MongoDB summaries   (## section → ### block + slide link)
     stats ─────Bedrock─► MongoDB lecture_stats + Garage bucket reports/{course}/{no}.json/.md
        │
 (3) seed ──────────────► Neo4j: wiki tree + Course → Document → Section + wiki COVERS
     conceptualize Bedrock► Neo4j: Section -COVERS{llm}→ Concept
     concepts ──Bedrock──► Neo4j: Term, USES{llm}, ProposedConcept
        │
     eval ──────────────► MongoDB eval_runs (comparison with the wiki)
```

Normally the **worker** runs it (`docker compose up -d worker`, command `watch`): every 2 s it polls the queue,
ingests new files and runs each new document through all stages at once (`pipeline/flow.py`, see "Speed" below). One-off: `docker compose run --rm pipeline <command> [--only ml/2.1 …]`;
`all` runs ingest and every stage once (`eval` is separate). `--dry-run` shows the queue, the pending work and a token
and time estimate. `enqueue` (development) uploads `mock-data/` into the queue the way a user would.

## Infrastructure (Docker Compose)

| Service | Purpose | Details |
|---|---|---|
| **Garage** v2.6.0 | Raw DB, S3-compatible object storage | Port 3900 (S3 API), path-style addressing, buckets `queue` (uploads), `raw` (done mirror), `reports` (lecture statistics). `docker/garage/init.sh` sets the node layout, imports the S3 key from `.env` and creates the buckets. Accessed with boto3 using explicit Garage keys, so it never mixes with the Bedrock key. |
| **MongoDB** 8.0 | Summary DB + metadata | Database `wiki`, collections `documents`, `summaries`, `lecture_stats`, `runs`, `eval_runs` |
| **Neo4j** 2026.10 | Graph DB | Bolt 7687, browser at http://localhost:7474 |
| **worker** / **pipeline** | Python 3.13 + uv + LangChain | `worker` = long-running `watch` (restarts unless stopped); `pipeline` = one-off commands. Reads the wiki (and `mock-data/` for `enqueue`) as read-only mounts. Secrets come from `.env` via `env_file` and are never baked into the image (`.dockerignore`). |

## Input: the queue bucket, three kinds of documents

Users upload into `queue/{course}/{kind}/…pdf`. The course folder is the wiki id (`ml`) or the course name
(`Maschinelles Lernen (TUM)`); an unknown name becomes a new course. `lectures`/`exercises` are accepted too.
`pipeline/catalog.py` (`documents_from_keys`) turns the keys into documents with sections:

- **lecture:** matched to the wiki by file name; sections come from the wiki's `lectures.txt` (`§ 16  Choosing k …`).
  Pages the wiki marks to skip are removed. A lecture the wiki doesn't know is split by its PDF outline.
- **exercise:** sheets and old or mock exams. Each is paired with its solution file by matching names (numbers in the
  name plus word overlap), also with files ingested earlier (a solution uploaded after its sheet).
- **reading:** books and notes. They are split by the PDF's table of contents into sections of at most 40 pages;
  front/back matter is skipped.

## (1) Raw DB: ingest, no LLM

- A queue file is taken at the next poll (every 2 s) once its ETag is unchanged between two polls; keys outside
  the layout stay in the queue and are reported. `QUEUE_SETTLE_SECONDS` adds a minimum age if needed (default 0).
- Each PDF is stored unchanged in the `raw` bucket under the same key, with its SHA-256 hash and page count as
  metadata, then deleted from the queue. Identical content is not stored twice, and a crash between storing and
  deleting is harmless (the next ingest finds the same content).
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
  - exercises: problem statement, the concepts it tests and the full solution steps (**Official solution**);
    problems without one are solved by the model, marked **Generated solution (not official)**.
- Prompt versions are per kind, so a prompt change only redoes documents of that kind.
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

Three calls per lecture, the first two in parallel and each on the whole slide PDF (redundancy and derivability can
only be judged against all slides):
1. page audit: every page's category and how much new information it adds;
2. concept audit: the concepts the lecture teaches and how derivable each is from the slides;
3. a text-only call that writes the two "why" notes from both results.

The scores are computed in code (raw value r ∈ [0, 1] → 1 + 4r, rounded to half stars; r is kept as `raw`). Results
go to MongoDB `lecture_stats`, plus `{course}/{lecture}.json` and `.md` in the Garage `reports` bucket. Each lecture is rated once;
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
  Rerunning after a key refresh continues where it stopped, with no rebuild needed. The worker keeps ingesting with an
  expired key and pauses only the LLM stages; `docker compose up -d worker` after updating `.env` resumes them.
- **Worker errors** (a DB restart, network) are logged and retried on the next tick; the worker keeps running.
- **Logging:** every LLM call is logged in `runs` (tokens, latency, status). Prompts, answers and keys are never stored.
- **Configuration:** `.env` holds only secrets. Settings have defaults in `pipeline/config.py`; endpoints, region and
  `WIKI_DIR` are set in `docker-compose.yml`.

## Numbers from ML 2.1 (34 pages, Haiku 5.5)

| Step | Calls | Input tokens | Time |
|---|---|---|---|
| Summaries | 4 | ~60k | ~40 s |
| Stats | 3 (2 in parallel) | ~125k | ~20 s |
| Section → concept mapping | 4 | ~7k each | ~3 s each |
| Glossary / `uses` / new concepts | 1 | ~14k | ~30 s |

I2DL 2 (85 pages): stats 3 calls (pages ∥ concepts, then notes), ~296k input tokens, ~34 s.

`eval` for ML 2.1 (a check of the pipeline against the wiki, not part of the lecture statistics):
- Concept recall 1.00, precision 0.22: the wiki links this lecture only to its `knn` and `eval` boxes, so the LLM's
  other correct links count as "extra".
- Glossary: 27 terms, 24 of them already in the wiki glossary.
- Summary checks: no problems.

## Speed: per-document flow

LLM latency on Bedrock is dominated by output length (~250 output tokens/s; 16k tokens ≈ 60 s, 3k ≈ 12 s), not by
the number of calls. So the worker runs each document as a small dependency graph instead of stage after stage:

```
ingest ─┬─ stats audit + notes ───────────────────────────────────────┐
        ├─ summary §1 ─ mapping §1 ─┐                                 │
        ├─ summary §2 ─ mapping §2 ─┼─ joined summary ─ concepts ─────┴─ done
        └─ summary §n ─ mapping §n ─┘
```

- All LLM calls share one pool (`PARALLEL_CALLS`, default 16); 8 documents run at once.
- Exercises are cut into chunks of 4 pages of the solution file (+1 page so a problem can finish, + the same pages of
  the problem sheet when both files line up); each chunk covers the problems that start in it. Reading is cut into
  chapters of at most 20 pages. Before, an exam was one call whose full solutions hit `max_tokens` (16k).
- Truncated / refused sections are not retried automatically (`--force` redoes them); before, the worker retried them
  on every tick.
- A queue file is ingested at the next poll once its ETag is unchanged (2–4 s), not after 60 s.

Measured (Haiku 5.5, eu-central-1):

| | before | now |
|---|---|---|
| ML 2.1 (34 pages), upload → all results | ~3 min | **48 s** |
| I2DL 2 (85 pages), upload → all results | ~4 min | **49 s** (stats: page and concept audit in parallel) |
| 33 exams / sheets (1,180 pages) | ~60 min, 14 truncated | **~5 min**, none truncated |

## Demo

```bash
docker compose up -d worker
docker compose run --rm pipeline demo "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf"
docker compose run --rm pipeline demo "I2DL/Lectures/2.Linear.pdf" --course i2dl
```

`demo` removes the lecture's earlier results, uploads the PDF into the queue like a user would and prints the
worker's progress from MongoDB `jobs` as a timeline (upload, ingest, each section summary with its headings, each
section's concepts, the stars, the glossary), then where to show the results (Compass, report in `reports/`, Neo4j
query). The worker does all the work; `jobs` is also what a frontend can poll for progress.

## Worth knowing

- **Constraints:** Haiku only, ML + I2DL only, and keys that last 12 hours.
- **Wiki dependency:** the wiki repo must be checked out next to this one (`../ML-resources`), because sections, ids,
  glossary and gold links all come from it. The pipeline reads it but never writes to it.
- **Scores are estimates:** the LLM ratings are meant as feedback, and each report says which model and prompt version
  produced it.
- **Open for later:** the API contract with the frontend, export drafts in the wiki's format, a first run of
  `reading`, and a check that the Gemini fallback still works.
