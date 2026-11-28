# data-processing

Data processing pipeline for our lecture wiki. Uploaded course material is processed by agents into three databases,
and these databases **are** the wiki: courses, lecture sections, summaries, a concept hierarchy that grows with every
upload, a glossary, wiki pages and lecture statistics.

**How it works in detail (stages, databases, Bedrock, reliability): [docs/pipeline.md](docs/pipeline.md).**
**Idea, motivation, methods (and where RAG fits in) and pitch: [docs/concept-and-pitch.md](docs/concept-and-pitch.md).**

## Use case

1. **Base wiki (a snapshot, not built by the pipeline):** Maschinelles Lernen (`ml`), I2DL (`i2dl`) and
   Datenbanksysteme (`dbs`) from `mock-data/`. It was generated once by the agents, then curated by hand (concept
   hierarchy, duplicates) and is stored in [`base/`](base/): courses, documents, summaries, wiki pages, lecture
   reports and the Neo4j graph. `python -m pipeline base load` loads it into empty databases; the PDFs for the raw
   bucket come from `mock-data/` ([`base.toml`](base.toml) maps them). Hierarchy: Science > Computer Science >
   Machine Learning (> Deep Learning …) / Databases, Science > Mathematics > Linear Algebra.
2. **The pipeline adds one lecture at a time on top:** a professor selects an existing course by its id and fills in
   the three upload sections: **lecture** (slides), **exercise / exam** (sheet + solution, optional), **additional
   reading** (book chapter, publication, optional). The worker adds it to that course's part of the wiki: sections,
   summaries, lecture statistics for the slides, concepts placed into the existing hierarchy, updated concept pages,
   lecture and course pages.

## Input: the queue bucket

```
queue/
  ml/                              course id (an existing course: python -m pipeline courses)
    lecture/8_svm.pdf              upload section "lecture": number from the file name (8_svm → ml/8)
    exercise/8/sheet.pdf           upload section "exercise / exam" of lecture 8
    exercise/8/sheet_solution.pdf  solutions are paired by name, also when uploaded later
    reading/8/bishop_ch7.pdf       upload section "additional reading" of lecture 8
    exercise/Old exams/…           no lecture folder: material of the whole course (base)
```

The worker ingests a file at its next poll (every 2 s), copies it to the **`raw`** bucket under the same key (the done
mirror), indexes it in MongoDB and removes it from the queue. Files for an unknown course id are moved to
`queue/_rejected/`.

| Kind | Contents | Sections |
|------|----------|----------|
| `lecture` | lecture slides | main topics of the slides, found by the structure agent |
| `exercise` | sheets, old / mock exams, paired with their solution; problems without an official solution get a step-by-step solution, marked **Generated solution (not official)** | 4-page chunks |
| `reading` | book chapters, publications, scripts, notes | PDF outline, ≤ 20 pages each |

## Pipeline

| # | Database | Contents |
|---|----------|----------|
| 1 | **Raw DB** ([Garage](https://garagehq.deuxfleurs.fr/), S3) | Original PDFs in the `raw` bucket (`{course}/{kind}/…`); MongoDB `courses` and `documents` (index with sections) |
| 2 | **Summary DB** (MongoDB `summaries`) | Detailed Markdown summary per section (`##` section, `###` topic, each block with its slide link like `[ML 2.1, S. 10–11](<ml/lecture/2.1_kNN.pdf#page=10>)`). Technical details and scientific accuracy first. |
| 3 | **Graph DB** (Neo4j) | `Concept` hierarchy (field → area → topic → concept, `PART_OF`) created by the concept agent, new upper levels by the root agent; connections across branches (`USES`, `RELATED` extends / special case of / alternative to / combines / compared with); `Course → Document → Section -COVERS-> Concept`, glossary `Term`s |
| | **Wiki pages** (MongoDB `wiki_pages`, `wiki_history`) | Concept pages merged by the page-writer agent with every new document, plus lecture, course, field and glossary pages |

```
queue ─ingest─► (1) Raw DB ─structure─► sections ─summarize─► (2) Summary DB ─concepts─► (3) Graph DB ─► wiki pages ─► eval
                    └─stats─► MongoDB lecture_stats + reports bucket
```

All LLM steps use **Amazon Bedrock** (Converse API via LangChain, `eu-central-1`, `eu.anthropic.claude-haiku-5-5`, the
only model our key may use; see [docs/bedrock-notes.md](docs/bedrock-notes.md)). Claude reads the PDFs directly,
including formulas and figures. Gemini is an optional fallback (`LLM_PROVIDER=gemini`, `uv sync --extra gemini`).

## Repository layout

```
├── docker-compose.yml     # Garage, MongoDB, Neo4j, the worker and the pipeline container
├── Dockerfile             # pipeline image (Python 3.13 + uv)
├── base/                  # the base wiki snapshot (MongoDB collections, Neo4j graph, reports): base load / export;
│                          #   tree.json = the base concept tree for the API
├── base.toml              # where the base PDFs are in mock-data/ (raw bucket keys -> files)
├── docker/garage/         # garage.toml and one-time init script (layout, key, buckets)
├── pipeline/              # python -m pipeline <command>
│   ├── base.py            # base wiki snapshot: load into empty databases / export
│   ├── catalog.py         # courses, documents, sections from queue keys
│   ├── ingest.py, raw.py  # (1) queue -> raw bucket + documents / courses index
│   ├── structure.py       # lecture title + main sections (agent)
│   ├── summarize.py       # (2) section summaries -> MongoDB
│   ├── graph_seed.py      # (3) course / document / section skeleton -> Neo4j (no LLM)
│   ├── concepts.py        # (3) concept agent + root agent: hierarchy, COVERS, glossary, uses / related
│   ├── wiki.py            # wiki pages (page-writer agent + generated pages)
│   ├── lecture_stats.py   # per-lecture informativity + self-containedness report
│   ├── flow.py            # per-document DAG used by the worker, progress events in `jobs`
│   ├── upload.py          # add one lecture (+ exercise / reading) like the frontend will, print the timeline
│   ├── evaluate.py        # checks of summaries, graph and pages (per document after every upload, or all)
│   ├── tree.py            # concept tree + connections as JSON for the API
│   ├── relations.py       # one-off relations agent: uses / related for the whole existing graph
│   ├── llm/               # provider interface: bedrock.py (default), gemini.py (fallback)
│   ├── preflight.py, runs.py, config.py
├── scripts/bedrock_spike.py  # Bedrock checks (key info, model access, PDF, caching)
├── docs/                  # pipeline.md (overview), bedrock-notes.md, timing tests
├── tests/                 # uv run pytest
└── mock-data/             # PDFs of the base wiki (gitignored)
```

## Running

Requirements: Docker, [uv](https://docs.astral.sh/uv/), `mock-data/` and a Bedrock API key.

```bash
cp .env.example .env                 # fill in secrets, incl. AWS_BEARER_TOKEN_BEDROCK
docker compose up -d garage mongo neo4j
./docker/garage/init.sh              # once: node layout, S3 key, buckets queue / raw / reports
docker compose up -d worker          # polls the queue every 2 s and processes new documents
docker compose run --rm pipeline base load       # once: load the base wiki (base/ + PDFs from mock-data/)
docker compose logs -f worker
```

Add a lecture to an existing course (`upload` does what the frontend will do: it puts the files of the three upload
sections into the queue and prints the worker's timeline; it processes nothing itself):

```bash
docker compose run --rm pipeline courses
docker compose run --rm pipeline upload "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf" --course ml \
    --exercise sheet_02.pdf --solution sheet_02_solution.pdf --reading bishop_ch2.pdf
docker compose run --rm pipeline upload --course ml --lecture 2.1 --reading paper.pdf   # more material later
```

Any S3 client works as well (endpoint `http://localhost:3900`, path-style, region `garage`, keys from `.env`) with the
key layout above.

The concept tree for the API (nested hierarchy + `uses` / `related` connections between concepts) as JSON:
`docker compose run --rm pipeline tree --root computer-science --out tree.json` (format in
[docs/pipeline.md](docs/pipeline.md#concept-tree-as-json-for-the-api)).

One-off commands instead of the worker (`docker compose run --rm pipeline <command> [options]`): `all` (ingest + all
stages once), `ingest`, `structure`, `summarize`, `stats`, `seed`, `concepts`, `wiki`, `eval`, `relations`; `--dry-run` shows the
queue, the pending work and an estimate. They work on what is in the Raw DB index.

| Option | |
|---|---|
| `--courses ml,i2dl` | course ids (default all) |
| `--kinds lecture,exercise,reading` | kinds (default all) |
| `--only ml/2.1`, `--only ml/exercise` | single documents or id prefixes |
| `--limit N`, `--force`, `--concurrency N` | first N documents, redo finished work, parallel documents |
| `--dry-run`, `--allow-partial` | estimate only; start even if the key would expire before the run ends |

### Lecture statistics

For each lecture a professor uploads, from that lecture's slides only (the base wiki keeps the reports it was built
with), each as
**1–5 stars (half stars possible)** with a short "why" note:

| Measure | What it shows |
|---|---|
| **Informativity** (= 100 − redundancy) | How much of the slides carries new information (organizational pages excluded). |
| **Self-containedness** | How easily the lecture's concepts can be derived from the slides alone (defined, motivated, derived, notation, example; core concepts count twice). |

Stored in MongoDB `lecture_stats` and in the Garage `reports` bucket (`{course}/{no}.md` readable, `.json` all
ratings). The numbers are estimates meant as feedback.

### 12-hour Bedrock keys

Bedrock short-term API keys are valid for 12 h and only in `eu-central-1`. Before LLM work the pipeline checks the key
(expiry and region are read from the key itself, then one tiny call). When a key expires, the worker keeps ingesting
and pauses the LLM work; put a new key in `.env` and run `docker compose up -d worker`, it continues where it stopped.
The key is never baked into the image, logged or stored in MongoDB.

### Where to look

- Neo4j browser: http://localhost:7474 (user `neo4j`, password from `.env`), e.g. the indented tree under
  Computer Science:
  ```cypher
  MATCH p = (c:Concept)-[:PART_OF*0..]->(:Concept {id: 'computer-science'})
  WITH c, length(p) AS depth, [n IN reverse(nodes(p)) | n.label] AS path
  RETURN reduce(s = '', i IN range(1, depth) | s + '    ') + c.label + '  (' + c.level + ')' AS tree ORDER BY path
  ```
- MongoDB `mongodb://localhost:27017`, database `wiki`: `wiki_pages`, `summaries`, `courses`, `documents`,
  `lecture_stats`, `jobs`, `runs`
- Garage S3 `http://localhost:3900`: buckets `queue`, `raw`, `reports`

`.env` holds secrets only; settings have defaults in `pipeline/config.py` or `docker-compose.yml`.
