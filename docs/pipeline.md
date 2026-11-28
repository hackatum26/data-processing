# How the pipeline works

The three databases **are** the wiki. Nothing comes from an external wiki, concept tree or glossary.

1. **Base wiki (loaded, not built by the pipeline):** ML, I2DL and Datenbanksysteme from `mock-data/`, generated once
   by the agents and curated by hand, stored as a snapshot in `base/` (see "Base wiki" below). `python -m pipeline
   base load` puts it into empty databases. These are the wiki's courses.
2. **Adding a lecture (the pipeline):** a professor picks an existing course by its id (`ml`, `i2dl`, `dbs`; `python -m pipeline
   courses`) and uploads one lecture through three upload sections: **lecture** (slides), **exercise / exam** (sheet +
   solution, optional) and **additional reading** (book chapter, related publication, optional). The exercise and
   reading belong to that lecture. The worker adds everything to that course: sections and summaries, lecture
   statistics for the slides, concepts placed into the existing hierarchy, the concept pages it teaches updated, the
   lecture and course pages regenerated.

The pipeline only handles case 2: each uploaded document is added to the wiki that exists at that moment.

```
 base/ snapshot ──base load──► databases        professor: lecture + exercise/exam + reading for course id X
                                                                 │
                                 ┌───────────────────────────────┘
                                 ▼
             Garage bucket queue/{course id}/lecture/…pdf, exercise/{lecture no}/…pdf, reading/{lecture no}/…pdf
                                 │ ingest (no LLM; unknown course id → queue/_rejected/)
                                 ▼
 (1) Raw DB   Garage raw/ (same key) + MongoDB documents, courses
                                 │
        ┌──── stats ─────────────┤ structure (lectures): title + main sections ─────── Bedrock
        │  (lectures)            ▼
        │                summaries per section, in parallel ────────────────────────── Bedrock
        │                        ▼
        │  (2) Summary DB MongoDB summaries
        │                        ▼
        │                concepts: place the document's concepts into the hierarchy ── Bedrock
        │                (+ root agent: new upper levels, e.g. "Computer Science")
        │                        ▼
        │  (3) Graph DB   Neo4j: Concept hierarchy, COVERS, Term, USES / RELATED, Course → Document → Section
        │                        ▼
        │                wiki pages: concept pages (page writer) + generated pages ──────── Bedrock
        │                        ▼
        │                 MongoDB wiki_pages (+ wiki_history)
        │                        ▼
        │                eval: checks of this document (no LLM) ─► MongoDB eval_runs + jobs
        ▼
 MongoDB lecture_stats + Garage reports/{course}/{no}.json/.md
```

The **worker** (`docker compose up -d worker`, command `watch`) polls the queue every 2 s and runs each new document
through all stages at once (`pipeline/flow.py`). Progress events go to MongoDB `jobs`, which `upload` prints as a
timeline and a frontend can poll.

## Infrastructure (Docker Compose)

| Service | Purpose | Details |
|---|---|---|
| **Garage** v2.6.0 | Raw DB, S3-compatible object storage | Port 3900 (S3 API), path-style, buckets `queue` (uploads), `raw` (done mirror), `reports` (lecture statistics). `docker/garage/init.sh` sets the node layout, imports the S3 key from `.env` and creates the buckets. |
| **MongoDB** 8.0 | Summary DB, wiki pages, metadata | Database `wiki`: `courses`, `documents`, `summaries`, `wiki_pages`, `wiki_history`, `lecture_stats`, `jobs`, `runs`, `eval_runs` |
| **Neo4j** 2026.10 | Graph DB | Bolt 7687, browser at http://localhost:7474 |
| **worker** / **pipeline** | Python 3.13 + uv + LangChain | `worker` = long-running `watch`; `pipeline` = one-off commands. `mock-data/` is mounted read-only (base material, `upload`). Secrets come from `.env` and are never baked into the image. |

## Courses and the queue layout

- The courses come with the base wiki: MongoDB `courses` `{_id, folder, title, label}` (`ml` Machine Learning,
  `i2dl` Introduction to Deep Learning, `dbs` Datenbanksysteme; label for slide links like "ML 2.1" or "DBS 3").
- The three upload sections map to three folders (`lectures` / `exercises` are accepted too):

  | Upload section | Queue key | Document |
  |---|---|---|
  | lecture | `queue/ml/lecture/2.1_kNN.pdf` | `ml/2.1` (lecture statistics run on it) |
  | exercise / exam | `queue/ml/exercise/2.1/sheet.pdf` (+ `sheet_solution.pdf`) | `ml/exercise/2-1-sheet`, belongs to `ml/2.1` |
  | additional reading | `queue/ml/reading/2.1/bishop_ch2.pdf` | `ml/reading/2-1-bishop-ch2`, belongs to `ml/2.1` |

  The `{lecture no}/` folder is set by the client (frontend, `upload`); material without it belongs to the whole
  course (e.g. the base's old exams). Files for an unknown course id are moved to `queue/_rejected/…` with a `jobs`
  event (`status: rejected`).
- **lecture:** the number comes from the file name (`2.1_kNN.pdf` → 2.1, `2.Linear.pdf` → 2, `dbs1_03.pdf` → 3);
  document id `{course}/{no}`.
- **exercise:** sheets, old or mock exams; each is paired with its solution file by name within the same lecture
  folder (also when the solution is uploaded later). Cut into 4-page chunks of the solution file.
- **reading:** books, book chapters, notes, publications; split by the PDF outline into parts of at most 20 pages.

## (1) Raw DB: ingest, no LLM

- A queue file is taken at the next poll once its ETag is unchanged between two polls (`QUEUE_SETTLE_SECONDS` adds a
  minimum age, default 0).
- The PDF is stored unchanged in the `raw` bucket under the same key, then deleted from the queue. Identical content
  is not stored twice; a crash between storing and deleting is harmless.
- MongoDB `documents` is the index (kind, hashes, pages, sections, problem sheet). Lectures arrive with
  `sections: []`, `structured: false`; the structure agent fills them in.

## Structure agent (lectures)

One call per lecture on the whole slide PDF (`pipeline/structure.py`): the lecture title and its **main sections** at
the level of the slide outline / agenda (main topics, at least 4 pages each, never one per slide), each with its first
page; sections run to the next start. Title, agenda and organizational pages at the start are skipped. Runs in
parallel with the stats audit.

Start pages are grounded in the PDF text: the agent gets every page's slide title (first text line, pypdf) and names
the slide title at each start. The code then snaps the start to the page with that title (first page of a run of
equal titles) and, if a nearby slide matches the section title better, moves it there (only later if the skipped
slides fit the previous section). Without this the model's start pages drifted by a topic on ML 2.1 ("Choosing k"
started at the regression slides).

## (2) Summary DB: summarize

- **One Bedrock call per section**, with only that section's pages (cut out with pypdf), all sections in parallel.
- One prompt per kind: keep every definition, formula (LaTeX), algorithm step and result; describe figures; add
  nothing that isn't in the material. Exercises: problem, tested concepts and the full solution (**Official
  solution**); problems without one are solved by the model, marked **Generated solution (not official)**.
- The model ends every `###` heading with a page tag `{p. 3–5}`; the code converts it to document pages and appends a
  slide link like `[ML 2.1, S. 10–11](<ml/lecture/2.1_kNN.pdf#page=10>)` (target: the PDF in the raw bucket).
- Each section is saved with a fingerprint (PDF hash, pages, prompt version, model); a rerun skips finished work.

`summaries` `{_id: "ml/2.1", course, kind, title, status, markdown, sections: {"01": {title, start, end, markdown,
blocks: [{heading, start, end, slide_link, markdown}], fingerprint, model, …}}}`.

## (3) Graph DB: the concept hierarchy grows on the fly

```
(:Concept {id, label, level: field|area|topic|concept, definition, source:'llm', created_by})-[:PART_OF]->(:Concept)
(:Section)-[:COVERS {role: primary|mentioned, doc}]->(:Concept)
(:Concept)-[:USES {doc}]->(:Concept)
(:Concept)-[:RELATED {kind: extends|special_case_of|alternative_to|combines|compared_with, label, doc}]->(:Concept)
(:Term {key, name, aliases, definition})-[:DEFINED_IN {doc}]->(:Section),  (:Term)-[:ABOUT]->(:Concept)
(:Course {id, title, label})-[:HAS_DOCUMENT]->(:Document:Lecture|Exercise|Reading)-[:HAS_SECTION]->(:Section)
(:Lecture)-[:HAS_MATERIAL]->(:Exercise|Reading)
(:Course)-[:IN_FIELD]->(:Concept {level: 'field'})
```

- **Concept agent** (`pipeline/concepts.py`, one call per document after its summaries). It gets the current concept
  graph (id, label, level, parent), the glossary terms already in the wiki and the document's section summaries, and
  returns:
  - `new_concepts`: what the document teaches that the graph doesn't have yet, each under an existing concept or
    another new one; a new field when the material belongs to a discipline the graph doesn't have yet;
  - per section the concepts it covers (primary = taught in depth, mentioned);
  - glossary terms (matched to existing terms), `uses` and `related` connections (see below).
  Exercises only map onto existing concepts. Readings map every section onto the existing concepts they explain
  (primary when explained in depth, also if the concept already exists), so a reading adds to those concept pages.
  New nodes are merged by normalized label, so the same concept from two
  lectures is one node; parent cycles are cut.
- **Root agent:** whenever the graph has more than one top node (e.g. "Machine Learning" and "Databases"), a short
  text call creates the common upper level(s), e.g. "Computer Science", until there is one root.
- A sub-discipline is placed below its field (Computer Science > Machine Learning > Deep Learning), a separate
  discipline becomes a new field (Computer Science > Databases).
- Concept calls of the same course run one after another (each sees what the previous lecture created). A course's
  first concept call, which finds or creates its field, runs alone, so two courses processed at the same time never
  create competing fields; after that, courses run in parallel.

### Connections between concepts

Besides the hierarchy (`PART_OF`), concepts are linked across branches:

| Edge | Meaning | Example |
|---|---|---|
| `USES` | a method / model relies on a concept | Backpropagation → Chain Rule |
| `RELATED {kind: extends}` | a builds on / improves b | Residual Network → Convolutional Neural Network ("adds skip connections to") |
| `RELATED {kind: special_case_of}` | a is a special case of b | Linear Regression → Generalized Linear Model |
| `RELATED {kind: alternative_to}` | same task, different approach | Lasso ↔ Ridge Regression |
| `RELATED {kind: combines}` | a combines b with something else | Random Forest → Bagging |
| `RELATED {kind: compared_with}` | the material contrasts them | k-Means ↔ Gaussian Mixture Model |

The concept agent adds them for every uploaded document (`doc` = that document). For the base graph the relations
agent (`python -m pipeline relations`, one-off, 7 text calls of ≤ 60 concepts, each seeing the whole hierarchy)
added them for all concepts at once (`doc: "graph:relations"`, a rerun replaces them): 165 `uses`, 99 `related`.

### Concept tree as JSON (for the API)

`python -m pipeline tree [--root computer-science] [--out tree.json]`:

```json
{
  "root": "computer-science",
  "tree": {"id": "computer-science", "label": "Computer Science", "level": "field", "definition": "…",
           "page": "concept/computer-science", "taught_in": [{"section", "title", "slide_link"}],
           "children": [{"id": "databases", …, "children": […]}, {"id": "machine-learning", …}]},
  "connections": [{"source": "residual-network", "target": "convolutional-neural-network", "type": "related",
                   "kind": "extends", "label": "adds skip connections to"},
                  {"source": "backpropagation", "target": "chain-rule", "type": "uses"}],
  "counts": {"concepts": 376, "connections": 395}
}
```

Children are sorted by label; `taught_in` lists the lecture sections that teach the concept (primary `COVERS`);
`page` is the id in `wiki_pages`; connections only include edges with both ends inside the tree, one per (source,
target, type, kind). `base/tree.json` is the one of the base wiki; after uploads, run `tree` again.

## Wiki pages

MongoDB `wiki_pages` `{_id, kind, title, breadcrumb, markdown, sources, links, version, updated_at, updated_by}`,
previous versions in `wiki_history`. Page ids: `concept/{id}`, `course/{id}`, `lecture/{document id}`, `glossary`.

- **Concept pages (page-writer agent):** for every concept a document teaches (primary) or creates, the agent gets
  the current page and the document's summary blocks about it (with slide links) and returns only what is new: an
  optional definition and additions per `###` topic (new topics or new paragraphs for existing ones, each with its
  slide links). The code merges them into `## Key points` and renders `## Related`, so material from other documents
  is never rewritten or dropped. Pages are updated in parallel, each by one document at a time.
- **Generated pages (no LLM):** upper levels (children, where taught), lecture / exercise / reading pages (summary per
  section with its concepts), course pages (lectures with sections, exercises, reading), glossary.

## Lecture statistics (stats)

Feedback for the professor on the lecture **they upload**: computed for uploaded lectures (`documents.source:
"upload"`), from that lecture's slides only, once per lecture. The base wiki keeps the reports it was built with
(`source: "base"` documents are never rated again). Two measures, each 1–5 stars in half steps with a short "why" note:

- **Informativity** (= 1 − redundancy): how much of the slides carries new information; organizational pages
  (logistics, exam info, title page) are excluded.
- **Self-containedness:** how easily the lecture's concepts can be derived from the slides alone (defined, motivated,
  derived, notation, example, standard prerequisites; core concepts count twice).

Page audit ∥ concept audit (each on the whole PDF), then a short text call for the notes. Scores are computed in code
(r ∈ [0, 1] → 1 + 4r, rounded to half stars). Stored in `lecture_stats` and `reports/{course}/{no}.json/.md`. Each
lecture is rated once.

## Base wiki

`base/` is a snapshot of the curated base, in the repo:

| File | Contents |
|---|---|
| `base/mongo/{courses,documents,summaries,wiki_pages,lecture_stats}.json` | MongoDB collections (extended JSON) |
| `base/graph.json` | Neo4j nodes (labels, properties) and relationships |
| `base/reports/` | lecture reports (reports bucket) |
| `base/raw_files.json` | raw bucket key → PDF under `mock-data/` (the PDFs are not in the repo) |
| `base/tree.json` | the concept tree + connections for the API (`tree` command, not read by `base load`) |

- `python -m pipeline base load` wipes the databases (only with `--force` if the wiki already has documents; the
  `runs` cost log is kept) and loads the snapshot, including the PDFs into the raw bucket.
- How it was made: the ML, I2DL and Datenbanksysteme files were run through the pipeline once
  ([timing-test-2026-11-28.md](timing-test-2026-11-28.md)), then curated by hand: Deep Learning moved below Machine
  Learning (it was created as a parallel field because ML and I2DL were processed at the same time), duplicate
  concepts merged ("Random Forest" / "Random Forests"), Linear Algebra and Predicate Calculus placed under a
  Mathematics field, all documents marked `source: "base"`; then the relations agent added the connections between
  concepts. `python -m pipeline base export` writes the current
  databases back to `base/` after such changes.

## eval (no LLM)

Runs automatically as the last step of every uploaded document (`evaluate.document_checks`): its summary checks,
its sections without concepts, its missing pages and the global graph checks (a new upload must not break the single
root). Result in `eval_runs` (`scope: "document"`) and as a `jobs` event (`ok`, or `warning` with the first issues),
shown in the `upload` timeline. `python -m pipeline eval` runs the same for all documents: summary checks (math delimiters, empty sections, page tags and ranges, duplicate headings),
graph checks (one root, no duplicate labels, levels decrease downwards, every section covers a concept) and page
checks (every taught concept and every document has a page). Stored in `eval_runs`.

## Bedrock

- Converse API through LangChain `ChatBedrockConverse`, region `eu-central-1`, model `eu.anthropic.claude-haiku-5-5`
  (the only model our key may use). PDFs are sent inline (≤ 100 pages per request); Claude reads text, formulas and
  figures directly.
- Structured output: JSON schema with closed objects (`additionalProperties: false`).
- Auth: short-term API key in `AWS_BEARER_TOKEN_BEDROCK` (12 h, one region); expiry and region are checked locally
  before any call.
- Retries: botocore retries throttling (adaptive, 8 attempts); dropped connections are retried twice; key errors
  never.
- Latency is dominated by output length (normally ~250 tokens/s). More in [bedrock-notes.md](bedrock-notes.md).

## Reliability

- **Preflight** before LLM work: key present, not expired, right region, model answers.
- **Resume:** every finished step is saved with its fingerprint; a rerun skips it. When the key expires the worker
  keeps ingesting and pauses the LLM work; after updating `.env`, `docker compose up -d worker` continues.
- Every LLM call is logged in `runs` (tokens, latency, status); prompts, answers and keys are never stored.

## Upload: add one lecture to an existing course

`upload` does what the frontend will do later: it takes the files of the three upload sections, checks the course id,
puts them into the queue like any client would and prints the worker's progress. It processes nothing itself.

```bash
docker compose up -d worker
docker compose run --rm pipeline courses
docker compose run --rm pipeline upload "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf" --course ml \
    --exercise sheet_02.pdf --solution sheet_02_solution.pdf --reading bishop_ch2.pdf
docker compose run --rm pipeline upload --course ml --lecture 2.1 --reading paper.pdf   # more material later
```

Measured (2026-11-28, Bedrock slow at the time): ML 2.1 (34 slides) + an exam with solution (16 pages) + a reading
(12 pages) took **194 s** from upload until all three were stored: lecture structure 58 s, stats 59 s (in parallel),
section summaries ~80 s, concepts 43 s, pages 11 s. Exercise and reading finish earlier, in parallel.

The timeline comes from `jobs`: ingest, structure (sections), each section summary, stats, concepts (new concepts,
new upper levels), wiki pages created / updated, eval checks, then where to look (Compass, `reports/`, Neo4j).

## Worth knowing

- **Constraints:** Haiku only; keys last 12 hours.
- **Scores are estimates:** the ratings are feedback; each report names model and prompt version.
- **Base documents are never reprocessed:** the worker skips `source: "base"` documents, so a new prompt version
  doesn't redo the curated base. Re-uploading a base lecture (same id) turns it into an upload.
- **Open for later:** the API contract with the frontend (upload = PUT into the queue with the key layout above,
  progress = `jobs`, content = `wiki_pages` / `summaries` / Neo4j), a check that the Gemini fallback still works.
