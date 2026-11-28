# Concept and pitch: a living knowledge map of TUM

What we build, why, how the data-processing pipeline works (methods), where RAG fits in, and how we pitch it.
Technical details of every stage: [pipeline.md](pipeline.md).

---

## 1. The idea in one sentence

**TUM's knowledge as one living map: written from the professors' own lectures, checked by them, and connected
across all courses and disciplines.**

> Every lecture at TUM teaches its concepts in isolation. We connect them.

---

## 2. Motivation

### Where it comes from

As a bioinformatics student you learn the same idea under different names in different departments. Dynamic
programming shows up in the algorithms course, in sequence alignment (Needleman–Wunsch) and in hidden Markov models
(Viterbi). Linear algebra shows up in maths, in PCA and in neural networks. No course shows these links, because each
course belongs to a different chair. The knowledge is all at TUM, but **nobody can see its overall structure.**

### The problems

| Who | Problem today |
|---|---|
| **Students** | Build their own notes, scripts and mind maps for every course: slow, done alone, and they miss the links between courses. Many lectures have slides but no script. |
| **Interdisciplinary students and researchers** | Can't see where fields touch. Those meeting points are where new research questions come from. |
| **Professors** | Get almost no structured feedback on their materials before the end-of-semester evaluation, which is late and vague. Writing a script for every lecture is a lot of work. |
| **The university** | Has no view of what it teaches as a whole: overlaps between courses, prerequisites no course teaches, notation that differs between courses. |

### Why not just ChatGPT or a student wiki?

- **ChatGPT** answers from its general training, not from *this* lecture. It can hallucinate, and nothing in its
  answers links back to the slide or tells you who is responsible for the content.
- **Student wikis and notes** are scattered, uneven in quality, out of date, and nobody is accountable for them.
- **Our approach:** content comes **only** from uploaded course material, every statement links to the slide page it
  came from, and the **professors review it**. So an LLM error reaches the expert who would notice it.
  **Institutional quality at LLM speed.**

---

## 3. What the product is

1. **A knowledge map (mind map) of all courses.** One concept hierarchy (Science > Computer Science > Machine
   Learning > Deep Learning > …) with typed links *across* branches and courses: *uses*, *extends*,
   *special case of*, *alternative to*, *combines*, *compared with*. Each concept knows where it is taught (course,
   lecture, section, slide).
2. **A knowledge base / wiki for studying.** Lecture scripts (detailed summaries per section with slide links),
   concept pages that merge what every lecture says about a concept, a glossary, course and lecture pages, and
   exercises with official or clearly marked generated solutions.
3. **Feedback for professors.** For every lecture they upload: private ratings for *informativity* (how much of the
   slides is new information) and *self-containedness* (can a student follow the concepts from the slides alone?).
   The report also lists the weakest concepts with page numbers and the prerequisites the slides assume but never
   introduce.

(The learning game that builds on this lives in the other repositories and is not part of this document.)

### Use case

- **Base wiki:** three TUM courses (Maschinelles Lernen, Introduction to Deep Learning, Datenbanksysteme), processed
  once and then curated by hand: **376 concepts, 395 cross-links** between them.
- **Growth:** a professor picks one of their courses and uploads a lecture (slides), optionally an exercise/exam
  (with solution) and additional reading. Within about 3 minutes the lecture appears in the wiki: sections,
  summaries, concepts placed into the existing map, updated concept pages and the slide report.
- **Quality loop:** professors review what the pipeline generated for their course. Every page is versioned
  (`wiki_history`), so changes can be traced and undone.

---

## 4. How it works: the pipeline

```
professor upload ─► queue ─ingest─► (1) Raw DB ─structure─► sections ─summarize─► (2) Summary DB
                                         │                                              │
                                         └──stats──► slide report             concepts ─┘
                                                                                ▼
                                                    (3) Graph DB (concept map) ─► wiki pages ─► eval checks
```

| Stage | What happens | LLM? |
|---|---|---|
| **Ingest** | PDF is stored unchanged (S3-compatible Garage), indexed in MongoDB, assigned to course and lecture | no |
| **Structure** | Lecture title and its main sections (at the level of the agenda, not one section per slide) | yes, 1 call |
| **Summarize** | One detailed Markdown summary per section, in parallel: every definition, formula (LaTeX), algorithm step and figure; each block ends with its slide link | yes, 1 call per section |
| **Concepts** | Places what the document teaches into the existing concept hierarchy, links sections to concepts, extracts glossary terms and the *uses* / *related* links | yes, 1 call per document |
| **Root agent** | If the map has more than one top node, adds the shared upper levels (e.g. "Computer Science") | yes, short call |
| **Wiki pages** | The page writer adds the new material to each affected concept page; course, lecture and glossary pages are generated | yes per concept page / no |
| **Stats** | Page audit and concept audit of the slides → star ratings computed in code | yes, 2 + 1 calls |
| **Eval** | Automatic checks after every upload: math syntax, page ranges, empty sections, single root, no duplicates, every concept has a page | no |

Stack: Python 3.13, LangChain, Amazon Bedrock (Claude Haiku 5.5, `eu-central-1`), MongoDB, Neo4j, Garage (S3),
Docker Compose. A worker polls the queue every 2 s and runs each document through all stages.

---

## 5. Methods we use

### Do we use RAG? No, deliberately not so far.

RAG (retrieval-augmented generation) cuts documents into chunks, embeds them as vectors and retrieves only the most
similar chunks for each prompt. **This pipeline has no embeddings, no vector database and no retrieval step.** At our
scale, other methods are simpler and more reliable:

| Method | Where | Why instead of RAG |
|---|---|---|
| **Long context, multimodal PDF reading** | structure, summarize, stats | Claude reads the PDF pages directly: text, formulas, figures, diagrams. No OCR and no chunking that splits a derivation in the middle. Each section is cut out with pypdf by page range and summarized whole. |
| **Whole graph in context** | concept agent, root agent, relations agent | The agent sees the *entire* current concept graph (id, label, level, parent) plus the glossary. It can then decide globally whether a concept already exists under another name and where it belongs. With 376 concepts this fits easily in the context, and it's more precise than top-k retrieval. |
| **Agent pipeline as a DAG** | `flow.py` | Instead of one big prompt: specialized agents (structure, summarizer, concept, root, page writer, auditor), each with a narrow task and its own prompt, run per document in a dependency graph and in parallel where possible. |
| **Structured output** | all agents | JSON schemas with closed objects (Pydantic, `extra="forbid"`). The code validates and processes the answers. The model never writes to the databases directly. |
| **Grounding and provenance** | summarize, structure, wiki | Every summary block carries page tags. The code turns them into slide links (`ml/lecture/2.1_kNN.pdf#page=10`). Section starts are snapped to real slide titles extracted from the PDF, so model drift is corrected. Generated solutions are labelled. |
| **Incremental knowledge graph** | concepts | The map grows on the fly with every upload; nothing is seeded from outside. Lectures of the same course run in order (lecture 3 sees what lecture 2 created). Duplicates are merged by normalized label, parent cycles are cut. |
| **Additive merge instead of rewrite** | page writer | The agent returns only *what is new* for a concept page. The code merges it in, so content from other lectures is never overwritten or lost. Every version is kept. |
| **LLM as auditor, scores in code** | lecture stats | The model classifies pages and checks criteria per concept (defined, motivated, derived, notation, example). The star rating comes from a fixed formula (r ∈ [0,1] → 1 + 4r), so it is reproducible and explainable. |
| **Deterministic checks** | eval | Rule-based tests (no LLM) after every upload as a quality gate. |
| **Fingerprints / resume** | all stages | Each step is saved with a hash of PDF, pages, prompt version and model. A rerun skips finished work, and changing a prompt version reprocesses only what it affects. |
| **Human in the loop** | curation, professor review | The base was curated by hand (hierarchy, duplicates); professors check their course content. |

**In short:** we use **long-context LLM agents over a knowledge graph** ("graph-in-context") instead of classic
vector RAG. The knowledge graph *is* the structured memory the agents read from and write to.

### Where RAG would help (next steps)

The whole-graph approach stops working once the map covers all of TUM (tens of thousands of concepts no longer fit in
one prompt). RAG and **GraphRAG** become useful at that point, and also for new features:

1. **Scalable concept placement (most important).** Instead of the whole graph, the concept agent gets a
   *retrieved subgraph*: embed the new document's section summaries, find the most similar existing concepts
   (label + definition as embeddings), and add their parents, children and neighbours in the graph. The agent then
   decides as before, on a few hundred relevant concepts instead of all of them.
   Neo4j has a native **vector index**, so concept embeddings can live directly on the `Concept` nodes.
2. **Entity resolution / deduplication.** Embedding similarity finds candidates for "same concept, different
   name": "Random Forest" vs. "Random Forests", and **across languages** (Datenbanksysteme is taught in German, ML
   material is partly German). An agent confirms the merge or rejects it.
3. **Finding cross-disciplinary links (the research angle).** Find pairs of concepts that are close in embedding
   space but *far apart in the hierarchy* (e.g. Viterbi in bioinformatics ↔ dynamic programming in algorithms). The
   relations agent checks them against the material and adds *uses* / *related* links. This can also suggest
   **research questions**: "Method A from field X solves problem B in field Y. Has anyone tried it on C?"
4. **Q&A for students ("ask the wiki").** Questions are answered only from the wiki: retrieve summary blocks and
   concept pages (vector search), expand along the graph (prerequisites via `USES`, related concepts), and every
   answer cites its sources with slide links. Here RAG is the obvious method, since we already have chunks with
   provenance (summary blocks with page ranges).
5. **Context for the page writer.** When updating a concept page, also retrieve related concept pages, so the text
   stays consistent with them (notation, cross-references).
6. **Fact checking against sources.** Every sentence of a summary can be compared with the retrieved source page
   (claim verification), as an extra hallucination check before the professor's review.

Constraint: our Bedrock key currently allows only Claude Haiku (no embedding model). Options: a local open-source
embedding model (e.g. multilingual-e5, important for German content) in the pipeline container, or an embedding model
on Bedrock once the key allows it.

---

## 6. Value for each side

| Who | Gets | Pitch line |
|---|---|---|
| **Student** | Lecture scripts, a connected wiki, visible prerequisites ("what do I need for backprop?"), exercises with solutions | "Study the map, not 40 separate PDFs." |
| **Interdisciplinary student / researcher** | Links across courses and departments, starting points for research questions | "See where your fields meet." |
| **Professor** | Scripts for their lecture with almost no extra work; private slide feedback before students struggle | "A pre-flight check for your lecture." |
| **TUM** | A view of what it teaches as a whole: overlaps, gaps, missing prerequisites between curricula | "A map of what TUM actually knows." |

---

## 7. Pitch

### Structure (about 5 minutes)

1. **Hook (personal):** the bioinformatics story. Same idea, three departments, nobody connects them.
2. **Problem:** students build everything themselves, professors lack feedback, the university has no overview.
3. **Solution:** a living knowledge map from the professors' own material, checked by professors.
4. **Live demo:**
   1. show the map, zoom from "Science" to a single concept;
   2. open a concept page: content from several lectures, every paragraph with a slide link;
   3. **upload one lecture live** and watch the timeline as new concepts land in the existing map and link to
      other courses;
   4. show the professor's report ("page 17: topic models, one line, no example").
5. **Why trust it:** grounded only in course material, slide links, professor review, automatic checks.
6. **Vision:** every department, every lecture. The map gets more complete for everyone with each upload.

### Closing line

*"Today it's three courses and 376 concepts. Every lecture a TUM professor uploads makes the map more complete for
every student. The links between departments are where the next research questions come from."*

### Likely jury questions

| Question | Answer |
|---|---|
| *What if the LLM hallucinates?* | Content comes only from the uploaded material, every statement links to its slide, automatic checks run after every upload, and the professor reviews it. Generated solutions are labelled. |
| *Why would professors take part?* | They get scripts with almost no extra work, students ask fewer repeat questions, and they get private feedback. Uploading takes 30 seconds: pick a course, drop in the PDFs. |
| *Isn't the slide rating judging professors?* | It's private, optional feedback for the professor ("estimates for feedback, not grades"), never a public ranking. |
| *Data protection and copyright?* | Material stays in TUM's own infrastructure; LLM calls go to Bedrock in the EU (Frankfurt); prompts and answers are not stored. |
| *Does it scale?* | Each upload is added to the existing map; nothing is rebuilt. Cost grows linearly with the number of uploads (~3 min per lecture). For TUM-wide scale: retrieval-based concept placement (section 5). |
| *Why not RAG?* | At our scale the whole graph fits in the context, which is more precise than retrieval. RAG/GraphRAG is planned for scale-up, deduplication, link discovery and student Q&A. |

### Gaps to close before the pitch

1. **The cross-discipline story isn't in the demo data yet.** ML, I2DL and DBS are all computer science (plus some
   maths). For the bioinformatics argument we need at least one life-science or statistics course, so the map shows
   a real link between departments. A single bio↔CS link on screen is more convincing than any slide.
2. **Professor review is a process, not a feature yet.** This repo provides provenance and versioning; the review
   interface still needs to be built (frontend).
3. **Keep the slide reports private** in the frontend; students only see content.

---

## 8. Current state in numbers

| | |
|---|---|
| Courses in the base | 3 (ML, I2DL, Datenbanksysteme) |
| Concepts | 376, one hierarchy with a single root |
| Cross-links between concepts | 395 (*uses*, *extends*, *special case of*, *alternative to*, *combines*, *compared with*) |
| Time per upload | ~3 min (34 slides + exam + reading: 194 s, measured 2026-11-28) |
| Model | Claude Haiku 5.5 on Amazon Bedrock (EU) |
