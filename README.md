# data-processing

Data processing pipeline for our lecture wiki. Raw course material is processed into three databases.

**Overview of the whole pipeline (stages, databases, Bedrock, reliability): [docs/pipeline.md](docs/pipeline.md).**

## Input

Users upload PDFs into the Garage bucket **`queue`**, one folder per course with a subfolder per kind:

```
queue/
  ml/                         (wiki course id, or the course name, e.g. "Maschinelles Lernen (TUM)")
    lecture/2.1_kNN.pdf       lectures are matched to the wiki by file name (sections, number)
    exercise/sheet_03.pdf     solutions are paired by name (…_solution.pdf), also when uploaded later
    reading/bishop.pdf
```

The worker ingests a file at its next poll (every 2 s) once it is completely uploaded, copies
it to the **`raw`** bucket under the same key (the done mirror), indexes it in MongoDB and removes it from the queue.
Files outside this layout stay in the queue and are reported in the log.

The three kinds:

| Kind | Contents | Sections |
|------|----------|----------|
| `lecture` | lecture slides | from the wiki's `lectures.txt` (`§` lines) |
| `exercise` (optional) | exercise sheets, old / mock exams; solution files are paired with their problem file automatically. Problems without an official solution get a step-by-step solution from the LLM, marked **Generated solution (not official)** (counted in `summaries.generated_solutions`) | whole sheet / exam |
| `reading` (optional) | scripts, student notes, books (e.g. Bishop, Jurafsky & Martin) | PDF outline (chapters, ≤ 40 pages); front/back matter skipped |

Courses, lecture sections and the concept tree come from the wiki repo ([ML-resources](../ML-resources) `content/`).

## Pipeline

| # | Database | Contents |
|---|----------|----------|
| 1 | **Raw DB** ([Garage](https://garagehq.deuxfleurs.fr/), S3) | Original PDFs from the `queue` bucket, stored unchanged in the `raw` bucket under the same key `{course}/{kind}/…`; index with kind, hashes, page counts and sections in MongoDB `documents` |
| 2 | **Summary DB** (MongoDB `summaries`) | Detailed Markdown summary per document section, generated with LangChain. Technical details and scientific accuracy come first; the summaries condense the material but don't simplify it. Structured like the wiki's Lectures view: `##` per wiki section, `###` per topic (using the wiki's own topic names where they fit), and every `###` block ends with its own slide link like `[ML 2.1, S. 10–11](<…/2.1_kNN.pdf#page=10>)`. Each call only gets the section's pages. |
| 3 | **Graph DB** (Neo4j) | The wiki's concept tree (`tree.txt`) plus `Course → Document (:Lecture / :Exercise / :Reading) → Section`, and `Section -COVERS-> Concept` edges from LangChain (`source: "llm"`) and from the wiki's own slide links (`source: "wiki"`). A second LLM step adds glossary terms in the wiki's format (`Term -DEFINED_IN-> Section`, matched to the wiki glossary), `uses` relations like the wiki's concept matrix, and new concepts as `ProposedConcept` for review. |

Both LangChain steps use **Amazon Bedrock** (Converse API, `eu-central-1`, default model `eu.anthropic.claude-haiku-5-5`, the only one our key may use; see [docs/bedrock-notes.md](docs/bedrock-notes.md)). Claude reads the PDFs directly, including formulas and figures, so no text extraction is needed. Gemini is an optional fallback (`LLM_PROVIDER=gemini`, `uv sync --extra gemini`).

```
queue ──ingest──► (1) Raw DB ──summarize──► (2) Summary DB ──conceptualize──► (3) Graph DB
bucket            raw bucket + index        MongoDB (.md per section)          Neo4j (wiki concept ids)
                              └──stats──► reports bucket + MongoDB lecture_stats
```

## Example

A machine learning lecture PDF is stored in the Raw DB (1), summarized with LangChain into `.md` files in the Summary DB (2), and then conceptualized with LangChain into the Graph DB (3). The graph follows the wiki's structure (`ML-resources/content/tree.txt`):

```
Machine Learning
├── Classical Methods
│   ├── k-Nearest Neighbors
│   ├── Decision Tree
│   │   └── Ensemble Methods ── Random Forest, Boosting
│   ├── Linear Regression ── Basis Function Regression, Ridge & Lasso, Bayesian Linear Regression
│   ├── Linear Classifiers
│   │   ├── Perceptron
│   │   ├── Logistic Regression ── Softmax Regression
│   │   ├── Linear Discriminant Analysis
│   │   ├── Naive Bayes
│   │   └── Support Vector Machine ── Kernel SVM
│   ├── Probabilistic Sequence Models ── n-gram Language Model, Hidden Markov Model
│   ├── Clustering ── k-Means, Gaussian Mixture Model
│   └── Dimensionality Reduction ── PCA, Matrix Factorization, t-SNE & UMAP
├── Neural Networks
│   ├── Multi-Layer Perceptron
│   ├── Word Embeddings
│   ├── Convolutional Neural Network
│   │   ├── Classic CNN Architectures
│   │   ├── ResNet & DenseNet
│   │   └── Fully Convolutional Network ── U-Net
│   ├── Recurrent Neural Network ── LSTM & GRU, Seq2Seq
│   ├── State Space Model ── Mamba
│   ├── Graph Neural Network ── GCN, Graph Attention Network
│   ├── Transformer
│   │   ├── Encoder-only ── BERT, ESM & ProtBERT
│   │   ├── Decoder-only (LLMs) ── GPT, Llama, Claude
│   │   ├── Encoder–Decoder ── T5 ── ProtT5
│   │   └── Vision Transformer
│   ├── Contrastive Learning
│   └── Generative Models
│       ├── Autoencoder ── Variational Autoencoder, Masked Autoencoder
│       ├── Generative Adversarial Network
│       └── Diffusion Model
└── Reinforcement Learning
    ├── Q-Learning
    ├── Policy Gradient
    └── Deep Reinforcement Learning ── DQN, PPO

Concepts (shared across models)
├── Learning Paradigms ── Supervised, Unsupervised, Self-supervised, Semi-supervised
├── Math & Inference ── Math Foundations, Probability Distributions, Probabilistic Inference,
│                       Decision Boundaries, Glossary & Notation
├── Optimization ── Convex Optimization, Gradient Descent & Optimizers, Backpropagation
├── Loss Functions ── Squared & Absolute Error, Cross-Entropy, Hinge Loss, KL Divergence & ELBO,
│                     Adversarial Loss, Contrastive Loss
├── Building Blocks ── Activation Functions, Normalization, Residual Connections, Attention,
│                      Tokenization & Embeddings
├── Training & Generalization ── Weight Initialization, Regularization, Bias–Variance & Overfitting,
│                                Data Splits & Evaluation, Training in Practice, Transfer Learning & Fine-Tuning
├── Working with LLMs ── Decoding & Sampling, Parameter-Efficient Fine-Tuning,
│                        Instruction & Preference Tuning, Retrieval-Augmented Generation, LLM Agents
├── Trustworthy ML ── Explainability, Uncertainty, Adversarial Examples, Fairness & Bias,
│                     Privacy & Federated Learning
└── Other ── Case Studies
```

Models are also tagged by task (classification, regression, segmentation, ...) and by data type (tabular, images, text, ...), and related models are linked across branches (e.g. PCA → Autoencoder).

## Repository layout

```
├── docker-compose.yml     # Garage, MongoDB, Neo4j and the pipeline container
├── Dockerfile             # pipeline image (Python 3.13 + uv)
├── sources.toml           # which PDFs per course are exercises / reading
├── docker/garage/         # garage.toml and one-time init script (layout, key, bucket)
├── pipeline/              # python -m pipeline [watch|ingest|summarize|stats|seed|conceptualize|concepts|all|eval|enqueue]
│   ├── catalog.py         # wiki content + sources.toml -> documents and sections
│   ├── raw.py             # (1) PDFs -> Garage + documents index
│   ├── summarize.py       # (2) Raw DB -> Bedrock (LangChain) -> MongoDB
│   ├── graph_seed.py      # (3) wiki taxonomy + document/section skeleton -> Neo4j (no LLM)
│   ├── conceptualize.py   # (3) summaries -> Bedrock (LangChain) -> COVERS edges in Neo4j
│   ├── concepts.py        # (3) glossary terms, uses relations, new concepts -> Neo4j
│   ├── llm/               # provider interface: bedrock.py (default), gemini.py (fallback)
│   ├── lecture_stats.py   # per-lecture informativity + self-containedness report
│   ├── evaluate.py        # eval: concept F1 vs wiki, summary checks, LLM judge
│   ├── preflight.py       # key / region / expiry / model check before LLM stages
│   ├── runs.py            # per-call log (MongoDB `runs`): tokens, latency, status
│   └── config.py          # settings with defaults
├── scripts/bedrock_spike.py  # Bedrock checks (key info, model access, PDF, caching)
├── docs/pipeline.md       # how the pipeline works (overview)
├── docs/bedrock-notes.md  # what we verified about Bedrock
├── tests/                 # uv run pytest
└── mock-data/             # local sample course material (gitignored)
```

## Running

Requirements: Docker, [uv](https://docs.astral.sh/uv/), the wiki repo checked out next to this one (`../ML-resources`), and a Bedrock API key.

```bash
cp .env.example .env                 # fill in secrets, incl. AWS_BEARER_TOKEN_BEDROCK
docker compose up -d garage mongo neo4j
./docker/garage/init.sh              # once: node layout, S3 key, buckets queue / raw / reports
docker compose up -d worker          # polls the queue every 2 s and processes new documents (all stages in parallel)
docker compose logs -f worker
```

Live demo (one lecture, ~50 s from upload to all results, see [docs/pipeline.md](docs/pipeline.md#demo)):
`docker compose run --rm pipeline demo "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf"`.

Upload into the `queue` bucket with any S3 client (endpoint `http://localhost:3900`, path-style, region `garage`,
keys from `.env`). For development, `docker compose run --rm pipeline enqueue --only ml/2.1` uploads files from
`mock-data/` the way a user would.

One-off commands instead of the worker (`docker compose run --rm pipeline <command> [options]`):
`all` (ingest + all stages once), `ingest`, `summarize`, `stats`, `seed`, `conceptualize`, `concepts`, `eval`; add
`--dry-run` to see the queue, the pending work and a token / time estimate. They work on what is in the Raw DB index.

| Option | |
|---|---|
| `--courses ml,i2dl` | courses (default `ml,i2dl`, setting `COURSES`; `all` for every course; the worker processes all) |
| `--kinds lecture,exercise,reading` | input kinds (default `lecture,exercise`; `reading` is opt-in, books have 600–1000 pages) |
| `--only ml/2.1`, `--only ml/exercise` | single documents or id prefixes |
| `--limit N`, `--force`, `--concurrency N` | first N documents, redo finished sections, parallel documents (default 2) |
| `--dry-run` | pending sections, token and time estimate; no writes, no LLM calls |
| `--allow-partial` | start even if the key would expire before the run ends |

### Lecture statistics

The `stats` stage (part of `all`) writes a small report per lecture for the lecturer, based on the lecture slides only:

| Measure | What it shows |
|---|---|
| **Informativity** (= 100 − redundancy) | How much of the slides carries new information. Every page is rated (content / example / recap / structure / organizational and none … much new information); organizational pages (logistics, exam info, title page) and the wiki's skip-pages are excluded. |
| **Self-containedness** | How easily the lecture's concepts can be derived from the slides alone: per concept whether it is defined, motivated, derived completely, its notation introduced, illustrated by an example, and followable with standard prerequisites. Core concepts count twice. |

Both are shown as **1–5 stars (half stars possible)**, computed in code from the model's per-page / per-concept
ratings: raw value r ∈ [0, 1] → 1 + 4r, rounded to the nearest half star (r is kept as `raw` in the JSON).
Concepts in the report get stars the same way. Each measure also has a `note`
(`informativity.note`, `self_containedness.note`): a short explanation of why the score is what it is, written by the
LLM from the scores and the ratings behind them. The report lists the pages without
new information, the hardest-to-follow concepts with a one-sentence gap and the knowledge the slides assume.
Stored in MongoDB `lecture_stats` and as files in the Garage `reports` bucket: `{course}/{lecture}.md` (readable) and `.json` (all
ratings). Model and prompt version are part of the report; the numbers are estimates meant as feedback.

`docker compose run --rm pipeline eval --only ml/2.1 [--judge]` compares the results with the wiki: concept
precision / recall / F1 against the wiki's slide links, deterministic summary checks (math delimiters, empty sections,
page ranges) and, with `--judge`, an LLM check of each summary against the wiki key points for the same pages.
Results go to MongoDB `eval_runs`.

### 12-hour Bedrock keys

Bedrock short-term API keys are valid for 12 h and only in the region they were generated in (`eu-central-1`).
Before an LLM stage the pipeline checks the key (expiry and region are read from the key itself, then one tiny call
per model) and refuses to start if the run would outlast the key (override with `--allow-partial`).
Every finished section is saved immediately, so when a key expires mid-run the pipeline stops with

    Bedrock API key expired: generate a new one in the console (eu-central-1), put it in .env, rerun the same command

and the rerun continues where it stopped, without repeating finished sections. No rebuild is needed: `.env` is read at
every `docker compose run`. The worker keeps ingesting with an expired key and pauses only the LLM stages; after
updating `.env`, `docker compose up -d worker` restarts it with the new key and it continues. The key is never baked into the image, logged or stored in MongoDB.

### Settings

`.env` holds secrets only. Settings have defaults in `pipeline/config.py` (`LLM_PROVIDER`, `BEDROCK_MODEL_ID`,
`BEDROCK_MODEL_ID_SUMMARIZE` / `_CONCEPTUALIZE`, `BEDROCK_EFFORT`, `COURSES`, `KINDS`, `S3_BUCKET`, ...) or in
`docker-compose.yml` (endpoints, `AWS_REGION`, `WIKI_DIR`). To override one locally, add it to `.env`.

- Neo4j browser: http://localhost:7474 (user `neo4j`, password from `.env`)
- MongoDB: `mongodb://localhost:27017`, database `wiki`, collections `documents`, `summaries`, `lecture_stats`, `runs`, `eval_runs`
- Garage S3: `http://localhost:3900`, bucket `raw`

`mock-data/` holds local sample course material for development. It is gitignored and not committed.
