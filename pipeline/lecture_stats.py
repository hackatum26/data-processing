"""Lecture statistics for the lecturer (python -m pipeline stats; part of `all`). Lecture slides only.

Two measures per lecture, each shown as 1-5 stars (half stars possible), aggregated in code from per-page / per-concept ratings by the LLM:

1. Informativity (= 1 - redundancy). Every page is rated: category (organizational / structure / content / example /
   recap) and how much new information it adds (none / little / some / much = 0, 1/3, 2/3, 1).
   Organizational pages (course logistics, exam info, contact, title page) are excluded.
       informativity = mean(new information) over the remaining pages,  redundancy = 1 - informativity
   Pages whose extracted text is contained in the next page (incremental builds) or repeats an earlier page are passed
   to the model as hints and reported separately; the model decides with the rendered page (figures can still differ).

2. Self-containedness ("how easy are the concepts derivable from the slides alone"). For every concept the lecture
   teaches: defined? motivated? derivation complete? notation defined? example? followable with only these slides plus
   standard prerequisites (calculus, linear algebra, probability)? Each answer maps to 1 / 0.5 / 0 (not applicable is
   left out); concept score = mean, lecture score = mean over concepts with core concepts weighted twice.

Stars: raw value r in [0, 1] -> 1 + 4 r, rounded to the nearest half star (r is kept as `raw` in the JSON).

Each measure gets a short `note` written by the LLM from the scores and ratings (why the score is what it is).
Stored in MongoDB `lecture_stats` and as small files in the Garage `reports` bucket: {course}/{lecture}.json and .md.
Ratings are model estimates (model and prompt version are part of the file); they are meant as feedback, not grades.
"""

import hashlib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from enum import Enum
from functools import cache
from io import BytesIO

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict
from pymongo import MongoClient
from pypdf import PdfReader

from . import catalog, config, llm, raw, work

logging.getLogger("pypdf").setLevel(logging.ERROR)

PROMPT_VERSION = "2026-11-29.1"
MAX_TOKENS = 16000  # page list (~25 tokens/page) + concepts (~2.5k) + Haiku's reasoning

SYSTEM = """You review the slides of one university lecture for its lecturer. Judge only what is on the slides
(text, formulas, figures); do not assume a spoken explanation. Be fair and concrete. Page numbers are PDF pages."""

PAGES_TASK = """Rate every page of this PDF, page 1 to {pages}, exactly one entry per page.
category:
- organizational: course logistics, dates, exam / homework info, contact, literature lists, title page, acknowledgements
- structure: lecture outline / agenda, section divider, "questions?" page
- content: new definitions, formulas, algorithms, results, explanations
- example: worked example, illustration or demo of material on the slides
- recap: summary or repetition of earlier material
new_information: how much the page adds that no earlier page of this lecture already shows
(none / little / some / much). An incremental build page whose content is fully repeated on the next page adds none;
a page whose figure shows a new case adds information even if its text is the same.
note: max 10 words, only for organizational / structure / recap pages or new_information none, else empty.
{hints}"""

CONCEPTS_TASK = """List the concepts this lecture teaches (not ones it only mentions), at most 25, in slide order.
For each:
- role: core (a main topic of the lecture) or supporting
- defined: is it defined on the slides? (yes / partly / no)
- motivated: is there an intuition or motivation for it? (yes / partly / no)
- derivation: are derivations / proofs / algorithm steps complete on the slides? (complete / steps_missing /
  result_only / not_applicable)
- notation: are all symbols used for it introduced? (defined / partly / undefined / not_applicable)
- example: is there a concrete example or figure for it? (yes / no)
- self_contained: can a student follow it with only these slides plus standard prerequisites (calculus, linear
  algebra, probability)? (yes / partly / no)
- missing_prerequisites: knowledge the slides assume but do not provide (beyond standard prerequisites), short names
- gap: one sentence on what a student would miss, empty if nothing"""


NOTES_TASK = """Below are the computed star ratings (1-5, half stars possible) of one lecture and the ratings they
were computed from.
Write one short note per measure (2-3 sentences, max 60 words) for the lecturer that explains why the score is what it
is: name the main reasons (page types, criteria, concepts) with at most 5 example page numbers. Do not restate the
star rating and do not use percentages. State facts from the data only, with counts where useful (e.g. "2 of 3 derivations are result only"); do not
recompute or contradict the scores, and do not give general advice. Only the ratings below enter the scores.
Write plain, fluent sentences. Example of the style:
"Most counted pages introduce new material (18 of 30 add much). The score is lowered by 6 section-divider and outline
pages and by incremental builds such as pages 12-14, which repeat the previous slide with one more bullet."

How the ratings are computed (raw value r in [0, 1], stars = 1 + 4 r rounded to half stars):
- informativity = mean new information over all pages except organizational ones (none 0, little 1/3, some 2/3, much 1)
- self_containedness = mean over concepts (core concepts count twice) of the criteria defined, motivated, derivation,
  notation, example, self_contained (yes / complete / defined = 1, partly / steps_missing = 0.5, else 0;
  not_applicable left out)

{data}"""


class ScoreNotes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    informativity: str
    self_containedness: str


class Category(str, Enum):
    organizational = "organizational"
    structure = "structure"
    content = "content"
    example = "example"
    recap = "recap"


class Amount(str, Enum):
    none = "none"
    little = "little"
    some = "some"
    much = "much"


class Page(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page: int
    category: Category
    new_information: Amount
    note: str


class PageAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pages: list[Page]


class YesPartlyNo(str, Enum):
    yes = "yes"
    partly = "partly"
    no = "no"


class Derivation(str, Enum):
    complete = "complete"
    steps_missing = "steps_missing"
    result_only = "result_only"
    not_applicable = "not_applicable"


class Notation(str, Enum):
    defined = "defined"
    partly = "partly"
    undefined = "undefined"
    not_applicable = "not_applicable"


class Role(str, Enum):
    core = "core"
    supporting = "supporting"


class YesNo(str, Enum):
    yes = "yes"
    no = "no"


class Concept(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    first_page: int
    last_page: int
    role: Role
    defined: YesPartlyNo
    motivated: YesPartlyNo
    derivation: Derivation
    notation: Notation
    example: YesNo
    self_contained: YesPartlyNo
    missing_prerequisites: list[str]
    gap: str


class ConceptAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concepts: list[Concept]




NEW_INFO = {"none": 0.0, "little": 1 / 3, "some": 2 / 3, "much": 1.0}
SCORES = {
    "defined": {"yes": 1, "partly": 0.5, "no": 0},
    "motivated": {"yes": 1, "partly": 0.5, "no": 0},
    "derivation": {"complete": 1, "steps_missing": 0.5, "result_only": 0, "not_applicable": None},
    "notation": {"defined": 1, "partly": 0.5, "undefined": 0, "not_applicable": None},
    "example": {"yes": 1, "no": 0},
    "self_contained": {"yes": 1, "partly": 0.5, "no": 0},
}


@cache
def collection():
    return MongoClient(config.MONGO_URI)[config.MONGO_DB]["lecture_stats"]


def eligible(docs: list[catalog.Document]) -> list[catalog.Document]:
    """Lecture slides only (student notes, scripts and books are uploaded as reading)."""
    return [d for d in docs if d.kind == "lecture"]


def fingerprint(doc: dict, model: str) -> str:
    return hashlib.sha1(f"{doc['content_sha256']}|{PROMPT_VERSION}|{model}".encode()).hexdigest()


def plan(docs: list[catalog.Document], force: bool = False) -> list[dict]:
    """Uploaded lectures without a current report. The base material (mock-data) gets no statistics: they are feedback
    for the professor on the lecture they upload."""
    model = llm.provider().model_id("judge")
    done = {d["_id"]: d.get("fingerprint") for d in collection().find({}, {"fingerprint": 1})}
    return [doc for doc in raw.indexed(eligible(docs)) if doc.get("source") != "base"
            and (force or done.get(doc["_id"]) != fingerprint(doc, model))]


# ---------- deterministic text signals ----------

def text_signals(data: bytes) -> dict[str, list[int]]:
    tokens = [set(re.findall(r"\w{2,}", (p.extract_text() or "").lower())) for p in PdfReader(BytesIO(data)).pages]
    builds = [i + 1 for i, (a, b) in enumerate(zip(tokens, tokens[1:]))
              if len(a) >= 5 and len(b) > len(a) and len(a & b) / len(a) >= 0.9]
    repeats = [i + 1 for i, a in enumerate(tokens)
               if len(a) >= 5 and any(len(a & b) / len(a | b) >= 0.95 for b in tokens[:i])]
    return {"incremental_build_pages": builds, "text_repeat_pages": repeats}


# ---------- aggregation (pure, tested) ----------

def informativity(pages: list[dict], n_pages: int, skip: set[int]) -> dict:
    by_page = {p["page"]: p for p in pages if 1 <= p["page"] <= n_pages}
    counted, excluded, unrated, categories = [], [], [], {c.value: 0 for c in Category}
    for no in range(1, n_pages + 1):
        p = by_page.get(no)
        if no in skip:
            excluded.append(no)
            continue
        if p is None:
            unrated.append(no)
            continue
        categories[p["category"]] += 1
        if p["category"] == "organizational":
            excluded.append(no)
            continue
        counted.append((no, NEW_INFO[p["new_information"]], p))
    if not counted:
        return {"stars": None, "raw": None, "pages_counted": 0}
    info = sum(v for _, v, _ in counted) / len(counted)
    low = [{"page": no, "category": p["category"], "note": p["note"]} for no, v, p in counted if v == 0]
    return {
        "stars": stars(info), "raw": round(info, 3),
        "pages_total": n_pages, "pages_counted": len(counted), "pages_excluded_organizational": len(excluded),
        "pages_unrated": unrated, "pages_by_category": categories, "pages_without_new_information": low,
    }


def concept_score(c: dict) -> float | None:
    values = [SCORES[k][c[k]] for k in SCORES if SCORES[k][c[k]] is not None]
    return sum(values) / len(values) if values else None


def self_containedness(concepts: list[dict]) -> dict:
    scored = [(c, concept_score(c)) for c in concepts]
    scored = [(c, s) for c, s in scored if s is not None]
    if not scored:
        return {"stars": None, "raw": None, "concepts": []}
    weights = [2 if c["role"] == "core" else 1 for c, _ in scored]
    total = sum(w * s for w, (_, s) in zip(weights, scored)) / sum(weights)
    prereqs: dict[str, int] = {}
    for c, _ in scored:
        for p in c["missing_prerequisites"]:
            prereqs[p.strip()] = prereqs.get(p.strip(), 0) + 1
    rows = [{**c, "stars": stars(s), "raw": round(s, 3)} for c, s in scored]
    weakest = sorted((r for r in rows if r["gap"]), key=lambda r: r["raw"])[:5]
    return {
        "stars": stars(total), "raw": round(total, 3),
        "concepts": rows,
        "weakest": weakest,
        "assumed_prerequisites": sorted(prereqs, key=lambda k: -prereqs[k]),
        "criteria": criteria_counts([c for c, _ in scored]),
    }


# ---------- stars ----------

def stars(raw: float) -> float:
    """[0, 1] -> 1..5 in half-star steps."""
    return round((1 + 4 * min(1.0, max(0.0, raw))) * 2) / 2


def star_text(value: float | None) -> str:
    if value is None:
        return "–"
    full, half = int(value), value % 1 == 0.5
    return "★" * full + ("½" if half else "") + "☆" * (5 - full - half) + f" ({value:g}/5)"


# ---------- report ----------

def _pages(c: dict) -> str:
    return str(c["first_page"]) if c["first_page"] == c["last_page"] else f"{c['first_page']}–{c['last_page']}"


def markdown(stats: dict) -> str:
    inf, sc = stats["informativity"], stats["self_containedness"]
    lines = [f"# Lecture statistics: {stats['label']} {stats['title']}", "",
             f"Slides: {stats['pdf_path']} ({inf.get('pages_total')} pages). Rated by {stats['model']} "
             f"(prompt {stats['prompt_version']}), {stats['computed_at'][:10]}. Estimates for feedback, not grades.", "",
             "| Measure | Rating | Why |", "|---|---|---|",
             f"| Informativity (1 − redundancy) | {star_text(inf.get('stars'))} | {inf.get('note', '')} |",
             f"| Self-containedness (concepts derivable from the slides alone) | {star_text(sc.get('stars'))} | "
             f"{sc.get('note', '')} |", ""]
    if inf.get("stars") is not None:
        cats = ", ".join(f"{k} {v}" for k, v in inf["pages_by_category"].items() if v)
        lines += ["## Informativity", "",
                  f"{inf['pages_counted']} pages counted, {inf['pages_excluded_organizational']} organizational pages "
                  f"excluded. Pages by category: {cats}.", ""]
        if inf["pages_without_new_information"]:
            lines.append("Pages without new information: " + "; ".join(
                f"p. {p['page']} ({p['category']}{': ' + p['note'] if p['note'] else ''})"
                for p in inf["pages_without_new_information"][:15]))
            lines.append("")
        sig = stats["text_signals"]
        if sig["incremental_build_pages"] or sig["text_repeat_pages"]:
            lines += [f"Text signals: incremental builds on pages {sig['incremental_build_pages'] or '–'}, "
                      f"repeated page text on {sig['text_repeat_pages'] or '–'}.", ""]
    if sc.get("stars") is not None:
        crit = sc["criteria"]

        def met(k: str) -> str:
            return f"{crit[k]['fully_met']} of {crit[k]['applicable']}"

        lines += ["## Self-containedness", "",
                  f"{len(sc['concepts'])} concepts. Fully met: defined {met('defined')}, motivated "
                  f"{met('motivated')}, derivation complete {met('derivation')}, notation defined "
                  f"{met('notation')}, example {met('example')}, followable from the slides "
                  f"{met('self_contained')}.", ""]
        if sc["weakest"]:
            lines += ["Concepts that are hardest to follow from the slides alone:", ""]
            lines += [f"- **{c['name']}** (p. {_pages(c)}, {star_text(c['stars'])}): {c['gap']}"
                      for c in sc["weakest"]]
            lines.append("")
        if sc["assumed_prerequisites"]:
            lines += ["Assumed but not provided: " + ", ".join(sc["assumed_prerequisites"][:10]), ""]
    return "\n".join(lines)


# ---------- run ----------

def _worker(cat: catalog.Catalog):
    p = llm.provider()
    model = p.model_id("judge")

    def work_one(doc: dict, stop) -> None:
        course = cat.courses[doc["course"]]
        label = f"{course.label} {doc['no']}"
        data = raw.get(doc["raw_key"])
        signals = text_signals(data)
        hints = ""
        if signals["incremental_build_pages"] or signals["text_repeat_pages"]:
            hints = (f"Hint from the extracted text (check visually): pages {signals['incremental_build_pages']} look "
                     f"like incremental builds of the next page; pages {signals['text_repeat_pages']} repeat the text "
                     "of an earlier page.")
        if stop.is_set():
            return
        # two calls in parallel, each on the whole lecture (redundancy and derivability need all slides):
        # wall time = the longer of the two instead of their sum; costs the PDF's input tokens twice
        audits = (("pages", PageAudit, PAGES_TASK.format(pages=doc["pages"], hints=hints)),
                  ("concepts", ConceptAudit, CONCEPTS_TASK))

        def audit(key: str, schema: type, task: str):
            with p.pdf_parts(data, label) as blocks:
                res, _ = llm.call_structured(
                    "stats", f"{doc['_id']}:{key}", "judge", schema,
                    [SystemMessage(SYSTEM), HumanMessage([*blocks, {"type": "text", "text": task}])],
                    max_tokens=MAX_TOKENS)
            return [x.model_dump(mode="json") for x in getattr(res, key)]

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {key: pool.submit(audit, key, schema, task) for key, schema, task in audits}
            results = {}
            for key, fut in futures.items():
                try:
                    results[key] = fut.result()
                except llm.ItemError as exc:
                    print(f"  {doc['_id']} stats ({key}): {exc.status} ({exc})")
        if len(results) < 2:
            return
        skip: set[int] = set()  # organizational pages are excluded via the page audit's categories
        stats = {
            "_id": doc["_id"], "course": doc["course"], "lecture_no": doc["no"], "title": doc["title"], "label": label,
            "pdf_path": doc["pdf_path"], "model": model, "prompt_version": PROMPT_VERSION,
            "fingerprint": fingerprint(doc, model), "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "informativity": informativity(results["pages"], doc["pages"], skip),
            "self_containedness": self_containedness(results["concepts"]),
            "text_signals": signals, "page_ratings": results["pages"],
        }
        notes = write_notes(doc["_id"], stats)
        stats["informativity"]["note"] = notes.informativity if notes else None
        stats["self_containedness"]["note"] = notes.self_containedness if notes else None
        base_key = f"{doc['course']}/{doc['no']}"
        for suffix, body, ctype in ((".json", json.dumps(stats, indent=1, ensure_ascii=False), "application/json"),
                                    (".md", markdown(stats), "text/markdown; charset=utf-8")):
            raw.client().put_object(Bucket=config.REPORTS_BUCKET, Key=base_key + suffix, Body=body.encode(),
                                    ContentType=ctype)
        collection().replace_one({"_id": doc["_id"]}, stats, upsert=True)
        print(f"  {doc['_id']}: informativity {star_text(stats['informativity']['stars'])}, "
              f"self-containedness {star_text(stats['self_containedness']['stars'])} "
              f"-> s3://{config.REPORTS_BUCKET}/{base_key}.md")

    return work_one


def notes_input(stats: dict) -> str:
    """Compact JSON of the scores and the ratings behind them (no slide content)."""
    inf, sc = stats["informativity"], stats["self_containedness"]
    data = {
        "lecture": f"{stats['label']} {stats['title']}",
        "informativity": {k: inf.get(k) for k in ("stars", "pages_counted", "pages_excluded_organizational",
                                                  "pages_by_category")},
        "pages_by_category_and_new_information": _page_groups(stats["page_ratings"], inf),
        "notes_on_low_pages": [p for p in inf.get("pages_without_new_information", []) if p["note"]][:15],
        "self_containedness": {"stars": sc.get("stars"), "criteria": sc.get("criteria")},
        "concepts": [{k: c[k] for k in ("name", "first_page", "last_page", "role", "stars", "defined", "motivated", "derivation", "notation",
                                        "example", "self_contained", "gap")} for c in sc.get("concepts", [])],
    }
    return json.dumps(data, ensure_ascii=False)


def _page_groups(pages: list[dict], inf: dict) -> dict[str, dict[str, list[int]]]:
    excluded_org = {p["page"] for p in pages if p["category"] == "organizational"}
    groups: dict[str, dict[str, list[int]]] = {}
    for p in sorted(pages, key=lambda x: x["page"]):
        if p["page"] in excluded_org:
            continue
        groups.setdefault(p["category"], {}).setdefault(p["new_information"], []).append(p["page"])
    return groups


def criteria_counts(concepts: list[dict]) -> dict[str, dict[str, int]]:
    """Per criterion: concepts where it fully holds / where it applies (not_applicable left out)."""
    return {k: {"fully_met": sum(1 for c in concepts if SCORES[k][c[k]] == 1),
                "applicable": sum(1 for c in concepts if SCORES[k][c[k]] is not None)} for k in SCORES}


def write_notes(doc_id: str, stats: dict) -> ScoreNotes | None:
    try:
        notes, _ = llm.call_structured(
            "stats", f"{doc_id}:notes", "judge", ScoreNotes,
            [SystemMessage(SYSTEM), HumanMessage(NOTES_TASK.format(data=notes_input(stats)))],
            max_tokens=4000)  # Haiku reasons first: ~1k output tokens before the answer
    except llm.ItemError as exc:
        print(f"  {doc_id} stats (notes): {exc.status} ({exc})")
        return None
    return notes


def run(pending: list[dict], cat: catalog.Catalog, concurrency: int = 2) -> None:
    work.run_items(pending, _worker(cat), concurrency)
