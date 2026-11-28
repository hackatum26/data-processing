"""(2) Summary DB: PDFs from the Raw DB -> one detailed Markdown summary per document section in MongoDB (`summaries`).

Sections come from the Raw DB index (wiki "§" sections for lectures, PDF outline for exercises / reading).
PDFs up to 100 pages are sent whole and cached after the first section; longer ones are cut to the section's pages.
Every finished section is saved right away with a fingerprint, so a rerun (e.g. after a key refresh) continues where it
stopped and never repeats finished sections.

summaries: {_id: same as documents._id, course, kind, title, pdf_path, status: done|partial, markdown (when done),
            sections: {"01": {index, title, start, end, slide_link, markdown, status, fingerprint, model, ...}}}
"""

import hashlib
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from io import BytesIO

from langchain_core.messages import HumanMessage, SystemMessage
from pymongo import MongoClient
from pypdf import PdfReader, PdfWriter

from . import catalog, config, llm, raw, work

PROMPT_VERSION = "2026-11-28.2"

_RULES = """- Keep every definition, formula, algorithm step, assumption and result. Write formulas in LaTeX ($...$ inline, $$...$$ display).
- Describe figures and plots when they carry information (e.g. decision boundaries, loss curves).
- Be scientifically precise; do not simplify technical content and do not add facts that are not in the PDF.
- Drop only repetition, logos, page numbers and administrative remarks.
- Write in English, even if the PDF is in another language.
- Use ### headings for sub-topics. Do not repeat the section title, do not add page references, an introduction or a
  closing remark.
- Page numbers always mean PDF pages, not the numbers printed on the pages."""

SYSTEM = {
    "lecture": f"""You write detailed lecture notes in Markdown for a university wiki about machine learning.
You get the lecture slides as a PDF and the PDF page range of one section. Summarize only that section.
{_RULES}""",
    "exercise": f"""You write worked exercise notes in Markdown for a university wiki about machine learning.
You get an exercise sheet or exam as a PDF, and its solution as a second PDF if one exists. Cover only the given pages.
For every problem: a ### heading with the problem number and topic, the full problem statement (with all given data
and formulas), which concepts it tests, and, if a solution is given, every solution step and the final result.
If there is no solution, do not solve the problem; write "No official solution." instead.
{_RULES}""",
    "reading": f"""You write detailed study notes in Markdown for a university wiki about machine learning.
You get additional reading (a script, book chapter or student notes) as a PDF and the page range of one section.
Summarize only that section.
{_RULES}""",
}


@dataclass
class Pending:
    doc: dict  # Raw DB index entry
    sections: list[catalog.Section]  # still to summarize


@cache
def summaries():
    return MongoClient(config.MONGO_URI)[config.MONGO_DB]["summaries"]


def _sections(doc: dict) -> list[catalog.Section]:
    return [catalog.Section(s["index"], s["title"], s["start"], s["end"]) for s in doc["sections"]]


def section_key(section: catalog.Section) -> str:
    return f"{section.index:02d}"


def fingerprint(doc: dict, s: catalog.Section, model: str) -> str:
    raw_fp = f"{doc['content_sha256']}|{s.index}|{s.title}|{s.start}-{s.end}|{PROMPT_VERSION}|{model}"
    return hashlib.sha1(raw_fp.encode()).hexdigest()


def plan(docs: list[catalog.Document], force: bool = False) -> list[Pending]:
    model = llm.provider().model_id("summarize")
    out = []
    for doc in raw.indexed(docs):
        done = (summaries().find_one({"_id": doc["_id"]}, {"sections": 1}) or {}).get("sections", {})
        todo = [s for s in _sections(doc)
                if force or done.get(section_key(s), {}).get("status") != "ok"
                or done[section_key(s)].get("fingerprint") != fingerprint(doc, s, model)]
        out.append(Pending(doc, todo))
    return out


def _pages_pdf(data: bytes, start: int, end: int) -> bytes:
    reader, writer = PdfReader(BytesIO(data)), PdfWriter()
    for i in range(start - 1, end):
        writer.add_page(reader.pages[i])
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _label(cat: catalog.Catalog, doc: dict) -> str:
    course = cat.courses[doc["course"]]
    return f"{course.label} {doc['no']}" if doc["kind"] == "lecture" else f"{course.label} {doc['title']}"


def _prompt(cat: catalog.Catalog, doc: dict, s: catalog.Section, offset: int) -> str:
    course = cat.courses[doc["course"]]
    where = f"PDF pages {s.start}–{s.end}"
    if offset:
        where += f" of the original document (the attached excerpt starts there: its page 1 is page {offset})"
    kind = {"lecture": f"Lecture {doc['no']}: {doc['title']}", "exercise": f"Exercise / exam: {doc['title']}",
            "reading": f"Reading: {doc['title']}"}[doc["kind"]]
    solution = " The second PDF is the official solution." if doc.get("solution") else ""
    return f"Course: {course.title}. {kind}.{solution}\nSummarize the section \"{s.title}\", {where}."


def _save_section(doc: dict, cat: catalog.Catalog, s: catalog.Section, model: str, **fields) -> None:
    course = cat.courses[doc["course"]]
    link_doc = catalog.Document(doc["course"], doc["no"], doc["title"], doc["pdf_path"].split("/", 1)[1], [],
                                kind=doc["kind"])
    summaries().update_one({"_id": doc["_id"]}, {"$set": {
        f"sections.{section_key(s)}": {
            "index": s.index, "title": s.title, "start": s.start, "end": s.end,
            "slide_link": catalog.slide_link(course, link_doc, s.start, s.end),
            "fingerprint": fingerprint(doc, s, model), "model": model, "prompt_version": PROMPT_VERSION,
            "updated_at": datetime.now(UTC), **fields,
        },
        "updated_at": datetime.now(UTC),
    }})


def _finish(doc: dict, cat: catalog.Catalog) -> str:
    """Document status; the joined Markdown is written once every section is done."""
    model = llm.provider().model_id("summarize")
    saved = (summaries().find_one({"_id": doc["_id"]}, {"sections": 1}) or {}).get("sections", {})
    sections = _sections(doc)
    ok = [saved[section_key(s)] for s in sections
          if saved.get(section_key(s), {}).get("status") == "ok"
          and saved[section_key(s)].get("fingerprint") == fingerprint(doc, s, model)]
    status = "done" if len(ok) == len(sections) else "partial"
    fields = {"status": status, "sections_done": len(ok), "sections_total": len(sections)}
    if status == "done":
        body = "\n\n".join(f"## {x['title']}\n\n{x['markdown']}\n\n{x['slide_link']}" for x in ok)
        title = f"{_label(cat, doc)}: {doc['title']}" if doc["kind"] == "lecture" else _label(cat, doc)
        fields["markdown"] = f"# {title}\n\n{body}\n"
    summaries().update_one({"_id": doc["_id"]}, {"$set": fields})
    return status


def _worker(cat: catalog.Catalog):
    p = llm.provider()
    model = p.model_id("summarize")
    marker = p.cache_marker()

    def call(doc: dict, s: catalog.Section, pdf_blocks: list[dict], offset: int = 0) -> str:
        content = [*pdf_blocks, *([marker] if marker else []), {"type": "text", "text": _prompt(cat, doc, s, offset)}]
        text, _ = llm.call("summarize", f"{doc['_id']}#{section_key(s)}", "summarize",
                           [SystemMessage(SYSTEM[doc["kind"]]), HumanMessage(content)])
        return text.strip()

    def work_one(item: Pending, stop) -> None:
        doc = item.doc
        summaries().update_one({"_id": doc["_id"]}, {"$set": {
            k: doc.get(k) for k in ("course", "kind", "no", "title", "pdf_path", "raw_key", "pages", "content_sha256")
        }}, upsert=True)
        if item.sections:
            data = raw.get(doc["raw_key"])
            label = _label(cat, doc)
            sol_pages = doc["solution"]["pages"] if doc.get("solution") else 0
            whole = doc["pages"] + sol_pages <= raw.MAX_PAGES_PER_CALL
            with ExitStack() as stack:
                blocks: list[dict] = []
                if whole:
                    blocks = list(stack.enter_context(p.pdf_parts(data, label)))
                    if doc.get("solution"):
                        sol = raw.get(doc["solution"]["raw_key"])
                        blocks += stack.enter_context(p.pdf_parts(sol, f"{label} solution"))
                for s in item.sections:
                    if stop.is_set():
                        break
                    try:
                        if whole:
                            text = call(doc, s, blocks)
                        else:
                            with p.pdf_parts(_pages_pdf(data, s.start, s.end), label) as part:
                                text = call(doc, s, part, offset=s.start)
                    except llm.ItemError as exc:
                        print(f"  {doc['_id']} §{s.index} {s.title}: {exc.status} ({exc})")
                        _save_section(doc, cat, s, model, status=exc.status, error=str(exc), markdown=None)
                        continue
                    _save_section(doc, cat, s, model, status="ok", markdown=text, error=None)
                    print(f"  {doc['_id']} §{s.index} {s.title} (pages {s.start}–{s.end}): saved")
        print(f"  {doc['_id']}: {_finish(doc, cat)}")

    return work_one


def run(pending: list[Pending], cat: catalog.Catalog, concurrency: int = 2) -> None:
    work.run_items(pending, _worker(cat), concurrency)
