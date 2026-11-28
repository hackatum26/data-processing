"""(2) Summary DB: lecture PDFs from the Raw DB -> one detailed Markdown summary per lecture section in MongoDB.

Sections and their PDF pages come from the wiki (lectures.txt). The PDF is sent once per section call and cached after the
first one. Every finished section is saved right away with a fingerprint, so a rerun (e.g. after a key refresh) continues
where it stopped and never repeats finished sections.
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

PROMPT_VERSION = "2026-11-28.1"
MAX_PDF_PAGES = 100  # Claude on Bedrock: max PDF pages per request

SYSTEM = """You write detailed lecture notes in Markdown for a university wiki about machine learning.
You get the full lecture slides as a PDF and the PDF page range of one section. Summarize only that section.
Rules:
- Keep every definition, formula, algorithm step, assumption and result from those pages. Write formulas in LaTeX ($...$ inline, $$...$$ display).
- Describe figures and plots when they carry information (e.g. decision boundaries, loss curves).
- Be scientifically precise; do not simplify technical content and do not add facts that are not on the slides.
- Drop only repetition, logos, page numbers and administrative remarks.
- Write in English, even if the slides are in another language.
- Use ### headings for the sub-topics of the section. Do not repeat the section title, do not add slide references,
  an introduction or a closing remark.
- Page numbers always mean PDF pages, not the numbers printed on the slides."""


@dataclass
class Pending:
    lecture: catalog.Lecture
    meta: raw.RawPdf
    sections: list[catalog.Section]  # sections that still need a summary
    total: int  # all sections of the lecture


@cache
def summaries():
    return MongoClient(config.MONGO_URI)[config.MONGO_DB]["summaries"]


def fingerprint(sha256: str, section: catalog.Section, model: str) -> str:
    raw_fp = f"{sha256}|{section.index}|{section.title}|{section.start}-{section.end}|{PROMPT_VERSION}|{model}"
    return hashlib.sha1(raw_fp.encode()).hexdigest()


def section_key(section: catalog.Section) -> str:
    return f"{section.index:02d}"


def plan(lectures: list[catalog.Lecture], cat: catalog.Catalog, force: bool = False) -> list[Pending]:
    model = llm.provider().model_id("summarize")
    out = []
    for lec in lectures:
        meta = raw.head(raw.key_for(lec))
        if meta is None:
            print(f"  {lec.id}: not in the Raw DB yet (run the upload stage first)")
            continue
        course = cat.courses[lec.course]
        sections = catalog.with_ranges(lec, meta.pages, course.skip_pages.get(lec.pdf_rel))
        done = (summaries().find_one({"_id": lec.id}, {"sections": 1}) or {}).get("sections", {})
        todo = [
            s for s in sections
            if force or done.get(section_key(s), {}).get("fingerprint") != fingerprint(meta.sha256, s, model)
        ]
        out.append(Pending(lec, meta, todo, len(sections)))
    return out


def _pages_pdf(data: bytes, start: int, end: int) -> bytes:
    reader, writer = PdfReader(BytesIO(data)), PdfWriter()
    for i in range(start - 1, end):
        writer.add_page(reader.pages[i])
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _prompt(course: catalog.Course, lec: catalog.Lecture, s: catalog.Section, offset: int) -> str:
    where = f"PDF pages {s.start}–{s.end}"
    if offset:
        where += f" (this PDF excerpt starts at page {offset}; its page 1 is lecture page {offset})"
    return f"Course: {course.title}. Lecture {lec.no}: {lec.title}.\nSummarize the section \"{s.title}\", {where}."


def _summarize_one(p, course, lec, s, pdf_blocks, offset=0) -> str:
    marker = llm.provider().cache_marker()
    content = [*pdf_blocks, *([marker] if marker else []), {"type": "text", "text": _prompt(course, lec, s, offset)}]
    text, _ = llm.call("summarize", f"{lec.id}#{section_key(s)}", "summarize", [SystemMessage(SYSTEM), HumanMessage(content)])
    return text.strip()


def _save_section(p: Pending, course: catalog.Course, s: catalog.Section, model: str, **fields) -> None:
    summaries().update_one(
        {"_id": p.lecture.id},
        {"$set": {
            f"sections.{section_key(s)}": {
                "index": s.index, "title": s.title, "start": s.start, "end": s.end,
                "slide_link": catalog.slide_link(course, p.lecture, s.start, s.end),
                "fingerprint": fingerprint(p.meta.sha256, s, model), "model": model,
                "prompt_version": PROMPT_VERSION, "updated_at": datetime.now(UTC), **fields,
            },
            "updated_at": datetime.now(UTC),
        }},
    )


def _finish(p: Pending, cat: catalog.Catalog) -> str:
    """Write lecture-level fields; join the Markdown once every section is done."""
    lec, course = p.lecture, cat.courses[p.lecture.course]
    sections = catalog.with_ranges(lec, p.meta.pages, course.skip_pages.get(lec.pdf_rel))
    model = llm.provider().model_id("summarize")
    saved = (summaries().find_one({"_id": lec.id}, {"sections": 1}) or {}).get("sections", {})
    ok = [
        saved.get(section_key(s)) for s in sections
        if saved.get(section_key(s), {}).get("status") == "ok"
        and saved[section_key(s)]["fingerprint"] == fingerprint(p.meta.sha256, s, model)
    ]
    status = "done" if len(ok) == len(sections) else "partial"
    fields = {"status": status, "sections_done": len(ok), "sections_total": len(sections)}
    if status == "done":
        body = "\n\n".join(f"## {x['title']}\n\n{x['markdown']}\n\n{x['slide_link']}" for x in ok)
        fields["markdown"] = f"# {course.label} {lec.no}: {lec.title}\n\n{body}\n"
    summaries().update_one({"_id": lec.id}, {"$set": fields})
    return status


def _lecture_worker(cat: catalog.Catalog):
    def work(p: Pending, stop) -> None:
        lec, course = p.lecture, cat.courses[p.lecture.course]
        model = llm.provider().model_id("summarize")
        summaries().update_one(
            {"_id": lec.id},
            {"$set": {"course": lec.course, "lecture_no": lec.no, "title": lec.title, "raw_key": p.meta.key,
                      "sha256": p.meta.sha256, "pages": p.meta.pages, "pdf_path": cat.path(lec)}},
            upsert=True,
        )
        if p.sections:
            data = raw.get(p.meta.key)
            whole = p.meta.pages <= MAX_PDF_PAGES
            with ExitStack() as stack:
                blocks = stack.enter_context(llm.provider().pdf_parts(data, f"{course.label} {lec.no}")) if whole else None
                for s in p.sections:
                    if stop.is_set():
                        break
                    try:
                        if whole:
                            text = _summarize_one(p, course, lec, s, blocks)
                        else:
                            with llm.provider().pdf_parts(_pages_pdf(data, s.start, s.end), f"{course.label} {lec.no}") as part:
                                text = _summarize_one(p, course, lec, s, part, offset=s.start)
                    except llm.ItemError as exc:
                        print(f"  {lec.id} §{s.index} {s.title}: {exc.status} ({exc})")
                        _save_section(p, course, s, model, status=exc.status, error=str(exc), markdown=None)
                        continue
                    _save_section(p, course, s, model, status="ok", markdown=text, error=None)
                    print(f"  {lec.id} §{s.index} {s.title} (pages {s.start}–{s.end}): saved")
        print(f"  {lec.id}: {_finish(p, cat)}")

    return work


def run(pending: list[Pending], cat: catalog.Catalog, concurrency: int = 2) -> None:
    work.run_items(pending, _lecture_worker(cat), concurrency)
