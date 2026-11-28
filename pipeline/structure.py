"""Structure agent (LLM, one call per lecture on the whole slide PDF): lecture title and its main sections.

Sections are the lecture's main topics at the level of the slide outline / agenda (typically 3–6, never one per
slide); each starts at a PDF page and runs until the next one. The first lecture of a new course also names the course
(title as on the slides + its usual abbreviation for slide links). Writes `documents.sections`, `title`,
`structured: true` and the course registry; the summaries then run per section.
"""

from datetime import UTC, datetime
from io import BytesIO

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

from . import catalog, llm, raw

PROMPT_VERSION = "2026-11-28.1"
MAX_PAGES = 100  # PDF pages per request

SYSTEM = """You structure university lecture slides for a course wiki. Judge from the slides only."""

TASK = """Return the structure of this lecture ({pages} pages).
- lecture_title: the lecture's topic as on its title slide, without course name, number or date (e.g. "k-Nearest
  Neighbors", "Linear Regression", "Relational Algebra").
- sections: the lecture's main topics in slide order, each with the PDF page (1-based) where it starts. Use the level
  of the slide outline / agenda, not single slide titles: typically 3-6 sections for 30-90 pages, at least 4 pages
  each, short topic titles (2-6 words, e.g. "Choosing k & measuring performance"). The first section starts at the
  first content page (skip title, agenda and organizational pages at the start).
- course_title: the name of the whole course as shown on the slides (e.g. "Machine Learning", "Database Systems"),
  in the language of the slides.
- course_label: the course's usual abbreviation, 2-5 characters (e.g. "ML", "I2DL", "DBS")."""


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page: int
    title: str


class LectureOutline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lecture_title: str
    course_title: str
    course_label: str
    sections: list[Part]


def plan(docs: list[catalog.Document], force: bool = False) -> list[dict]:
    """Index entries of lectures that have no sections from the structure agent yet."""
    return [d for d in raw.indexed([x for x in docs if x.kind == "lecture"]) if force or not d.get("structured")]


def sections_from(outline: LectureOutline, pages: int) -> list[catalog.Section]:
    starts = [(p.page, p.title.strip()) for p in outline.sections if p.title.strip()]
    return catalog.with_ranges(starts, pages) or [catalog.Section(1, outline.lecture_title or "Lecture", 1, pages)]


def run_one(doc: dict, cat: catalog.Catalog) -> list[catalog.Section] | None:
    """Structure one lecture (index entry) and save it. Returns its sections (None if the call failed)."""
    p = llm.provider()
    data = raw.get(doc["raw_key"])
    if doc["pages"] > MAX_PAGES:
        from .summarize import _pages_pdf

        data = _pages_pdf(data, 1, MAX_PAGES)
    course = cat.courses[doc["course"]]
    label = f"{course.label} {doc['no']}"
    with p.pdf_parts(data, label) as parts:
        try:
            res, _ = llm.call_structured(
                "structure", doc["_id"], "summarize", LectureOutline,
                [SystemMessage(SYSTEM), HumanMessage([*parts, {"type": "text",
                                                               "text": TASK.format(pages=doc["pages"])}])],
                max_tokens=6000)
        except llm.ItemError as exc:
            print(f"  {doc['_id']} structure: {exc.status} ({exc})")
            return None
    pages = len(PdfReader(BytesIO(raw.get(doc["raw_key"]))).pages) if doc["pages"] > MAX_PAGES else doc["pages"]
    sections = sections_from(res, pages)
    title = res.lecture_title.strip() or doc["title"]
    raw.documents().update_one({"_id": doc["_id"]}, {"$set": {
        "title": title, "structured": True, "structure_prompt_version": PROMPT_VERSION,
        "sections": [{"index": s.index, "title": s.title, "start": s.start, "end": s.end} for s in sections],
        "updated_at": datetime.now(UTC)}})
    # the first structured lecture names the course (title / label as on the slides)
    named = raw.courses().update_one(
        {"_id": course.id, "named": {"$ne": True}},
        {"$set": {"title": res.course_title.strip() or course.title,
                  "label": (res.course_label.strip() or course.label)[:5], "named": True}})
    if named.modified_count:
        course.title, course.label = res.course_title.strip() or course.title, (res.course_label.strip() or course.label)[:5]
    else:
        c = raw.courses().find_one({"_id": course.id}) or {}
        course.title, course.label = c.get("title", course.title), c.get("label", course.label)
    print(f"  {doc['_id']}: \"{title}\", {len(sections)} sections: " + "; ".join(s.title for s in sections))
    return sections
