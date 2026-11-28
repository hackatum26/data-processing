"""Structure agent (LLM, one call per lecture on the whole slide PDF): lecture title and its main sections.

Sections are the lecture's main topics at the level of the slide outline / agenda (typically 3–6, never one per
slide); each starts at a PDF page and runs until the next one. The agent gets every page's slide title (first text
line from pypdf) and names the slide title at each start page; the code snaps the start to the page with that title
(models drift by a few pages on long PDFs: on ML 2.1 the titles were right, the start pages one topic too early). The first lecture of a new course also names the course
(title as on the slides + its usual abbreviation for slide links). Writes `documents.sections`, `title`,
`structured: true` and the course registry; the summaries then run per section.
"""

import re
from datetime import UTC, datetime
from io import BytesIO

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

from . import catalog, llm, raw

PROMPT_VERSION = "2026-11-28.2"
MAX_PAGES = 100  # PDF pages per request

SYSTEM = """You structure university lecture slides for a course wiki. Judge from the slides only."""

TASK = """Return the structure of this lecture ({pages} pages).
- lecture_title: the lecture's topic as on its title slide, without course name, number or date (e.g. "k-Nearest
  Neighbors", "Linear Regression", "Relational Algebra").
- sections: the lecture's main topics in slide order, each with the PDF page (1-based) where it starts. Use the level
  of the slide outline / agenda, not single slide titles: typically 3-6 sections for 30-90 pages, at least 4 pages
  each, short topic titles (2-6 words, e.g. "Choosing k & measuring performance"). The first section starts at the
  first content page (skip title, agenda and organizational pages at the start). first_slide_title: the slide
  title of the start page, copied exactly from the list below (it decides where the section starts; a section
  starts where its topic's first slide is).
- course_title: the name of the whole course as shown on the slides (e.g. "Machine Learning", "Database Systems"),
  in the language of the slides.
- course_label: the course's usual abbreviation, 2-5 characters (e.g. "ML", "I2DL", "DBS")."""


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page: int
    first_slide_title: str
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


def page_headings(data: bytes) -> list[str]:
    """First text line of every page (the slide title on most slides), "" for pages without text."""
    out = []
    for page in PdfReader(BytesIO(data)).pages:
        lines = [x.strip() for x in (page.extract_text() or "").splitlines() if x.strip()]
        out.append(lines[0][:90] if lines else "")
    return out


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def snap(page: int, slide_title: str, headings: list[str]) -> int:
    """The page whose heading is `slide_title`, nearest to `page`, moved to the first page of that run of slides."""
    want = _norm(slide_title)
    if not want or not headings:
        return page
    hits = [i for i, h in enumerate(headings, 1)
            if (n := _norm(h)) and (n == want or (len(want) >= 8 and (n.startswith(want) or want.startswith(n))))]
    if not hits:
        return page
    best = min(hits, key=lambda i: (abs(i - page), i))
    while best > 1 and _norm(headings[best - 2]) == _norm(headings[best - 1]):  # start of the run
        best -= 1
    return best


def _words(text: str) -> set[str]:
    return {w for w in _norm(text).split() if len(w) > 2 and w not in {"and", "the", "for", "with", "from"}}


def by_title(page: int, title: str, headings: list[str], after: int = 0, prev_title: str = "",
             window: int = 6) -> int:
    """When the start slide's title shares no more words with the section title than other slides nearby: the
    first slide within `window` pages (after the previous section's start) that matches the title better (models
    sometimes name the slide before the topic's first slide, e.g. "regression" for a "Choosing k" section).
    A start only moves later when the slide it leaves behind belongs to the previous section's title, so the first
    section never loses its opening slides."""
    want = _words(title)
    if not want or not headings:
        return page

    def score(i: int) -> int:
        return len(want & _words(headings[i - 1]))

    keep_later = not (prev_title and _words(prev_title) & _words(headings[page - 1]))
    better = [i for i in range(max(after + 1, page - window), min(len(headings), page + window) + 1)
              if score(i) > score(page) and not (keep_later and i > page)]
    if not better:
        return page
    best = better[0]
    while best > 1 and _norm(headings[best - 2]) == _norm(headings[best - 1]):
        best -= 1
    return best


def sections_from(outline: LectureOutline, pages: int, headings: list[str] | None = None) -> list[catalog.Section]:
    starts, last = [], 0
    for p in outline.sections:
        if not p.title.strip():
            continue
        page = snap(p.page, p.first_slide_title, headings or [])
        page = by_title(page, p.title, headings or [], after=last, prev_title=starts[-1][1] if starts else "")
        if page <= last:  # snapping must keep the order; otherwise trust the agent's page
            page = p.page
        if page > last:
            starts.append((page, p.title.strip()))
            last = page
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
    headings = page_headings(data)
    listing = "\n".join(f"{i}: {h or '(no text)'}" for i, h in enumerate(headings, 1))
    with p.pdf_parts(data, label) as parts:
        try:
            res, _ = llm.call_structured(
                "structure", doc["_id"], "summarize", LectureOutline,
                [SystemMessage(SYSTEM), HumanMessage([*parts, {"type": "text",
                                                               "text": TASK.format(pages=doc["pages"]) +
                                                               f"\n\nSlide titles (page: first text line):\n{listing}"}])],
                max_tokens=6000)
        except llm.ItemError as exc:
            print(f"  {doc['_id']} structure: {exc.status} ({exc})")
            return None
    pages = len(PdfReader(BytesIO(raw.get(doc["raw_key"]))).pages) if doc["pages"] > MAX_PAGES else doc["pages"]
    sections = sections_from(res, pages, headings)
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
