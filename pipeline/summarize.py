"""(2) Summary DB: PDFs from the Raw DB -> one detailed Markdown summary per document section in MongoDB (`summaries`).

Sections come from the Raw DB index (wiki "§" sections for lectures, PDF outline for exercises / reading).
Each call gets only the section's pages (exercises: chunks of <= 4 pages of the solution file, + 1 page so a problem
can finish, + the same pages of the problem sheet when both files line up), so the model cannot drift into
neighbouring sections and sections run in parallel. Every "###" block ends with its pages ({p. a–b} in the excerpt's numbering), which the
code turns into a wiki slide link per block. The wiki's own topic names for these pages are passed as heading hints.
Every finished section is saved right away with a fingerprint, so a rerun (e.g. after a key refresh) continues where it
stopped and never repeats finished sections.

summaries: {_id: same as documents._id, course, kind, title, pdf_path, status: done|partial, markdown (when done),
            sections: {"01": {index, title, start, end, slide_link, markdown, blocks: [{heading, start, end,
                       slide_link, markdown, tagged}], status, fingerprint, model, ...}}}
"""

import hashlib
import re
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from io import BytesIO

from langchain_core.messages import HumanMessage, SystemMessage
from pymongo import MongoClient
from pypdf import PdfReader, PdfWriter

from . import catalog, config, llm, raw, work

PROMPT_VERSIONS = {"lecture": "2026-11-29.1", "exercise": "2026-11-29.3", "reading": "2026-11-29.1"}  # per kind:
# a prompt change only redoes the documents of that kind
GENERATED_LABEL = "Generated solution (not official)"
FINAL = ("ok", "truncated", "refused")  # not retried while the fingerprint is unchanged (--force redoes them)

_RULES = """- Keep every definition, formula, algorithm step, assumption and result. Write formulas in LaTeX ($...$ inline, $$...$$ display).
- Describe figures and plots when they carry information (e.g. decision boundaries, loss curves).
- Be scientifically precise; do not simplify technical content and do not add facts that are not in the PDF.
- Drop only repetition, logos, page numbers and administrative remarks.
- Write in English, even if the PDF is in another language.
- Structure everything under ### headings, one per sub-topic, in slide order; no text before the first heading.
  End every ### heading with the pages it covers, in the page numbering of the attached PDF (its first page is 1),
  e.g. "### Weighted k-NN {p. 3–5}". Do not repeat the section title, do not add other page references, an
  introduction or a closing remark.
- Never mention page or slide numbers in the text itself (write "the slides show", not "page 2 shows"); pages appear
  only in the heading tags, where they mean pages of the attached PDF, not the numbers printed on the slides."""

SYSTEM = {
    "lecture": f"""You write detailed lecture notes in Markdown for a university wiki about machine learning.
You get the slides of one section of a lecture as a PDF. Summarize all of it.
{_RULES}""",
    "exercise": f"""You write worked exercise notes in Markdown for a university wiki about machine learning.
You get a few pages of an exercise sheet or exam as a PDF. It may be the official solution file, which restates the
problems; a second PDF with the same pages of the problem sheet may follow. Cover exactly the problems (or sub-problems)
that start on the pages you are told to cover, including their continuation on the following page.
For every problem: a ### heading with the problem number and topic (page tag = its pages in the first PDF),
the full problem statement (with all given data and formulas), which concepts it tests, and the solution:
- If an official solution is given (the second PDF, or solutions inside the PDF itself), write every solution step
  and the final result under a bold line "**Official solution**".
- If no official solution is given for a problem, solve it yourself: under a bold line "**{GENERATED_LABEL}**"
  write a complete, correct step-by-step solution with all derivations and the final result, using the methods and
  notation of the course. Check every calculation. If a problem cannot be solved from the given information, say what
  is missing instead of guessing.
{_RULES}""",
    "reading": f"""You write detailed study notes in Markdown for a university wiki about machine learning.
You get one section of additional reading (a script, book chapter or student notes) as a PDF. Summarize all of it.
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
    raw_fp = f"{doc['content_sha256']}|{s.index}|{s.title}|{s.start}-{s.end}|{PROMPT_VERSIONS[doc['kind']]}|{model}"
    return hashlib.sha1(raw_fp.encode()).hexdigest()


def plan(docs: list[catalog.Document], force: bool = False) -> list[Pending]:
    model = llm.provider().model_id("summarize")
    out = []
    for doc in raw.indexed(docs):
        done = (summaries().find_one({"_id": doc["_id"]}, {"sections": 1}) or {}).get("sections", {})
        todo = [s for s in _sections(doc)
                if force or done.get(section_key(s), {}).get("status") not in FINAL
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


def _prompt(cat: catalog.Catalog, doc: dict, s: catalog.Section, excerpt: int) -> str:
    """excerpt = number of pages in the attached PDF (section pages + overlap)."""
    course = cat.courses[doc["course"]]
    kind = {"lecture": f"Lecture {doc['no']}: {doc['title']}", "exercise": f"Exercise / exam: {doc['title']}",
            "reading": f"Reading: {doc['title']}"}[doc["kind"]]
    n = s.end - s.start + 1
    if doc["kind"] == "exercise":
        extra = excerpt - n
        where = (f"The attached PDF has {excerpt} pages. Cover the problems that start on its pages 1–{n}"
                 + (f"; page {n + 1} is only there so a problem can finish, do not start problems on it." if extra else "."))
    else:
        where = f"The attached PDF is this section only ({n} pages)."
    solution = (" The PDF is the official solution file." if doc.get("problem") else "")
    hints = ""
    boxes = catalog.section_boxes(cat, doc["pdf_path"], s.start, s.end)
    if boxes:
        names = [f"{label} ({', '.join(heads)})" if heads else label for _, label, heads in boxes]
        hints = ("\nThe course wiki covers these pages under these topics; use their names as ### headings where they "
                 "fit, split or add headings where the slides need it: " + "; ".join(names) + ".")
    return f"Course: {course.title}. {kind}.{solution}\nSection: \"{s.title}\". {where}{hints}"


_TAG = re.compile(r"\s*\{\s*(?:p|pp|S)\.?\s*(\d+)(?:\s*[–-]\s*(\d+))?\s*\}\s*$")


def parse_blocks(text: str, offset: int, start: int, end: int) -> list[dict]:
    """Split a section summary into ### blocks with original page ranges.
    offset: added to the tagged page numbers (excerpt page 1 = original page offset + 1)."""
    blocks: list[dict] = []
    for chunk in re.split(r"(?m)^(?=### )", text.strip()):
        if not chunk.strip():
            continue
        head, _, body = chunk.partition("\n")
        heading, tagged, a, b = head, False, start, end
        if head.startswith("### "):
            heading = head[4:].strip()
            m = _TAG.search(heading)
            if m:
                heading = heading[: m.start()].strip()
                a = int(m.group(1)) + offset
                b = int(m.group(2) or m.group(1)) + offset
                a, b = max(start, min(a, end)), max(start, min(max(a, b), end))
                tagged = True
        else:  # text before the first heading
            heading, body = "", chunk
        blocks.append({"heading": heading, "start": a, "end": b, "markdown": body.strip(), "tagged": tagged})
    return blocks


def render_blocks(blocks: list[dict]) -> str:
    out = []
    for blk in blocks:
        head = f"### {blk['heading']}\n\n" if blk["heading"] else ""
        out.append(f"{head}{blk['markdown']}\n\n{blk['slide_link']}")
    return "\n\n".join(out)


def _link_doc(doc: dict) -> catalog.Document:
    return catalog.Document(doc["course"], doc["no"], doc["title"], doc["pdf_path"].split("/", 1)[1], [], kind=doc["kind"])


def _save_section(doc: dict, cat: catalog.Catalog, s: catalog.Section, model: str, **fields) -> None:
    course = cat.courses[doc["course"]]
    link_doc = _link_doc(doc)
    summaries().update_one({"_id": doc["_id"]}, {"$set": {
        f"sections.{section_key(s)}": {
            "index": s.index, "title": s.title, "start": s.start, "end": s.end,
            "slide_link": catalog.slide_link(course, link_doc, s.start, s.end),
            "fingerprint": fingerprint(doc, s, model), "model": model, "prompt_version": PROMPT_VERSIONS[doc["kind"]],
            "updated_at": datetime.now(UTC), **fields,
        },
        "updated_at": datetime.now(UTC),
    }})


def _finish(doc: dict, cat: catalog.Catalog) -> str:
    """Document status; the joined Markdown is written once every section is done."""
    model = llm.provider().model_id("summarize")
    saved = (summaries().find_one({"_id": doc["_id"]}, {"sections": 1}) or {}).get("sections", {})
    sections = _sections(doc)
    current = [saved[section_key(s)] for s in sections
               if saved.get(section_key(s), {}).get("fingerprint") == fingerprint(doc, s, model)
               and saved[section_key(s)].get("status") in FINAL]
    ok = [x for x in current if x["status"] == "ok"]
    status = ("done" if len(ok) == len(sections) else "incomplete" if len(current) == len(sections) and ok
              else "partial")
    fields = {"status": status, "sections_done": len(ok), "sections_total": len(sections),
              "sections_failed": len(current) - len(ok)}
    if status in ("done", "incomplete"):  # incomplete: some sections truncated / refused, see sections.*.error
        body = "\n\n".join(f"## {x['title']}\n\n{x['markdown']}" for x in ok)
        title = f"{_label(cat, doc)}: {doc['title']}" if doc["kind"] == "lecture" else _label(cat, doc)
        fields["markdown"] = f"# {title}\n\n{body}\n"
        if doc["kind"] == "exercise":  # problems the model solved itself (no official solution)
            fields["generated_solutions"] = body.count(f"**{GENERATED_LABEL}**")
            fields["official_solutions"] = body.count("**Official solution**")
    summaries().update_one({"_id": doc["_id"]}, {"$set": fields})
    return status


class Summarizer:
    """Summarize single sections (thread-safe); used by the stage command and by flow.py (sections in parallel)."""

    def __init__(self, cat: catalog.Catalog):
        self.cat, self.p = cat, llm.provider()
        self.model = self.p.model_id("summarize")

    def pdf(self, doc: dict) -> tuple[bytes, bytes | None]:
        """(document PDF, problem sheet PDF if it lines up page by page with the solution file)."""
        data = raw.get(doc["raw_key"])
        prob = doc.get("problem")
        aligned = raw.get(prob["raw_key"]) if prob and prob["pages"] == doc["pages"] else None
        return data, aligned

    def section(self, doc: dict, s: catalog.Section, data: bytes, problem: bytes | None = None) -> str:
        """Summarize one section and save it. Returns its status (ok / truncated / refused / ...)."""
        overlap = 1 if doc["kind"] == "exercise" and s.end < doc["pages"] else 0
        label = _label(self.cat, doc)
        try:
            with ExitStack() as stack:
                parts = list(stack.enter_context(self.p.pdf_parts(_pages_pdf(data, s.start, s.end + overlap), label)))
                if problem is not None:
                    parts += stack.enter_context(
                        self.p.pdf_parts(_pages_pdf(problem, s.start, s.end + overlap), f"{label} problems"))
                prompt = _prompt(self.cat, doc, s, s.end - s.start + 1 + overlap)
                text, _ = llm.call("summarize", f"{doc['_id']}#{section_key(s)}", "summarize",
                                   [SystemMessage(SYSTEM[doc["kind"]]),
                                    HumanMessage([*parts, {"type": "text", "text": prompt}])])
        except llm.ItemError as exc:
            print(f"  {doc['_id']} §{s.index} {s.title}: {exc.status} ({exc})")
            _save_section(doc, self.cat, s, self.model, status=exc.status, error=str(exc), markdown=None, blocks=[])
            return exc.status
        blocks = parse_blocks(text, s.start - 1, s.start, s.end)
        course, link_doc = self.cat.courses[doc["course"]], _link_doc(doc)
        for blk in blocks:
            blk["slide_link"] = catalog.slide_link(course, link_doc, blk["start"], blk["end"])
        _save_section(doc, self.cat, s, self.model, status="ok", markdown=render_blocks(blocks), blocks=blocks,
                      error=None)
        untagged = sum(1 for b in blocks if not b["tagged"])
        print(f"  {doc['_id']} §{s.index} {s.title} (pages {s.start}–{s.end}): {len(blocks)} blocks"
              + (f", {untagged} without page tag" if untagged else ""))
        return "ok"

    def start(self, doc: dict) -> None:
        summaries().update_one({"_id": doc["_id"]}, {"$set": {
            k: doc.get(k) for k in ("course", "kind", "no", "title", "pdf_path", "raw_key", "pages", "content_sha256")
        }}, upsert=True)

    def finish(self, doc: dict) -> str:
        return _finish(doc, self.cat)


def _worker(cat: catalog.Catalog):
    sm = Summarizer(cat)

    def work_one(item: Pending, stop) -> None:
        doc = item.doc
        sm.start(doc)
        if item.sections:
            data, problem = sm.pdf(doc)
            for s in item.sections:
                if stop.is_set():
                    break
                sm.section(doc, s, data, problem)
        print(f"  {doc['_id']}: {sm.finish(doc)}")

    return work_one


def run(pending: list[Pending], cat: catalog.Catalog, concurrency: int = 2) -> None:
    work.run_items(pending, _worker(cat), concurrency)
