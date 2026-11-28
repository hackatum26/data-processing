"""The readable wiki: Markdown pages in MongoDB, updated by every processed document.

    wiki_pages   {_id, kind: concept|course|lecture|glossary, title, breadcrumb: [{id, label}], markdown,
                  sources: [section ids], links: [page ids], version, updated_at, updated_by}
    wiki_history {page, version, markdown, updated_at, updated_by}  (previous versions of every page)

Page ids: "concept/{concept id}", "course/{course id}", "lecture/{document id}" (also exercise / reading documents),
"glossary".

Concept pages are written by the page-writer agent (LLM, text): it gets the current page and the new summary blocks
of this document that cover the concept (with their slide links) and returns the merged page — material from other
documents stays, new material is merged in, nothing is duplicated. Only concepts the document covers as primary (and
its new concepts) are rewritten; upper levels (field / area) and concepts without new material get a generated page
(children, sections that cover them). Course, document and glossary pages are generated (no LLM).
"""

import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from langchain_core.messages import HumanMessage, SystemMessage

from . import catalog, llm, raw
from .graph_seed import q
from .summarize import summaries

PROMPT_VERSION = "2026-11-28.1"
MAX_BLOCK_CHARS = 30000  # new material per page and call
_page_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

WRITER_SYSTEM = """You write and update one concept page of a university course wiki in Markdown. The wiki is
built only from the uploaded course material; every statement must come from the given material or the current page.
Page layout:
  # <label>
  <definition: 1-3 sentences>
  ## Key points
  ### <topic>            (one per aspect: intuition, definition / formula, algorithm, properties, pitfalls, examples)
  <short paragraphs, LaTeX in $...$ / $$...$$; end each paragraph with the slide link(s) it comes from>
  ## Related
  - <related concept labels from the given list, as plain text>
Rules: keep every point of the current page (with its slide links) unless the new material corrects it; merge the new
material into the fitting ### topics or add topics; never repeat the same point twice; keep slide links exactly as
given (Markdown links); no material, slide links or concepts that are not given. Output only the page."""


def pages():
    return raw.db()["wiki_pages"]


def history():
    return raw.db()["wiki_history"]


def save(page_id: str, kind: str, title: str, markdown: str, by: str, **fields) -> bool:
    """Write a page; the previous version goes to wiki_history. Returns False if nothing changed."""
    old = pages().find_one({"_id": page_id})
    if old and old.get("markdown") == markdown and all(old.get(k) == v for k, v in fields.items()):
        return False
    if old:
        history().insert_one({"page": page_id, "version": old.get("version", 1), "markdown": old.get("markdown"),
                              "updated_at": old.get("updated_at"), "updated_by": old.get("updated_by")})
    pages().update_one({"_id": page_id}, {"$set": {
        "kind": kind, "title": title, "markdown": markdown, "updated_at": datetime.now(UTC), "updated_by": by,
        "version": (old.get("version", 1) + 1) if old else 1, **fields}}, upsert=True)
    return True


# ---------- graph reads ----------

def breadcrumb(cid: str) -> list[dict]:
    rows = q("""MATCH p = (c:Concept {id: $c})-[:PART_OF*0..]->(r:Concept) WHERE NOT (r)-[:PART_OF]->()
                RETURN [n IN reverse(nodes(p)) | {id: n.id, label: n.label}] AS path""", c=cid)
    return rows[0]["path"] if rows else []


def concept_info(cid: str) -> dict | None:
    rows = q("""MATCH (c:Concept {id: $c})
                OPTIONAL MATCH (ch:Concept)-[:PART_OF]->(c)
                WITH c, collect(DISTINCT {id: ch.id, label: ch.label}) AS children
                OPTIONAL MATCH (c)-[:USES]->(u:Concept)
                WITH c, children, collect(DISTINCT {id: u.id, label: u.label}) AS uses
                OPTIONAL MATCH (b:Concept)-[:USES]->(c)
                WITH c, children, uses, collect(DISTINCT {id: b.id, label: b.label}) AS used_by
                OPTIONAL MATCH (s:Section)-[r:COVERS]->(c)
                RETURN c.label AS label, c.level AS level, c.definition AS definition, children, uses, used_by,
                       collect(DISTINCT {id: s.id, title: s.title, link: s.slide_link, role: r.role}) AS sections""",
             c=cid)
    if not rows:
        return None
    r = dict(rows[0])
    for k in ("children", "uses", "used_by", "sections"):
        r[k] = [x for x in r[k] if x.get("id")]
    return r


# ---------- concept pages ----------

def _links(items: list[dict]) -> str:
    return ", ".join(f"[{x['label']}](concept/{x['id']})" for x in sorted(items, key=lambda x: x["label"]))


def generated_concept_page(cid: str, info: dict) -> str:
    out = [f"# {info['label']}", "", info.get("definition") or ""]
    if info["children"]:
        out += ["", "## Contents", "", *[f"- [{c['label']}](concept/{c['id']})"
                                         for c in sorted(info["children"], key=lambda x: x["label"])]]
    covered = [s for s in info["sections"] if s["role"] == "primary"]
    if covered:
        out += ["", "## Taught in", "", *[f"- {s['title']}: {s['link']}" for s in sorted(covered, key=lambda x: x["id"])]]
    return "\n".join(out).strip() + "\n"


def related_section(info: dict) -> str:
    parts = []
    if info["uses"]:
        parts.append(f"- Uses: {_links(info['uses'])}")
    if info["used_by"]:
        parts.append(f"- Used by: {_links(info['used_by'])}")
    if info["children"]:
        parts.append(f"- Contains: {_links(info['children'])}")
    return "\n".join(parts)


def material(doc: dict, section_ids: set[str]) -> str:
    """Summary blocks of this document's sections that cover the concept (with their slide links)."""
    out = []
    for key, sec in sorted((doc.get("sections") or {}).items()):
        if f"{doc['_id']}#{key}" not in section_ids or sec.get("status") != "ok":
            continue
        for b in sec.get("blocks") or []:
            out.append(f"### {b['heading'] or sec['title']}\n{b['markdown']}\nSlide link: {b['slide_link']}")
    return "\n\n".join(out)[:MAX_BLOCK_CHARS]


def write_concept(cid: str, doc: dict, section_ids: set[str]) -> str | None:
    """Page-writer agent for one concept page. Returns "created" / "updated" / None."""
    info = concept_info(cid)
    if not info:
        return None
    new = material(doc, section_ids)
    page_id = f"concept/{cid}"
    with _page_locks[page_id]:
        old = pages().find_one({"_id": page_id}) or {}
        if not new:
            md = generated_concept_page(cid, info) if not old.get("written") else old["markdown"]
            written = bool(old.get("written"))
        else:
            related = ", ".join(sorted({x["label"] for x in info["uses"] + info["used_by"] + info["children"]}))
            prompt = (f"Concept: {info['label']} (level: {info['level']}). Definition in the graph: "
                      f"{info.get('definition') or '-'}\nPath: "
                      f"{' > '.join(x['label'] for x in breadcrumb(cid))}\nRelated concepts: {related or 'none'}\n\n"
                      f"Current page:\n{old['markdown'] if old.get('written') else '(none yet)'}\n\n"
                      f"New material from {doc['title']} ({doc['_id']}):\n{new}")
            try:
                md, _ = llm.call("wiki", f"{page_id}@{doc['_id']}", "summarize",
                                 [SystemMessage(WRITER_SYSTEM), HumanMessage(prompt)])
            except llm.ItemError as exc:
                print(f"  wiki {page_id}: {exc.status} ({exc})")
                return None
            md, written = md.strip() + "\n", True
        sources = sorted({s["id"] for s in info["sections"]})
        changed = save(page_id, "concept", info["label"], md, doc["_id"], breadcrumb=breadcrumb(cid),
                       sources=sources, links=[f"concept/{x['id']}" for x in info["children"] + info["uses"]],
                       level=info["level"], written=written, prompt_version=PROMPT_VERSION)
    if not changed:
        return None
    return "updated" if old else "created"


def refresh_generated_concept(cid: str, by: str) -> None:
    """Upper levels / concepts without written material: regenerate from the graph."""
    info = concept_info(cid)
    page_id = f"concept/{cid}"
    old = pages().find_one({"_id": page_id}, {"written": 1}) or {}
    if not info or old.get("written"):
        return
    save(page_id, "concept", info["label"], generated_concept_page(cid, info), by, breadcrumb=breadcrumb(cid),
         sources=sorted({s["id"] for s in info["sections"]}), links=[f"concept/{x['id']}" for x in info["children"]],
         level=info["level"], written=False)


# ---------- generated pages ----------

def document_page(doc_id: str, cat: catalog.Catalog) -> None:
    doc = summaries().find_one({"_id": doc_id})
    if not doc:
        return
    covers = defaultdict(list)
    for r in q("""MATCH (:Document {id: $d})-[:HAS_SECTION]->(s:Section)-[r:COVERS {role: 'primary'}]->(c:Concept)
                  RETURN s.id AS s, c.id AS id, c.label AS label""", d=doc_id):
        covers[r["s"]].append({"id": r["id"], "label": r["label"]})
    course = cat.courses[doc["course"]]
    kind = {"lecture": f"Lecture {doc.get('no')}", "exercise": "Exercise", "reading": "Reading"}[doc["kind"]]
    out = [f"# {course.label} {kind}: {doc['title']}", "", f"Course: [{course.title}](course/{course.id})", ""]
    for key, sec in sorted((doc.get("sections") or {}).items()):
        if sec.get("status") != "ok":
            continue
        out += [f"## {sec['title']}", "", sec.get("slide_link", "")]
        if c := covers.get(f"{doc_id}#{key}"):
            out += ["", f"Concepts: {_links(c)}"]
        out += ["", sec["markdown"], ""]
    links = sorted({f"concept/{c['id']}" for v in covers.values() for c in v})
    save(f"lecture/{doc_id}", "lecture", f"{course.label} {kind}: {doc['title']}", "\n".join(out).strip() + "\n",
         doc_id, course=course.id, doc_kind=doc["kind"], sources=[doc_id], links=links)


def course_page(course_id: str, cat: catalog.Catalog, by: str) -> None:
    course = cat.courses[course_id]
    docs = list(raw.documents().find({"course": course_id}, {"kind": 1, "no": 1, "title": 1, "sections": 1}))
    field = q("MATCH (:Course {id: $c})-[:IN_FIELD]->(f:Concept) RETURN f.id AS id, f.label AS label", c=course_id)
    out = [f"# {course.title} ({course.label})", ""]
    if field:
        out += [f"Field: [{field[0]['label']}](concept/{field[0]['id']})", ""]
    for kind, head in (("lecture", "Lectures"), ("exercise", "Exercises"), ("reading", "Additional reading")):
        rows = [d for d in docs if d["kind"] == kind]
        if not rows:
            continue
        out += [f"## {head}", ""]
        for d in sorted(rows, key=lambda d: [int(x) if x.isdigit() else x for x in str(d["no"]).split(".")]):
            name = f"{d['no']}. {d['title']}" if kind == "lecture" else d["title"]
            secs = "; ".join(s["title"] for s in d.get("sections") or []) if kind == "lecture" else ""
            out.append(f"- [{name}](lecture/{d['_id']})" + (f" — {secs}" if secs else ""))
        out.append("")
    save(f"course/{course_id}", "course", course.title, "\n".join(out).strip() + "\n", by, course=course_id,
         links=[f"lecture/{d['_id']}" for d in docs])


def glossary_page(by: str) -> None:
    rows = q("""MATCH (t:Term) OPTIONAL MATCH (t)-[:DEFINED_IN]->(s:Section)
                OPTIONAL MATCH (t)-[:ABOUT]->(c:Concept)
                RETURN t.name AS name, t.aliases AS aliases, t.definition AS definition,
                       collect(DISTINCT s.slide_link) AS links, collect(DISTINCT {id: c.id, label: c.label}) AS concepts
                ORDER BY toLower(t.name)""")
    out = ["# Glossary", ""]
    for r in rows:
        alias = f" ({', '.join(r['aliases'])})" if r["aliases"] else ""
        cs = [c for c in r["concepts"] if c.get("id")]
        out.append(f"- **{r['name']}**{alias}: {r['definition']}"
                   + (f" → {_links(cs)}" if cs else "") + (f" {' '.join(r['links'][:3])}" if r["links"] else ""))
    save("glossary", "glossary", "Glossary", "\n".join(out).strip() + "\n", by)


# ---------- per document ----------

def update(doc_id: str, cat: catalog.Catalog, concepts_result: dict | None, pool: ThreadPoolExecutor | None = None
           ) -> dict:
    """Update the wiki after a document's concepts are in the graph. Returns {created: [...], updated: [...]}."""
    doc = summaries().find_one({"_id": doc_id})
    if not doc:
        return {"created": [], "updated": []}
    covers = (concepts_result or {}).get("covers")
    if covers is None:  # concepts not rerun: read this document's COVERS from the graph
        covers = [{"s": r["s"], "c": r["c"], "role": r["role"]} for r in q(
            """MATCH (:Document {id: $d})-[:HAS_SECTION]->(s:Section)-[r:COVERS]->(c:Concept)
               RETURN s.id AS s, c.id AS c, r.role AS role""", d=doc_id)]
    by_concept: dict[str, set[str]] = defaultdict(set)
    for c in covers:
        if c["role"] == "primary":
            by_concept[c["c"]].add(c["s"])
    new_ids = set((concepts_result or {}).get("new_ids") or [])
    targets = sorted(set(by_concept) | new_ids)
    jobs = [(cid, doc, by_concept.get(cid, set())) for cid in targets]
    results = list(pool.map(lambda a: write_concept(*a), jobs) if pool else (write_concept(*a) for a in jobs))
    # upper levels on the path of touched concepts (incl. root-agent nodes) get regenerated pages
    uppers = {x["id"] for cid in targets for x in breadcrumb(cid)[:-1]}
    for r in q("MATCH (c:Concept) WHERE NOT (c)<-[:COVERS]-() RETURN c.id AS id"):
        uppers.add(r["id"])
    for cid in sorted(uppers - set(targets)):
        refresh_generated_concept(cid, doc_id)
    document_page(doc_id, cat)
    course_page(doc["course"], cat, doc_id)
    glossary_page(doc_id)
    created = [f"concept/{c}" for c, r in zip(targets, results) if r == "created"]
    updated = [f"concept/{c}" for c, r in zip(targets, results) if r == "updated"]
    return {"created": created, "updated": updated}
