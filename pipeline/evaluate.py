"""Checks of the wiki (python -m pipeline eval), no LLM. Results are printed and stored in MongoDB `eval_runs`.

- summaries: balanced $ / $$, empty / very short sections, page tags and ranges, duplicate headings across sections
- graph:     a single root, no concept without parent (except the root), no duplicate labels, every child below its
             parent's level, every section of a document covers at least one concept
- pages:     every concept covered as primary has a page; every lecture has a lecture page
"""

import re
from collections import Counter
from datetime import UTC, datetime

from . import catalog, runs
from .concepts import LEVELS
from .graph_seed import q
from .summarize import summaries
from .wiki import pages


def checks(doc: dict) -> list[str]:
    problems = []
    for key, s in sorted((doc.get("sections") or {}).items()):
        md = s.get("markdown") or ""
        if s.get("status") != "ok":
            problems.append(f"§{key}: status {s.get('status')}")
            continue
        if len(md) < 200:
            problems.append(f"§{key}: summary very short ({len(md)} chars)")
        display = md.count("$$")
        inline = len(re.findall(r"(?<!\$)\$(?!\$)", md))
        if display % 2 or inline % 2:
            problems.append(f"§{key}: unbalanced math delimiters ($$: {display}, $: {inline})")
        if not (1 <= s["start"] <= s["end"] <= doc.get("pages", s["end"])):
            problems.append(f"§{key}: page range {s['start']}–{s['end']} outside 1–{doc.get('pages')}")
        blocks = s.get("blocks") or []
        untagged = sum(1 for b in blocks if not b.get("tagged"))
        if blocks and untagged:
            problems.append(f"§{key}: {untagged} of {len(blocks)} blocks without page tag")
        outside = [b["heading"] for b in blocks if not s["start"] <= b["start"] <= b["end"] <= s["end"]]
        if outside:
            problems.append(f"§{key}: blocks outside the section pages: {', '.join(outside[:3])}")
    # drift: the same heading in two sections usually means content was summarized twice
    seen: dict[str, str] = {}
    for key, s in sorted((doc.get("sections") or {}).items()):
        for b in s.get("blocks") or []:
            h = b["heading"].lower()
            if h and h in seen and seen[h] != key:
                problems.append(f"§{key}: heading '{b['heading']}' also in §{seen[h]} (possible duplicate content)")
            seen.setdefault(h, key)
    return problems


def graph_checks() -> list[str]:
    problems = []
    tops = [r["label"] for r in q("MATCH (c:Concept) WHERE NOT (c)-[:PART_OF]->() RETURN c.label AS label")]
    if len(tops) != 1:
        problems.append(f"{len(tops)} top nodes instead of 1: {', '.join(sorted(tops)[:8])}")
    labels = Counter(catalog.term_key(r["label"]) for r in q("MATCH (c:Concept) RETURN c.label AS label"))
    dups = [k for k, n in labels.items() if n > 1]
    if dups:
        problems.append(f"duplicate concept labels: {', '.join(dups[:8])}")
    rank = {lv: i for i, lv in enumerate(LEVELS)}
    for r in q("MATCH (c:Concept)-[:PART_OF]->(p:Concept) RETURN c.label AS c, c.level AS cl, p.label AS p, p.level AS pl"):
        if rank.get(r["cl"], 9) < rank.get(r["pl"], 9):
            problems.append(f"'{r['c']}' ({r['cl']}) below '{r['p']}' ({r['pl']})")
    for r in q("""MATCH (d:Document)-[:HAS_SECTION]->(s:Section) WHERE NOT (s)-[:COVERS]->()
                  RETURN d.id AS d, count(s) AS n"""):
        problems.append(f"{r['d']}: {r['n']} sections without concepts")
    return problems


def page_checks() -> list[str]:
    have = {p["_id"] for p in pages().find({}, {"_id": 1})}
    problems = [f"concept/{r['id']}: no page" for r in q(
        "MATCH (:Section)-[:COVERS {role: 'primary'}]->(c:Concept) RETURN DISTINCT c.id AS id")
        if f"concept/{r['id']}" not in have]
    problems += [f"lecture/{r['id']}: no page" for r in q("MATCH (d:Document) RETURN d.id AS id")
                 if f"lecture/{r['id']}" not in have]
    return problems


def document_checks(doc_id: str) -> dict:
    """Checks for one document, run by the worker after its wiki pages: its summaries, its part of the graph and
    its pages, plus the global graph checks (a new upload can break the single root). Stored in `eval_runs`."""
    doc = summaries().find_one({"_id": doc_id}) or {}
    summary = checks(doc) if doc else ["no summary"]
    graph = [f"§{r['s'].split('#')[-1]}: section covers no concept" for r in q(
        """MATCH (:Document {id: $d})-[:HAS_SECTION]->(s:Section) WHERE NOT (s)-[:COVERS]->() RETURN s.id AS s""",
        d=doc_id)]
    graph += [p for p in graph_checks() if "sections without concepts" not in p]
    have = {p["_id"] for p in pages().find({}, {"_id": 1})}
    page = [f"lecture/{doc_id}: no page"] if f"lecture/{doc_id}" not in have else []
    page += [f"concept/{r['id']}: no page" for r in q(
        """MATCH (:Document {id: $d})-[:HAS_SECTION]->(:Section)-[:COVERS {role: 'primary'}]->(c:Concept)
           RETURN DISTINCT c.id AS id""", d=doc_id) if f"concept/{r['id']}" not in have]
    res = {"doc": doc_id, "checks": summary, "graph": graph, "pages": page,
           "issues": len(summary) + len(graph) + len(page)}
    runs.db()["eval_runs"].insert_one({"run_id": runs.RUN_ID, "at": datetime.now(UTC), "scope": "document", **res})
    return res


def run(docs: list[catalog.Document], cat: catalog.Catalog) -> None:
    results = []
    for d in docs:
        doc = summaries().find_one({"_id": d.id})
        if not doc:
            continue
        res = {"doc": d.id, "kind": d.kind, "checks": checks(doc)}
        results.append(res)
        print(f"  {d.id}: {len(res['checks'])} summary issues")
        for p in res["checks"][:5]:
            print(f"      {p}")
    graph, page = graph_checks(), page_checks()
    n = q("MATCH (c:Concept) RETURN count(c) AS n")[0]["n"]
    print(f"  graph: {n} concepts, {len(graph)} issues")
    for p in graph[:15]:
        print(f"      {p}")
    print(f"  pages: {pages().count_documents({})} pages, {len(page)} issues")
    for p in page[:15]:
        print(f"      {p}")
    runs.db()["eval_runs"].insert_one({"run_id": runs.RUN_ID, "at": datetime.now(UTC), "results": results,
                                       "graph": graph, "pages": page})
