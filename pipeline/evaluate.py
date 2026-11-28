"""Evaluation against the wiki (python -m pipeline eval). Results are printed and stored in MongoDB `eval_runs`.

- concepts: LLM COVERS edges vs the wiki's own slide links (COVERS source "wiki") -> precision / recall / F1 per document
- uses / terms: LLM `uses` vs the wiki's `uses:` frontmatter for the same models; glossary terms found / in the wiki
- checks:   deterministic checks of the summaries (balanced $ / $$, empty sections, slide links inside the page range)
- judge:    (--judge, LLM) wiki key points citing the same pages vs the summary -> missing / contradicted statements
"""

import re
from datetime import UTC, datetime

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from . import catalog, llm, runs
from .graph_seed import q
from .summarize import summaries

JUDGE_SYSTEM = """You check a lecture summary against curated wiki key points about the same slides.
- missing: key points (definitions, formulas, results) that the summary does not contain at all.
- contradicted: statements in the summary that contradict the key points or are scientifically wrong.
Quote briefly. Empty lists if everything is fine. Different wording or notation is not an error."""


class Judgement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    missing: list[str]
    contradicted: list[str]


def concept_scores(doc_id: str) -> dict | None:
    rows = q("""MATCH (:Document {id: $id})-[:HAS_SECTION]->(:Section)-[r:COVERS]->(c:Concept)
                RETURN r.source AS source, collect(DISTINCT c.id) AS ids""", id=doc_id)
    by = {r["source"]: set(r["ids"]) for r in rows}
    gold, pred = by.get("wiki", set()), by.get("llm", set())
    if not gold or not pred:
        return None
    tp = len(gold & pred)
    p, r = tp / len(pred), tp / len(gold)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if tp else 0.0,
            "missed": sorted(gold - pred), "extra": sorted(pred - gold)}


def uses_scores(doc_id: str, cat: catalog.Catalog) -> dict | None:
    """LLM `uses` of this document vs the wiki's `uses:` for the same models."""
    rows = q("MATCH (a:Concept)-[:USES {source: 'llm', doc: $d}]->(b:Concept) RETURN a.id AS a, b.id AS b", d=doc_id)
    pred = {(r["a"], r["b"]) for r in rows}
    models = {a for a, _ in pred}
    gold = {(m, u) for m in models for u in cat.method_meta.get(m, {}).get("uses", [])}
    if not pred or not gold:
        return None
    tp = len(pred & gold)
    return {"precision": round(tp / len(pred), 3), "recall": round(tp / len(gold), 3),
            "missed": sorted(f"{a}->{b}" for a, b in gold - pred), "extra": sorted(f"{a}->{b}" for a, b in pred - gold)}


def term_stats(doc_id: str) -> dict:
    rows = q("""MATCH (t:Term)-[:DEFINED_IN {doc: $d}]->() RETURN count(DISTINCT t) AS n,
                count(DISTINCT CASE WHEN t.known THEN t END) AS known""", d=doc_id)
    return {"terms": rows[0]["n"], "in_wiki_glossary": rows[0]["known"]} if rows else {"terms": 0, "in_wiki_glossary": 0}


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


def judge(doc: dict, cat: catalog.Catalog) -> list[dict]:
    out = []
    path = doc.get("pdf_path")
    for key, s in sorted((doc.get("sections") or {}).items()):
        pages = set(range(s["start"], s["end"] + 1))
        points = [g.text for g in cat.gold if g.path == path and g.pages & pages]
        if s.get("status") != "ok" or not points:
            continue
        content = "Wiki key points:\n\n" + "\n\n".join(dict.fromkeys(points)) + f"\n\nSummary:\n\n{s['markdown']}"
        try:
            res, _ = llm.call_structured("eval", f"{doc['_id']}#{key}", "judge", Judgement,
                                         [SystemMessage(JUDGE_SYSTEM), HumanMessage(content)])
        except llm.ItemError as exc:
            out.append({"section": key, "error": str(exc)})
            continue
        out.append({"section": key, "missing": res.missing, "contradicted": res.contradicted})
    return out


def run(docs: list[catalog.Document], cat: catalog.Catalog, with_judge: bool = False) -> None:
    results = []
    for d in docs:
        doc = summaries().find_one({"_id": d.id})
        if not doc:
            continue
        res = {"doc": d.id, "kind": d.kind, "concepts": concept_scores(d.id), "uses": uses_scores(d.id, cat),
               "terms": term_stats(d.id), "checks": checks(doc)}
        if with_judge:
            res["judge"] = judge(doc, cat)
        results.append(res)
        c = res["concepts"]
        line = f"  {d.id}: " + (f"concepts P {c['precision']:.2f} R {c['recall']:.2f} F1 {c['f1']:.2f}" if c
                                 else "concepts: no wiki gold or no LLM edges")
        if res["uses"]:
            line += f", uses P {res['uses']['precision']:.2f} R {res['uses']['recall']:.2f}"
        line += f", {res['terms']['terms']} terms ({res['terms']['in_wiki_glossary']} in glossary)"
        line += f", {len(res['checks'])} check issues"
        if with_judge:
            line += (f", judge: {sum(len(j.get('missing', [])) for j in res['judge'])} missing,"
                     f" {sum(len(j.get('contradicted', [])) for j in res['judge'])} contradicted")
        print(line)
        for p in res["checks"][:5]:
            print(f"      {p}")
        if c and c["missed"]:
            print(f"      missed: {', '.join(c['missed'])}")
    scored = [r["concepts"] for r in results if r["concepts"]]
    if scored:
        print(f"  mean F1 {sum(s['f1'] for s in scored) / len(scored):.2f} over {len(scored)} documents")
    runs.db()["eval_runs"].insert_one({"run_id": runs.RUN_ID, "at": datetime.now(UTC), "results": results})
