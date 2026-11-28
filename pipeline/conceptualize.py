"""(3) Graph DB, part 2 (LLM): map each section summary onto the wiki concepts (closed vocabulary of tree.txt ids).

    (:Section)-[:COVERS {source:"llm", role, model, prompt_version}]->(:Concept)
    (:ProposedConcept {label, rationale})-[:PROPOSED_UNDER]->(:Concept)   new concepts for review, never auto-merged

Each Section stores the fingerprint of the summary it was mapped from; unchanged sections are skipped on rerun.
"""

import hashlib
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from . import catalog, llm, work
from .graph_seed import q
from .summarize import summaries

PROMPT_VERSION = "2026-11-28.1"

SYSTEM = """You map one lecture section of a machine learning course onto the concepts of a wiki.
You get the list of allowed concept ids (with label and parent) and the section summary.
- links: every concept the section explains. role "primary" = the section teaches it in depth (definitions, formulas,
  algorithm); role "mentioned" = used or referred to, but not explained. Use only ids from the list.
  Prefer the most specific fitting id; do not add a parent just because a child fits.
- proposals: at most 3 important concepts of this section that have no fitting id, each with the closest parent id.
  Leave empty if everything fits."""


def _schema(cat: catalog.Catalog):
    ids = sorted(cat.nodes)
    ConceptId = Enum("ConceptId", {i: i for i in ids}, type=str)
    Role = Enum("Role", {"primary": "primary", "mentioned": "mentioned"}, type=str)

    class Link(BaseModel):
        model_config = ConfigDict(extra="forbid")
        concept_id: ConceptId
        role: Role

    class Proposal(BaseModel):
        model_config = ConfigDict(extra="forbid")
        label: str
        parent_id: ConceptId
        rationale: str = Field(description="one sentence")

    class SectionConcepts(BaseModel):
        model_config = ConfigDict(extra="forbid")
        links: list[Link]
        proposals: list[Proposal]

    return SectionConcepts


def _vocabulary(cat: catalog.Catalog) -> str:
    return "\n".join(f"{n.id}: {n.label} (under {n.parent or 'root'})" for n in cat.nodes.values())


def fingerprint(section_fp: str, model: str) -> str:
    return hashlib.sha1(f"{section_fp}|{PROMPT_VERSION}|{model}".encode()).hexdigest()


def plan(lectures: list[catalog.Lecture], force: bool = False) -> list[tuple[str, list[dict]]]:
    """[(lecture_id, [section dicts to (re)map])] for sections whose summary is ok and changed since the last mapping."""
    model = llm.provider().model_id("conceptualize")
    done = {r["id"]: r["fp"] for r in q("MATCH (s:Section) RETURN s.id AS id, s.concept_fp AS fp")}
    out = []
    for lec in lectures:
        doc = summaries().find_one({"_id": lec.id}, {"sections": 1}) or {}
        todo = []
        for key, sec in sorted((doc.get("sections") or {}).items()):
            sid = f"{lec.id}#{key}"
            if sec.get("status") != "ok" or sid not in done:
                continue
            if force or done[sid] != fingerprint(sec["fingerprint"], model):
                todo.append({"id": sid, **sec})
        if todo:
            out.append((lec.id, todo))
    return out


def _worker(cat: catalog.Catalog):
    schema, vocab = _schema(cat), _vocabulary(cat)
    model = llm.provider().model_id("conceptualize")
    marker = llm.provider().cache_marker()

    def work_one(item, stop) -> None:
        lecture_id, sections = item
        lec = cat.lecture(lecture_id)
        for sec in sections:
            if stop.is_set():
                return
            content = [{"type": "text", "text": f"Allowed concept ids:\n{vocab}"}, *([marker] if marker else []),
                       {"type": "text", "text": f"Lecture {lec.no}: {lec.title}\nSection: {sec['title']}\n\n{sec['markdown']}"}]
            try:
                res, _ = llm.call_structured("conceptualize", sec["id"], "conceptualize", schema,
                                             [("system", SYSTEM), ("human", content)])
            except llm.ItemError as exc:
                print(f"  {sec['id']}: {exc.status} ({exc})")
                continue
            links = {}
            for link in res.links:  # dedupe; primary wins
                cid, role = link.concept_id.value, link.role.value
                links[cid] = "primary" if "primary" in (role, links.get(cid)) else role
            q("""MATCH (s:Section {id: $sid})
                 OPTIONAL MATCH (s)-[old:COVERS {source: 'llm'}]->() DELETE old
                 WITH DISTINCT s
                 OPTIONAL MATCH (s)<-[:FROM_SECTION]-(p:ProposedConcept) DETACH DELETE p
                 WITH DISTINCT s
                 UNWIND $links AS l MATCH (c:Concept {id: l.id})
                 MERGE (s)-[r:COVERS {source: 'llm'}]->(c) SET r.role = l.role, r.model = $model, r.prompt_version = $pv""",
              sid=sec["id"], links=[{"id": k, "role": v} for k, v in links.items()], model=model, pv=PROMPT_VERSION)
            q("""MATCH (s:Section {id: $sid})
                 UNWIND $props AS p MATCH (c:Concept {id: p.parent})
                 CREATE (x:ProposedConcept {label: p.label, rationale: p.rationale, model: $model})
                 CREATE (x)-[:PROPOSED_UNDER]->(c) CREATE (x)-[:FROM_SECTION]->(s)""",
              sid=sec["id"], model=model,
              props=[{"label": p.label, "parent": p.parent_id.value, "rationale": p.rationale} for p in res.proposals])
            q("MATCH (s:Section {id: $sid}) SET s.concept_fp = $fp", sid=sec["id"], fp=fingerprint(sec["fingerprint"], model))
            print(f"  {sec['id']} {sec['title']}: {len(links)} concepts, {len(res.proposals)} proposals")

    return work_one


def run(pending, cat: catalog.Catalog, concurrency: int = 2) -> None:
    work.run_items(pending, _worker(cat), concurrency)
