"""(3) Graph DB, part 3 (LLM): general concepts per lecture, close to the wiki's data model.

One text-only call per lecture / reading document (input: its section summaries) collects
    terms         glossary terms in the wiki's format (term, aliases, definition), matched to the wiki glossary
    uses          model -> concept relations, like the wiki's `uses:` frontmatter / concept matrix
    new_concepts  concepts the wiki tree does not have yet, with their proposed parent (review only)

Graph:
    (:Term {key, name, aliases, definition, known, wiki_definition})-[:DEFINED_IN {definition, doc}]->(:Section)
    (:Term)-[:ABOUT]->(:Concept)
    (:Concept)-[:USES {source:"llm", doc}]->(:Concept)                  next to USES {source:"wiki"} from the seed
    (:ProposedConcept {label, kind, rationale})-[:PROPOSED_UNDER]->(:Concept), -[:FROM_DOCUMENT]->(:Document)
A rerun replaces everything this document wrote before; the Document stores a fingerprint of its summaries.
"""

import hashlib
from enum import Enum

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from . import catalog, llm, work
from .graph_seed import q
from .summarize import summaries

PROMPT_VERSION = "2026-11-29.1"
KINDS = ("lecture", "reading")  # where concepts are taught; exercises only apply them
MAX_TERMS = 20  # output length is what costs time (~250 tokens/s)

SYSTEM = """You extend the concept graph of a machine learning course wiki from one lecture's notes.
Return three lists:
- terms: up to {max_terms} technical terms and symbols this lecture defines or relies on that a student needs a
  definition for (e.g. "Validation set", "Voronoi tessellation", "Indicator function"). Use the wiki glossary's name
  when the term is already in it. definition: one or two sentences in the wiki glossary's style, correct and
  self-contained, based on the lecture. section: the index of the section that defines or first uses it.
  concept_id: the wiki concept it belongs to, or "none".
- uses: which models / methods of the wiki tree (model_id) rely on which concepts (concept_id), as taught in this
  lecture (e.g. knn uses dist). Only relations the lecture states or clearly shows.
- new_concepts: at most 5 important models or concepts of this lecture that the wiki has no id for; kind "tree" for
  a model / method (parent = the model family it is a kind of), "concept" for a concept (parent = its concept group).
  Leave empty if everything fits. Never propose something that exists under another name.
Choose ids by their label, never by how the id looks (e.g. "dist" is Probability Distributions, not distances)."""


def _schema(cat: catalog.Catalog):
    tree_ids = sorted(n.id for n in cat.nodes.values() if n.kind == "tree")
    concept_ids = sorted(n.id for n in cat.nodes.values() if n.kind in ("concept", "group"))
    TreeId = Enum("TreeId", {i: i for i in tree_ids}, type=str)
    ConceptId = Enum("ConceptId", {i: i for i in concept_ids}, type=str)
    AnyId = Enum("AnyId", {i: i for i in sorted(cat.nodes)}, type=str)
    AnyIdOrNone = Enum("AnyIdOrNone", {i: i for i in ["none", *sorted(cat.nodes)]}, type=str)
    Kind = Enum("Kind", {"tree": "tree", "concept": "concept"}, type=str)

    class Term(BaseModel):
        model_config = ConfigDict(extra="forbid")
        term: str
        aliases: list[str]
        definition: str
        section: int
        concept_id: AnyIdOrNone

    class Uses(BaseModel):
        model_config = ConfigDict(extra="forbid")
        model_id: TreeId
        concept_id: ConceptId

    class NewConcept(BaseModel):
        model_config = ConfigDict(extra="forbid")
        label: str
        kind: Kind
        parent_id: AnyId
        rationale: str

    class LectureConcepts(BaseModel):
        model_config = ConfigDict(extra="forbid")
        terms: list[Term]
        uses: list[Uses]
        new_concepts: list[NewConcept]

    return LectureConcepts


def vocabulary(cat: catalog.Catalog) -> str:
    lines = ["Wiki ids (id: label, kind, parent):"]
    lines += [f"{n.id}: {n.label}, {n.kind}, under {n.parent or 'root'}" for n in cat.nodes.values()]
    lines.append("\nWiki glossary terms (name only): " + "; ".join(t.term for t in cat.glossary))
    return "\n".join(lines)


def glossary_index(cat: catalog.Catalog) -> dict[str, catalog.GlossaryTerm]:
    index = {}
    for t in cat.glossary:
        for name in [t.term, *t.aliases]:
            index.setdefault(catalog.term_key(name), t)
    return index


def fingerprint(doc: dict, model: str) -> str:
    fps = sorted(f"{k}:{s.get('fingerprint')}" for k, s in (doc.get("sections") or {}).items() if s.get("status") == "ok")
    return hashlib.sha1(f"{'|'.join(fps)}|{PROMPT_VERSION}|{model}".encode()).hexdigest()


def plan(docs: list[catalog.Document], force: bool = False) -> list[dict]:
    model = llm.provider().model_id("conceptualize")
    done = {r["id"]: r["fp"] for r in q("MATCH (d:Document) RETURN d.id AS id, d.concepts_fp AS fp")}
    out = []
    for d in docs:
        if d.kind not in KINDS or d.id not in done:
            continue
        doc = summaries().find_one({"_id": d.id})
        if not doc or not any(s.get("status") == "ok" for s in (doc.get("sections") or {}).values()):
            continue
        if force or done[d.id] != fingerprint(doc, model):
            out.append(doc)
    return out


def lecture_text(doc: dict) -> str:
    parts = []
    for key, s in sorted((doc.get("sections") or {}).items()):
        if s.get("status") == "ok":
            parts.append(f"## Section {int(key)}: {s['title']}\n\n{s['markdown']}")
    return f"# {doc['title']}\n\n" + "\n\n".join(parts)


def resolve_terms(terms: list[dict], doc_id: str, sections: set[int], index: dict) -> list[dict]:
    """Normalize, match to the wiki glossary, drop invalid sections, merge duplicates (pure, tested)."""
    out: dict[str, dict] = {}
    for t in terms:
        names = [t["term"], *t["aliases"]]
        known = next((index[catalog.term_key(n)] for n in names if catalog.term_key(n) in index), None)
        key = catalog.term_key(known.term if known else t["term"])
        if not key or key in out:
            continue
        section = t["section"] if t["section"] in sections else min(sections)
        out[key] = {
            "key": key, "name": known.term if known else t["term"].strip(),
            "aliases": sorted({a.strip() for a in names if a.strip() and catalog.term_key(a) != key}),
            "definition": t["definition"].strip(), "known": known is not None,
            "wiki_definition": known.definition if known else None,
            "section_id": f"{doc_id}#{section:02d}",
            "concept_id": None if t["concept_id"] == "none" else t["concept_id"],
        }
    return list(out.values())


def _worker(cat: catalog.Catalog):
    schema, vocab, index = _schema(cat), vocabulary(cat), glossary_index(cat)
    model = llm.provider().model_id("conceptualize")
    marker = llm.provider().cache_marker()
    system = SYSTEM.format(max_terms=MAX_TERMS)

    def work_one(doc: dict, stop) -> None:
        if stop.is_set():
            return
        content = [{"type": "text", "text": vocab}, *([marker] if marker else []),
                   {"type": "text", "text": lecture_text(doc)}]
        try:
            res, _ = llm.call_structured("concepts", doc["_id"], "conceptualize", schema,
                                         [SystemMessage(system), HumanMessage(content)], max_tokens=8000)
        except llm.ItemError as exc:
            print(f"  {doc['_id']}: {exc.status} ({exc})")
            return
        sections = {int(k) for k, s in (doc.get("sections") or {}).items() if s.get("status") == "ok"}
        terms = resolve_terms([t.model_dump(mode="json") for t in res.terms], doc["_id"], sections, index)
        uses = sorted({(u.model_id.value, u.concept_id.value) for u in res.uses})
        new = [n.model_dump(mode="json") for n in res.new_concepts if catalog.term_key(n.label) not in index]
        did = doc["_id"]
        # replace what this document wrote before
        q("MATCH ()-[r:DEFINED_IN {doc: $d}]->() DELETE r", d=did)
        q("MATCH ()-[r:USES {source: 'llm', doc: $d}]->() DELETE r", d=did)
        q("MATCH (p:ProposedConcept)-[:FROM_DOCUMENT]->(:Document {id: $d}) DETACH DELETE p", d=did)
        q("""UNWIND $terms AS t
             MERGE (x:Term {key: t.key})
             ON CREATE SET x.name = t.name, x.definition = t.definition
             SET x.known = t.known, x.wiki_definition = t.wiki_definition,
                 x.aliases = [a IN coalesce(x.aliases, []) WHERE NOT a IN t.aliases] + t.aliases
             WITH x, t MATCH (s:Section {id: t.section_id})
             MERGE (x)-[r:DEFINED_IN {doc: $d}]->(s) SET r.definition = t.definition
             WITH x, t WHERE t.concept_id IS NOT NULL
             MATCH (c:Concept {id: t.concept_id}) MERGE (x)-[:ABOUT]->(c)""", terms=terms, d=did)
        q("""UNWIND $uses AS u MATCH (a:Concept {id: u[0]}), (b:Concept {id: u[1]})
             MERGE (a)-[r:USES {source: 'llm', doc: $d}]->(b) SET r.model = $model""", uses=uses, d=did, model=model)
        q("""UNWIND $new AS n MATCH (c:Concept {id: n.parent_id}), (d:Document {id: $d})
             CREATE (p:ProposedConcept {label: n.label, kind: n.kind, rationale: n.rationale, model: $model})
             CREATE (p)-[:PROPOSED_UNDER]->(c) CREATE (p)-[:FROM_DOCUMENT]->(d)""", new=new, d=did, model=model)
        q("MATCH (d:Document {id: $d}) SET d.concepts_fp = $fp", d=did, fp=fingerprint(doc, model))
        known = sum(1 for t in terms if t["known"])
        print(f"  {did}: {len(terms)} terms ({known} in the wiki glossary), {len(uses)} uses, {len(new)} new concepts")

    return work_one


def run(pending: list[dict], cat: catalog.Catalog, concurrency: int = 2) -> None:
    work.run_items(pending, _worker(cat), concurrency)
