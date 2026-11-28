"""(3) Graph DB (LLM): the concept graph grows with every document — nothing is seeded from outside.

Concept agent, one call per document after its summaries. Input: the current concept graph (id, label, level,
parent), the glossary terms already in the wiki and the document's section summaries. Output:
    new_concepts  what the document teaches that the graph does not have yet, placed under an existing concept or
                  another new one (levels field > area > topic > concept); a new field when the document belongs to a
                  discipline the graph does not have yet (exercises never create concepts)
    sections      per section the concepts it covers (primary / mentioned)
    terms         glossary terms with definitions (matched to the terms already in the wiki)
    uses          method / model -> concept it relies on
Concept calls of the same course run one after another, so lecture 3 sees what lecture 2 created. A course's first
concept call (the one that finds or creates its field) runs alone, so parallel courses never create competing fields
for the same discipline.

Root agent: whenever the graph has more than one top node (e.g. "Machine Learning" and then "Databases"), a short
text-only call creates the common upper level(s) ("Computer Science") until there is a single root.

Graph:
    (:Concept {id, label, level, definition, source:"llm", created_by})-[:PART_OF]->(:Concept)
    (:Section)-[:COVERS {role, doc}]->(:Concept)
    (:Concept)-[:USES {doc}]->(:Concept)
    (:Concept)-[:RELATED {kind: extends|special_case_of|alternative_to|combines|compared_with, label, doc}]->(:Concept)
    (:Term {key, name, aliases, definition})-[:DEFINED_IN {definition, doc}]->(:Section), (:Term)-[:ABOUT]->(:Concept)
    (:Course)-[:IN_FIELD]->(:Concept)
A rerun replaces what this document wrote (COVERS, DEFINED_IN, USES); concepts stay (other documents may use them).
"""

import contextlib
import hashlib
import threading
from collections import Counter, defaultdict
from enum import Enum

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from . import catalog, llm, work
from .graph_seed import q, section_id
from .summarize import summaries

PROMPT_VERSION = "2026-11-28.4"
MAX_NEW = 25
MAX_TERMS = 20
LEVELS = ("field", "area", "topic", "concept")

_course_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_root_lock = threading.Lock()
_field_lock = threading.Lock()  # a course's first concept call (where it finds or creates its field) runs alone

SYSTEM = """You maintain the concept graph of a university course wiki that is built only from uploaded course
material. The graph is a hierarchy with these levels:
- field: a broad discipline (e.g. "Machine Learning", "Databases")
- area: a major sub-area of a field (e.g. "Deep Learning", "Query Languages")
- topic: a group of related methods or ideas (e.g. "Linear Models", "Normalization")
- concept: one model, method, algorithm or idea (e.g. "k-Nearest Neighbors", "Third Normal Form")
Rules:
- Refer to concepts that are already in the graph by their id. Choose ids by their label, never by how the id looks.
- new_concepts: what this document teaches that the graph does not have under any name (never duplicate an existing
  concept, also not with a different wording). At most {max_new}. parent = the id of an existing concept or the exact
  label of another new concept from your list; a child is always one or more levels below its parent. If the document
  belongs to a field the graph does not have yet, create that field (parent "") and the areas / topics needed below it.
  A sub-discipline of an existing field is not a new field: create it as an area below that field (e.g. "Deep
  Learning" below "Machine Learning"); create a new field only for a separate discipline (e.g. "Databases" next to
  "Machine Learning").
  Put each concept under the most specific fitting parent. Labels in English, as used in the field.
- sections: for every section index, the concepts it covers: primary = taught in depth (definitions, formulas,
  algorithm); mentioned = used or referred to. Use ids or labels of your new concepts.
- terms: up to {max_terms} technical terms or symbols a student needs a definition for; use the name of an existing
  glossary term when it is the same term. definition: one or two precise sentences based on the document.
  section: the index of the section that defines or first uses it; concept: id or new label it belongs to, or "".
- uses: which methods / models rely on which concepts (ids or new labels), only where the document states or shows it.
- related: other connections between two concepts that the document states or shows (ids or new labels), each with a
  kind: extends (a builds on / improves b), special_case_of (a is a special case of b), alternative_to (a and b solve
  the same task differently), combines (a combines b with something else), compared_with (the material contrasts
  them), and a short label (3-8 words, e.g. "adds skip connections to"). Not parent / child relations of the
  hierarchy and not `uses`."""

EXERCISE_RULE = """This document is an exercise sheet or exam: do not create concepts (new_concepts must be empty);
map its problems onto the existing concepts."""

READING_RULE = """This document is additional reading (book chapter, notes, publication) for a lecture: map every
section onto the existing concepts it explains: primary for every concept it defines, derives or explains in depth
(also when the graph already has it; this is what the reading adds to the wiki), mentioned for the rest. Every
section covers at least one concept. Create new concepts only for what the graph has under no name."""

ROOT_SYSTEM = """You keep the upper levels of the concept graph of a university course wiki consistent.
You get the current top nodes (no parent) and every field-level node with its parent and some children. Return:
- attach: nodes that belong below another existing node, e.g. a field that is a sub-discipline of another field
  ("Deep Learning" below "Machine Learning") or a top node below an existing node. child / parent = ids. This also
  moves a node that already has a parent. Only where the sub-discipline relation is standard in the field.
- parents: new upper nodes that group nodes which are separate disciplines, named as established disciplines (e.g.
  "Computer Science" above "Machine Learning" and "Databases"; "Mathematics" above "Linear Algebra"). children = ids of
  existing nodes or labels of other new parents. Reuse an existing node instead of creating a duplicate.
After your change exactly one top node must remain. Empty lists if everything is already consistent."""


class Level(str, Enum):
    field = "field"
    area = "area"
    topic = "topic"
    concept = "concept"


class NewConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    level: Level
    parent: str
    definition: str


class Cover(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section: int
    primary: list[str]
    mentioned: list[str]


class Term(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term: str
    aliases: list[str]
    definition: str
    section: int
    concept: str


class Uses(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: str
    used: str


class RelKind(str, Enum):
    extends = "extends"
    special_case_of = "special_case_of"
    alternative_to = "alternative_to"
    combines = "combines"
    compared_with = "compared_with"


class Related(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: str
    b: str
    kind: RelKind
    label: str


class DocConcepts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    new_concepts: list[NewConcept]
    sections: list[Cover]
    terms: list[Term]
    uses: list[Uses]
    related: list[Related]


class NewParent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    level: Level
    definition: str
    children: list[str]


class Attach(BaseModel):
    model_config = ConfigDict(extra="forbid")
    child: str
    parent: str


class RootFix(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parents: list[NewParent]
    attach: list[Attach]


# ---------- graph state ----------

def concepts_now() -> dict[str, dict]:
    """{id: {label, level, parent}} of the whole concept graph."""
    rows = q("""MATCH (c:Concept) OPTIONAL MATCH (c)-[:PART_OF]->(p:Concept)
                RETURN c.id AS id, c.label AS label, c.level AS level, p.id AS parent""")
    return {r["id"]: {"label": r["label"], "level": r["level"], "parent": r["parent"]} for r in rows}


def tree_order(nodes: dict[str, dict]) -> list[str]:
    children: dict[str | None, list[str]] = defaultdict(list)
    for i, n in nodes.items():
        children[n["parent"] if n["parent"] in nodes else None].append(i)
    out: list[str] = []

    def walk(i: str | None) -> None:
        for c in sorted(children.get(i, []), key=lambda x: nodes[x]["label"]):
            out.append(c)
            walk(c)

    walk(None)
    return out


def graph_text(nodes: dict[str, dict]) -> str:
    if not nodes:
        return "Concept graph: empty (this is the first document)."
    return "Concept graph (id | label | level | parent id):\n" + "\n".join(
        f"{i} | {nodes[i]['label']} | {nodes[i]['level']} | {nodes[i]['parent'] or '-'}" for i in tree_order(nodes))


def glossary_index() -> dict[str, dict]:
    """term key -> {name, definition} for every Term already in the wiki (also aliases)."""
    index: dict[str, dict] = {}
    for r in q("MATCH (t:Term) RETURN t.key AS key, t.name AS name, t.aliases AS aliases, t.definition AS definition"):
        for name in [r["name"], *(r["aliases"] or [])]:
            index.setdefault(catalog.term_key(name), {"name": r["name"], "definition": r["definition"]})
    return index


# ---------- pure helpers (tested) ----------

def plan_new(new: list[dict], nodes: dict[str, dict]) -> tuple[list[dict], dict[str, str]]:
    """New concepts -> nodes to create [{id, label, level, definition, parent}] and a name key -> id map.
    Duplicates of existing labels (normalized) are mapped onto the existing node; parents are resolved by id, existing
    label or new label; a parent cycle among new concepts is cut."""
    by_key = {catalog.term_key(n["label"]): i for i, n in nodes.items()}
    create: list[dict] = []
    used_ids = set(nodes)
    for nc in new:
        key = catalog.term_key(nc["label"])
        if not key or key in by_key:
            continue
        base = catalog.slug(nc["label"]) or "concept"
        nid, k = base, 2
        while nid in used_ids:
            nid, k = f"{base}-{k}", k + 1
        used_ids.add(nid)
        by_key[key] = nid
        create.append({"id": nid, "label": nc["label"].strip(), "level": nc["level"],
                       "definition": nc["definition"].strip(), "parent_name": nc["parent"]})
    ids = set(nodes) | {c["id"] for c in create}
    for c in create:
        p = resolve_name(c.pop("parent_name"), ids, by_key)
        c["parent"] = p if p and p != c["id"] else None
    parent = {c["id"]: c["parent"] for c in create}
    for c in create:  # cut cycles among the new nodes
        seen, cur = {c["id"]}, c["parent"]
        while cur in parent:
            if cur in seen:
                c["parent"] = parent[c["id"]] = None
                break
            seen.add(cur)
            cur = parent[cur]
    return create, by_key


def resolve_name(name: str, ids: set[str], by_key: dict[str, str]) -> str | None:
    name = (name or "").strip()
    if not name:
        return None
    return name if name in ids else by_key.get(catalog.term_key(name))


def resolve_terms(terms: list[dict], doc_id: str, sections: set[int], index: dict[str, dict]) -> list[dict]:
    """Normalize, match to the wiki's existing terms, drop invalid sections, merge duplicates."""
    out: dict[str, dict] = {}
    for t in terms:
        names = [t["term"], *t["aliases"]]
        known = next((index[catalog.term_key(n)] for n in names if catalog.term_key(n) in index), None)
        key = catalog.term_key(known["name"] if known else t["term"])
        if not key or key in out or not sections:
            continue
        section = t["section"] if t["section"] in sections else min(sections)
        out[key] = {
            "key": key, "name": known["name"] if known else t["term"].strip(),
            "aliases": sorted({a.strip() for a in names if a.strip() and catalog.term_key(a) != key}),
            "definition": t["definition"].strip(), "known": known is not None,
            "section_id": section_id(doc_id, section), "concept": t["concept"],
        }
    return list(out.values())


# ---------- plan / run ----------

def fingerprint(doc: dict, model: str) -> str:
    fps = sorted(f"{k}:{s.get('fingerprint')}" for k, s in (doc.get("sections") or {}).items() if s.get("status") == "ok")
    return hashlib.sha1(f"{'|'.join(fps)}|{PROMPT_VERSION}|{model}".encode()).hexdigest()


def plan(docs: list[catalog.Document], force: bool = False) -> list[dict]:
    model = llm.provider().model_id("conceptualize")
    done = {r["id"]: r["fp"] for r in q("MATCH (d:Document) RETURN d.id AS id, d.concepts_fp AS fp")}
    out = []
    for d in docs:
        if d.id not in done:
            continue
        doc = summaries().find_one({"_id": d.id})
        if not doc or not any(s.get("status") == "ok" for s in (doc.get("sections") or {}).values()):
            continue
        if force or done[d.id] != fingerprint(doc, model):
            out.append(doc)
    return out


def document_text(doc: dict) -> str:
    kind = {"lecture": f"Lecture {doc.get('no')}", "exercise": "Exercise / exam", "reading": "Reading"}[doc["kind"]]
    parts = [f"## Section {int(k)}: {s['title']}\n\n{s['markdown']}"
             for k, s in sorted((doc.get("sections") or {}).items(), key=lambda kv: int(kv[0]))
             if s.get("status") == "ok"]
    return f"# {kind}: {doc['title']}\n\n" + "\n\n".join(parts)


def _create(nodes: list[dict], by: str) -> None:
    q("""UNWIND $nodes AS n MERGE (c:Concept {id: n.id})
         ON CREATE SET c.label = n.label, c.level = n.level, c.definition = n.definition, c.source = 'llm',
                       c.created_by = $by, c.created_at = datetime()""", nodes=nodes, by=by)


def _part_of(edges: list[dict]) -> None:
    q("""UNWIND $e AS e MATCH (c:Concept {id: e.c}), (p:Concept {id: e.p})
         WHERE NOT (c)-[:PART_OF]->() AND NOT (p)-[:PART_OF*0..]->(c)
         MERGE (c)-[:PART_OF]->(p)""", e=edges)


def run_one(doc: dict, cat: catalog.Catalog) -> dict | None:
    """Concept call for one summary document + graph update + root agent. Returns what changed."""
    model = llm.provider().model_id("conceptualize")
    course = cat.courses[doc["course"]]
    did = doc["_id"]
    sections = {int(k) for k, s in (doc.get("sections") or {}).items() if s.get("status") == "ok"}
    first = not q("MATCH (:Course {id: $c})-[:IN_FIELD]->() RETURN 1 LIMIT 1", c=doc["course"])
    with _course_locks[doc["course"]], (_field_lock if first else contextlib.nullcontext()):
        nodes = concepts_now()
        index = glossary_index()
        system = SYSTEM.format(max_new=MAX_NEW, max_terms=MAX_TERMS)
        if doc["kind"] == "exercise":
            system += "\n" + EXERCISE_RULE
        elif doc["kind"] == "reading":
            system += "\n" + READING_RULE
        content = (f"{graph_text(nodes)}\n\nGlossary terms already in the wiki: "
                   f"{'; '.join(sorted({v['name'] for v in index.values()})) or 'none'}\n\n"
                   f"Course: {course.title}\n\n{document_text(doc)}")
        try:
            res, _ = llm.call_structured("concepts", did, "conceptualize", DocConcepts,
                                         [SystemMessage(system), HumanMessage(content)], max_tokens=16000)
        except llm.ItemError as exc:
            print(f"  {did} concepts: {exc.status} ({exc})")
            return None
        new = [] if doc["kind"] == "exercise" else [n.model_dump(mode="json") for n in res.new_concepts]
        create, by_key = plan_new(new, nodes)
        ids = set(nodes) | {c["id"] for c in create}
        _create(create, did)
        _part_of([{"c": c["id"], "p": c["parent"]} for c in create if c["parent"]])
        covers = []
        for cov in res.sections:
            if cov.section not in sections:
                continue
            for role, names in (("primary", cov.primary), ("mentioned", cov.mentioned)):
                for name in names:
                    if cid := resolve_name(name, ids, by_key):
                        covers.append({"s": section_id(did, cov.section), "c": cid, "role": role})
        q("MATCH (:Document {id: $d})-[:HAS_SECTION]->(:Section)-[r:COVERS]->() DELETE r", d=did)
        q("""UNWIND $e AS e MATCH (s:Section {id: e.s}), (c:Concept {id: e.c})
             MERGE (s)-[r:COVERS]->(c) SET r.role = CASE WHEN r.role = 'primary' THEN 'primary' ELSE e.role END,
                   r.doc = $d, r.model = $model""", e=covers, d=did, model=model)
        terms = resolve_terms([t.model_dump(mode="json") for t in res.terms], did, sections, index)
        for t in terms:
            t["concept_id"] = resolve_name(t.pop("concept"), ids, by_key)
        q("MATCH ()-[r:DEFINED_IN {doc: $d}]->() DELETE r", d=did)
        q("""UNWIND $terms AS t
             MERGE (x:Term {key: t.key})
             ON CREATE SET x.name = t.name, x.definition = t.definition, x.created_by = $d
             SET x.aliases = [a IN coalesce(x.aliases, []) WHERE NOT a IN t.aliases] + t.aliases
             WITH x, t MATCH (s:Section {id: t.section_id})
             MERGE (x)-[r:DEFINED_IN {doc: $d}]->(s) SET r.definition = t.definition
             WITH x, t WHERE t.concept_id IS NOT NULL
             MATCH (c:Concept {id: t.concept_id}) MERGE (x)-[:ABOUT]->(c)""", terms=terms, d=did)
        uses = sorted({(a, b) for u in res.uses if (a := resolve_name(u.user, ids, by_key))
                       and (b := resolve_name(u.used, ids, by_key)) and a != b})
        q("MATCH ()-[r:USES {doc: $d}]->() DELETE r", d=did)
        q("""UNWIND $uses AS u MATCH (a:Concept {id: u[0]}), (b:Concept {id: u[1]})
             MERGE (a)-[r:USES {doc: $d}]->(b) SET r.model = $model""", uses=[list(u) for u in uses], d=did,
          model=model)
        related = resolve_related([r.model_dump(mode="json") for r in res.related], ids, by_key)
        q("MATCH ()-[r:RELATED {doc: $d}]->() DELETE r", d=did)
        write_related(related, did, model)
        q("MATCH (d:Document {id: $d}) SET d.concepts_fp = $fp", d=did, fp=fingerprint(doc, model))
        if first:  # link before releasing the field lock, so the next course sees this course's field
            link_course_field(doc["course"])
    roots = fix_roots(new_field=any(c["level"] == "field" for c in create))
    link_course_field(doc["course"])
    primary = sorted({c["c"] for c in covers if c["role"] == "primary"})
    known = sum(1 for t in terms if t["known"])
    print(f"  {did}: {len(create)} new concepts, {len(primary)} primary, {len(terms)} terms ({known} known), "
          f"{len(uses)} uses" + (f", new upper levels: {', '.join(roots)}" if roots else ""))
    return {"new": [c["label"] for c in create], "new_ids": [c["id"] for c in create], "primary": primary,
            "covers": covers, "terms": len(terms), "known_terms": known, "uses": len(uses), "roots": roots}


def resolve_related(rels: list[dict], ids: set[str], by_key: dict[str, str]) -> list[dict]:
    """Resolve names to ids, drop self-links and duplicates (also b-a for symmetric kinds)."""
    out: dict[tuple, dict] = {}
    for r in rels:
        a, b = resolve_name(r["a"], ids, by_key), resolve_name(r["b"], ids, by_key)
        if not a or not b or a == b:
            continue
        key = (a, b, r["kind"]) if r["kind"] not in ("alternative_to", "compared_with") else (*sorted((a, b)), r["kind"])
        out.setdefault(key, {"a": a, "b": b, "kind": r["kind"], "label": r["label"].strip()})
    return list(out.values())


def write_related(rels: list[dict], by: str, model: str) -> None:
    q("""UNWIND $rels AS r MATCH (a:Concept {id: r.a}), (b:Concept {id: r.b})
         MERGE (a)-[x:RELATED {kind: r.kind, doc: $d}]->(b) SET x.label = r.label, x.model = $model""",
      rels=rels, d=by, model=model)


def tops() -> list[dict]:
    return [dict(r) for r in q("""MATCH (t:Concept) WHERE NOT (t)-[:PART_OF]->()
                                  OPTIONAL MATCH (c:Concept)-[:PART_OF]->(t)
                                  WITH t, collect(c.label)[..8] AS children
                                  RETURN t.id AS id, t.label AS label, t.level AS level, children""")]


def fields() -> list[dict]:
    return [dict(r) for r in q("""MATCH (t:Concept {level: 'field'}) OPTIONAL MATCH (t)-[:PART_OF]->(p:Concept)
                                  OPTIONAL MATCH (c:Concept)-[:PART_OF]->(t)
                                  WITH t, p, collect(c.label)[..8] AS children
                                  RETURN t.id AS id, t.label AS label, p.id AS parent, children""")]


def needs_root(top: list[dict], new_field: bool = False) -> bool:
    """Root agent runs when the graph has several top nodes or a document created a new field."""
    return len(top) > 1 or (new_field and len(top) >= 1)


def reparent(edges: list[dict]) -> None:
    """Move child under parent (replacing its PART_OF) unless that would create a cycle."""
    q("""UNWIND $e AS e MATCH (c:Concept {id: e.c}), (p:Concept {id: e.p})
         WHERE NOT (p)-[:PART_OF*0..]->(c)
         OPTIONAL MATCH (c)-[old:PART_OF]->() DELETE old
         WITH DISTINCT c, p MERGE (c)-[:PART_OF]->(p)""", e=edges)


def fix_roots(new_field: bool = False, max_rounds: int = 3) -> list[str]:
    """Root agent: keep the upper levels consistent (sub-fields under their field, one root). Returns new labels."""
    created: list[str] = []
    with _root_lock:
        for round_ in range(max_rounds):
            top = tops()
            if not needs_root(top, new_field and round_ == 0):
                break
            text = ("Top nodes (id | label | level | some children):\n" + "\n".join(
                f"{t['id']} | {t['label']} | {t['level']} | {', '.join(t['children']) or '-'}" for t in top)
                + "\n\nField-level nodes (id | label | parent id | some children):\n" + "\n".join(
                f"{f['id']} | {f['label']} | {f['parent'] or '-'} | {', '.join(f['children']) or '-'}"
                for f in fields()))
            try:
                res, _ = llm.call_structured("concepts", "graph:roots", "conceptualize", RootFix,
                                             [SystemMessage(ROOT_SYSTEM), HumanMessage(text)], max_tokens=4000)
            except llm.ItemError as exc:
                print(f"  root agent: {exc.status} ({exc})")
                break
            nodes = concepts_now()
            ids = set(nodes)
            by_key = {catalog.term_key(n["label"]): i for i, n in nodes.items()}
            reparent([{"c": cid, "p": pid} for a in res.attach
                      if (cid := resolve_name(a.child, ids, by_key)) and (pid := resolve_name(a.parent, ids, by_key))
                      and cid != pid])
            new = [{"label": p.label, "level": p.level.value, "parent": "", "definition": p.definition}
                   for p in res.parents]
            create, by_key = plan_new(new, concepts_now())
            ids = ids | {c["id"] for c in create}
            _create(create, "root agent")
            edges = []
            for p in res.parents:
                pid = resolve_name(p.label, ids, by_key)
                edges += [{"c": cid, "p": pid} for ch in p.children
                          if pid and (cid := resolve_name(ch, ids, by_key)) and cid != pid]
            _part_of(edges)  # only nodes without a parent are grouped
            created += [c["label"] for c in create]
            if not res.attach and not res.parents:
                break
    return created


def link_course_field(course_id: str) -> None:
    """(:Course)-[:IN_FIELD]->(the field most of its primary concepts belong to; lowest field on the path)."""
    rows = q("""MATCH (:Course {id: $c})-[:HAS_DOCUMENT]->(:Document)-[:HAS_SECTION]->(:Section)
                      -[:COVERS {role: 'primary'}]->(x:Concept)-[:PART_OF*0..]->(f:Concept {level: 'field'})
                WITH x, f ORDER BY size([(f)-[:PART_OF*]->(a) | a]) DESC
                WITH x, head(collect(f.id)) AS f RETURN f""", c=course_id)
    if rows:
        best = Counter(r["f"] for r in rows).most_common(1)[0][0]
        q("""MATCH (c:Course {id: $c}) OPTIONAL MATCH (c)-[r:IN_FIELD]->() DELETE r
             WITH DISTINCT c MATCH (f:Concept {id: $f}) MERGE (c)-[:IN_FIELD]->(f)""", c=course_id, f=best)


def run(pending: list[dict], cat: catalog.Catalog, concurrency: int = 2) -> None:
    work.run_items(pending, lambda doc, stop: None if stop.is_set() else run_one(doc, cat), concurrency)
