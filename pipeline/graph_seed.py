"""(3) Graph DB, part 1 (no LLM): the wiki taxonomy and the course/lecture/section skeleton in Neo4j.

    (:Concept {id, label, kind})-[:IS_A]->(:Concept)          model lineage (tree.txt "tree:")
    (:Concept)-[:IN_GROUP]->(:Concept {kind:"group"})         concept groups (tree.txt "concepts:")
    (:Concept)-[:RELATED {label}]->(:Concept)                 tree.txt "related:"
    (:Concept)-[:USES {source:"wiki"}]->(:Concept)            method frontmatter "uses:"
    (:Concept)-[:HAS_TAG]->(:Tag {facet, value})              method frontmatter setup/task/data
    (:Course)-[:HAS_DOCUMENT]->(:Document:Lecture|Exercise|Reading {id, kind})-[:HAS_SECTION]->(:Section {id, start, end})
    (:Section)-[:COVERS {source:"wiki"}]->(:Concept)          gold links from method pages
"""

import logging
from functools import cache

from neo4j import GraphDatabase

from . import catalog, config, raw

ROOT = {"id": "cs", "label": "Computer Science", "kind": "root"}

logging.getLogger("neo4j").setLevel(logging.ERROR)  # transient deadlocks between parallel writers are retried


@cache
def driver():
    return GraphDatabase.driver(config.NEO4J_URI, auth=("neo4j", config.require("NEO4J_PASSWORD")),
                                notifications_min_severity="OFF")  # e.g. "property does not exist yet" on a fresh DB


def q(query: str, **params):
    return driver().execute_query(query, **params).records


LABELS = {"lecture": "Lecture", "exercise": "Exercise", "reading": "Reading"}


def section_id(doc_id: str, index: int) -> str:
    return f"{doc_id}#{index:02d}"


def seed_taxonomy(cat: catalog.Catalog) -> None:
    for label, key in (("Concept", "id"), ("Course", "id"), ("Document", "id"), ("Section", "id"), ("Term", "key")):
        q(f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")
    nodes = [{"id": n.id, "label": n.label, "kind": n.kind} for n in cat.nodes.values()]
    q("MERGE (c:Concept {id: $id}) SET c.label = $label, c.kind = $kind", **ROOT)
    q("UNWIND $nodes AS n MERGE (c:Concept {id: n.id}) SET c.label = n.label, c.kind = n.kind", nodes=nodes)
    is_a = [{"c": n.id, "p": n.parent or ROOT["id"]} for n in cat.nodes.values() if n.kind == "tree"]
    groups = [{"c": n.id, "p": n.parent} for n in cat.nodes.values() if n.kind == "concept"]
    q("UNWIND $e AS e MATCH (c:Concept {id: e.c}), (p:Concept {id: e.p}) MERGE (c)-[:IS_A]->(p)", e=is_a)
    q("UNWIND $e AS e MATCH (c:Concept {id: e.c}), (p:Concept {id: e.p}) MERGE (c)-[:IN_GROUP]->(p)", e=groups)
    q("UNWIND $e AS e MATCH (a:Concept {id: e.a}), (b:Concept {id: e.b}) MERGE (a)-[r:RELATED]->(b) SET r.label = e.l",
      e=[{"a": a, "b": b, "l": lbl} for a, b, lbl in cat.related])
    uses = [{"a": box, "b": u} for box, meta in cat.method_meta.items() for u in meta.get("uses", [])]
    q("UNWIND $e AS e MATCH (a:Concept {id: e.a}), (b:Concept {id: e.b}) MERGE (a)-[:USES {source: 'wiki'}]->(b)", e=uses)
    tags = [{"a": box, "f": f, "v": v} for box, meta in cat.method_meta.items()
            for f in ("setup", "task", "data") for v in meta.get(f, [])]
    q("UNWIND $e AS e MATCH (a:Concept {id: e.a}) MERGE (t:Tag {facet: e.f, value: e.v}) MERGE (a)-[:HAS_TAG]->(t)", e=tags)
    print(f"  taxonomy: {len(nodes) + 1} concepts, {len(is_a)} IS_A, {len(groups)} IN_GROUP, {len(cat.related)} RELATED")


def seed_documents(docs: list[catalog.Document], cat: catalog.Catalog) -> None:
    for doc in raw.indexed(docs):
        course = cat.courses[doc["course"]]
        link_doc = catalog.Document(doc["course"], doc["no"], doc["title"], doc["pdf_path"].split("/", 1)[1], [],
                                    kind=doc["kind"])
        q(f"""MERGE (c:Course {{id: $course}}) SET c.title = $course_title
              MERGE (d:Document {{id: $id}}) SET d:{LABELS[doc["kind"]]}, d.kind = $kind, d.no = $no, d.title = $title,
                    d.pdf_path = $path, d.pages = $pages, d.has_solution = $sol
              MERGE (c)-[:HAS_DOCUMENT]->(d)""",
          course=course.id, course_title=course.title, id=doc["_id"], kind=doc["kind"], no=doc["no"],
          title=doc["title"], path=doc["pdf_path"], pages=doc["pages"], sol=bool(doc.get("solution")))
        secs = [{"id": section_id(doc["_id"], s["index"]), "title": s["title"], "index": s["index"], "start": s["start"],
                 "end": s["end"], "link": catalog.slide_link(course, link_doc, s["start"], s["end"])}
                for s in doc["sections"]]
        q("""MATCH (d:Document {id: $id})-[:HAS_SECTION]->(x:Section) WHERE NOT x.id IN $ids DETACH DELETE x""",
          id=doc["_id"], ids=[x["id"] for x in secs])
        q("""UNWIND $secs AS s MATCH (d:Document {id: $id})
             MERGE (x:Section {id: s.id}) SET x.title = s.title, x.index = s.index, x.start = s.start, x.end = s.end,
                   x.slide_link = s.link
             MERGE (d)-[:HAS_SECTION]->(x)""", id=doc["_id"], secs=secs)
        gold = [{"s": x["id"], "c": g.box_id} for x in secs for g in cat.gold if g.path == doc["pdf_path"]
                and g.box_id in cat.nodes and g.pages & set(range(x["start"], x["end"] + 1))]
        q("MATCH (:Document {id: $id})-[:HAS_SECTION]->(:Section)-[r:COVERS {source: 'wiki'}]->() DELETE r", id=doc["_id"])
        q("""UNWIND $e AS e MATCH (s:Section {id: e.s}), (c:Concept {id: e.c})
             MERGE (s)-[r:COVERS {source: 'wiki'}]->(c) SET r.role = 'primary'""", e=gold)
        print(f"  {doc['_id']}: {len(secs)} sections, {len({(g['s'], g['c']) for g in gold})} wiki COVERS edges")


def run(docs: list[catalog.Document], cat: catalog.Catalog) -> None:
    seed_taxonomy(cat)
    seed_documents(docs, cat)
