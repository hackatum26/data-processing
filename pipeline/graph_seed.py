"""(3) Graph DB, part 1 (no LLM): the wiki taxonomy and the course/lecture/section skeleton in Neo4j.

    (:Concept {id, label, kind})-[:IS_A]->(:Concept)          model lineage (tree.txt "tree:")
    (:Concept)-[:IN_GROUP]->(:Concept {kind:"group"})         concept groups (tree.txt "concepts:")
    (:Concept)-[:RELATED {label}]->(:Concept)                 tree.txt "related:"
    (:Concept)-[:USES]->(:Concept)                            method frontmatter "uses:"
    (:Concept)-[:HAS_TAG]->(:Tag {facet, value})              method frontmatter setup/task/data
    (:Course)-[:HAS_LECTURE]->(:Lecture)-[:HAS_SECTION]->(:Section {id, start, end})
    (:Section)-[:COVERS {source:"wiki"}]->(:Concept)          gold links from method pages
"""

from functools import cache

from neo4j import GraphDatabase

from . import catalog, config, raw

ROOT = {"id": "cs", "label": "Computer Science", "kind": "root"}


@cache
def driver():
    return GraphDatabase.driver(config.NEO4J_URI, auth=("neo4j", config.require("NEO4J_PASSWORD")))


def q(query: str, **params):
    return driver().execute_query(query, **params).records


def section_id(lec: catalog.Lecture, s: catalog.Section) -> str:
    return f"{lec.id}#{s.index:02d}"


def seed_taxonomy(cat: catalog.Catalog) -> None:
    for label, key in (("Concept", "id"), ("Course", "id"), ("Lecture", "id"), ("Section", "id")):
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
    q("UNWIND $e AS e MATCH (a:Concept {id: e.a}), (b:Concept {id: e.b}) MERGE (a)-[:USES]->(b)", e=uses)
    tags = [{"a": box, "f": f, "v": v} for box, meta in cat.method_meta.items()
            for f in ("setup", "task", "data") for v in meta.get(f, [])]
    q("UNWIND $e AS e MATCH (a:Concept {id: e.a}) MERGE (t:Tag {facet: e.f, value: e.v}) MERGE (a)-[:HAS_TAG]->(t)", e=tags)
    print(f"  taxonomy: {len(nodes) + 1} concepts, {len(is_a)} IS_A, {len(groups)} IN_GROUP, {len(cat.related)} RELATED")


def seed_lectures(lectures: list[catalog.Lecture], cat: catalog.Catalog) -> None:
    for lec in lectures:
        meta = raw.head(raw.key_for(lec))
        if meta is None:
            continue
        course = cat.courses[lec.course]
        sections = catalog.with_ranges(lec, meta.pages, course.skip_pages.get(lec.pdf_rel))
        q("""MERGE (c:Course {id: $course}) SET c.title = $course_title
             MERGE (l:Lecture {id: $id}) SET l.no = $no, l.title = $title, l.pdf_path = $path
             MERGE (c)-[:HAS_LECTURE]->(l)""",
          course=course.id, course_title=course.title, id=lec.id, no=lec.no, title=lec.title, path=cat.path(lec))
        q("""UNWIND $secs AS s MATCH (l:Lecture {id: $lid})
             MERGE (x:Section {id: s.id}) SET x.title = s.title, x.index = s.index, x.start = s.start, x.end = s.end,
                   x.slide_link = s.link
             MERGE (l)-[:HAS_SECTION]->(x)""",
          lid=lec.id, secs=[{"id": section_id(lec, s), "title": s.title, "index": s.index, "start": s.start, "end": s.end,
                             "link": catalog.slide_link(course, lec, s.start, s.end)} for s in sections])
        gold = [{"s": section_id(lec, s), "c": g.box_id}
                for s in sections for g in cat.gold_for(lec)
                if g.box_id in cat.nodes and g.pages & set(range(s.start, s.end + 1))]
        q("MATCH (:Lecture {id: $lid})-[:HAS_SECTION]->(:Section)-[r:COVERS {source: 'wiki'}]->() DELETE r", lid=lec.id)
        q("""UNWIND $e AS e MATCH (s:Section {id: e.s}), (c:Concept {id: e.c})
             MERGE (s)-[r:COVERS {source: 'wiki'}]->(c) SET r.role = 'primary'""", e=gold)
        print(f"  {lec.id}: {len(sections)} sections, {len({(g['s'], g['c']) for g in gold})} wiki COVERS edges")


def run(lectures: list[catalog.Lecture], cat: catalog.Catalog) -> None:
    seed_taxonomy(cat)
    seed_lectures(lectures, cat)
