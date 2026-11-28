"""(3) Graph DB, skeleton (no LLM): courses, documents and their sections in Neo4j.

    (:Course {id, title, label})-[:HAS_DOCUMENT]->(:Document:Lecture|Exercise|Reading {id, kind, no, title, pages})
    (:Document)-[:HAS_SECTION]->(:Section {id, index, title, start, end, slide_link})
    (:Lecture)-[:HAS_MATERIAL]->(:Exercise|Reading)        material uploaded for one lecture

The concepts (hierarchy, COVERS, terms, uses) are created by the concept agent (concepts.py); nothing is seeded from
outside the uploaded material.
"""

import logging
from functools import cache

from neo4j import GraphDatabase

from . import catalog, config, raw

logging.getLogger("neo4j").setLevel(logging.ERROR)  # transient deadlocks between parallel writers are retried

LABELS = {"lecture": "Lecture", "exercise": "Exercise", "reading": "Reading"}


@cache
def driver():
    return GraphDatabase.driver(config.NEO4J_URI, auth=("neo4j", config.require("NEO4J_PASSWORD")),
                                notifications_min_severity="OFF")  # e.g. "property does not exist yet" on a fresh DB


def q(query: str, **params):
    return driver().execute_query(query, **params).records


def section_id(doc_id: str, index: int) -> str:
    return f"{doc_id}#{index:02d}"


@cache
def constraints() -> None:
    for label, key in (("Concept", "id"), ("Course", "id"), ("Document", "id"), ("Section", "id"), ("Term", "key")):
        q(f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")


def seed_documents(docs: list[catalog.Document], cat: catalog.Catalog) -> None:
    from .summarize import link

    constraints()
    for doc in raw.indexed(docs):
        course = cat.courses[doc["course"]]
        q(f"""MERGE (c:Course {{id: $course}}) SET c.title = $course_title, c.label = $label
              MERGE (d:Document {{id: $id}}) SET d:{LABELS[doc["kind"]]}, d.kind = $kind, d.no = $no, d.title = $title,
                    d.pdf_path = $path, d.pages = $pages, d.has_problem_sheet = $prob
              MERGE (c)-[:HAS_DOCUMENT]->(d)""",
          course=course.id, course_title=course.title, label=course.label, id=doc["_id"], kind=doc["kind"],
          no=doc["no"], title=doc["title"], path=doc["raw_key"], pages=doc["pages"], prob=bool(doc.get("problem")))
        if doc.get("lecture"):  # exercise / reading of one lecture
            q("""MATCH (d:Document {id: $id}) OPTIONAL MATCH (d)<-[old:HAS_MATERIAL]-() DELETE old
                 WITH d MERGE (l:Document {id: $lec}) MERGE (l)-[:HAS_MATERIAL]->(d)""", id=doc["_id"], lec=doc["lecture"])
        secs = [{"id": section_id(doc["_id"], s["index"]), "title": s["title"], "index": s["index"],
                 "start": s["start"], "end": s["end"], "link": link(cat, doc, s["start"], s["end"])}
                for s in doc["sections"]]
        q("""MATCH (d:Document {id: $id})-[:HAS_SECTION]->(x:Section) WHERE NOT x.id IN $ids DETACH DELETE x""",
          id=doc["_id"], ids=[x["id"] for x in secs])
        q("""UNWIND $secs AS s MATCH (d:Document {id: $id})
             MERGE (x:Section {id: s.id}) SET x.title = s.title, x.index = s.index, x.start = s.start, x.end = s.end,
                   x.slide_link = s.link
             MERGE (d)-[:HAS_SECTION]->(x)""", id=doc["_id"], secs=secs)


def run(docs: list[catalog.Document], cat: catalog.Catalog) -> None:
    seed_documents(docs, cat)
    print(f"  {len(docs)} documents in the graph skeleton")
