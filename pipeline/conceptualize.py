"""(3) Graph DB: Markdown summaries from MongoDB -> concept graph in Neo4j (Gemini via LangChain).

Graph model:
    (:Lecture {key, title})-[:COVERS]->(:Concept {name})
    (:Concept)-[:SUBTOPIC_OF]->(:Concept)      e.g. Ridge & Lasso -> Linear Regression -> Classical Methods -> Machine Learning
"""

from langchain_core.prompts import ChatPromptTemplate
from neo4j import GraphDatabase
from pydantic import BaseModel, Field
from pymongo import MongoClient

from . import config, llm


class ConceptPaths(BaseModel):
    paths: list[list[str]] = Field(
        description="Each path goes from the broadest topic to a specific concept, "
        'e.g. ["Machine Learning", "Classical Methods", "Linear Regression", "Ridge & Lasso"]'
    )


SYSTEM = """You organize lecture content into a concept hierarchy for a computer science wiki.
Return one path per concept the lecture covers, from broad to specific.
Start every path with a broad field such as "Machine Learning" or "Mathematics".
For Machine Learning, use these second-level branches where they fit:
  Classical Methods, Neural Networks, Reinforcement Learning,
  Learning Paradigms, Math & Inference, Optimization, Loss Functions, Building Blocks,
  Training & Generalization, Working with LLMs, Trustworthy ML.
Use standard textbook names in English (e.g. "k-Nearest Neighbors", "Cross-Entropy")."""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "Lecture summary:\n\n{markdown}")])

WRITE_EDGES = """
UNWIND $edges AS e
MERGE (child:Concept {name: e.child})
MERGE (parent:Concept {name: e.parent})
MERGE (child)-[:SUBTOPIC_OF]->(parent)
"""

WRITE_LECTURE = """
MERGE (l:Lecture {key: $key}) SET l.title = $title
WITH l
UNWIND $concepts AS name
MERGE (c:Concept {name: name})
MERGE (l)-[:COVERS]->(c)
"""


def run(force: bool = False) -> None:
    chain = (PROMPT | llm.chat_model().with_structured_output(ConceptPaths)).with_retry(**llm.RETRY)
    summaries = MongoClient(config.MONGO_URI)[config.MONGO_DB]["summaries"]

    with GraphDatabase.driver(config.NEO4J_URI, auth=config.NEO4J_AUTH) as driver:
        driver.execute_query("CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE")
        driver.execute_query("CREATE CONSTRAINT lecture_key IF NOT EXISTS FOR (l:Lecture) REQUIRE l.key IS UNIQUE")
        done = {r["key"] for r in driver.execute_query("MATCH (l:Lecture) RETURN l.key AS key").records}
        for doc in summaries.find():
            if not force and doc["_id"] in done:
                print(f"  skip {doc['_id']} (already in graph)")
                continue
            result = chain.invoke({"markdown": doc["markdown"]})
            paths = [[name.strip() for name in p if name.strip()] for p in result.paths]
            paths = [p for p in paths if p]
            edges = [{"child": c, "parent": p} for path in paths for p, c in zip(path, path[1:])]
            driver.execute_query(WRITE_EDGES, edges=edges)
            driver.execute_query(WRITE_LECTURE, key=doc["_id"], title=doc["title"], concepts=[p[-1] for p in paths])
            print(f"  {doc['_id']}: {len(paths)} concept paths")
