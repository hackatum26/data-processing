"""Relations agent (one-off, text only): connections between the concepts already in the graph.

New uploads get `uses` / `related` from the concept agent. This pass adds them for the whole existing graph (e.g. the
base wiki), one call per chunk of the hierarchy (<= CHUNK concepts, in tree order); every call sees all concepts so
it can also link across branches (e.g. Autoencoder -> PCA). Edges are written with doc "graph:relations", so a rerun
replaces them.

    python -m pipeline relations
"""

from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from . import catalog, llm
from .concepts import Related, Uses, concepts_now, resolve_name, resolve_related, tree_order, write_related
from .graph_seed import q

CHUNK = 60
BY = "graph:relations"

SYSTEM = """You connect the concepts of a university course wiki (machine learning, deep learning, databases,
mathematics). You get the whole concept hierarchy and a group of concepts to work on. For the concepts of the group,
return the standard connections to any concept in the hierarchy (ids only):
- uses: a method / model relies on a concept (e.g. Backpropagation uses Chain Rule, Ridge Regression uses L2
  Regularization).
- related: kind extends (a builds on / improves b), special_case_of, alternative_to (same task, different approach),
  combines, compared_with; label = 3-8 words (e.g. "adds skip connections to").
Only connections that are standard textbook knowledge in the field; never parent / child relations of the hierarchy;
at most about two per concept; nothing for concepts without a clear connection."""


class Relations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uses: list[Uses]
    related: list[Related]


def run(concurrency: int = 8) -> None:
    nodes = concepts_now()
    order = tree_order(nodes)
    listing = "\n".join(f"{i} | {nodes[i]['label']} | {nodes[i]['level']} | {nodes[i]['parent'] or '-'}" for i in order)
    chunks = [order[i:i + CHUNK] for i in range(0, len(order), CHUNK)]
    ids = set(nodes)
    by_key = {catalog.term_key(n["label"]): i for i, n in nodes.items()}
    model = llm.provider().model_id("conceptualize")

    def one(k: int):
        group = ", ".join(chunks[k])
        res, _ = llm.call_structured("relations", f"{BY}#{k}", "conceptualize", Relations, [
            SystemMessage(SYSTEM), HumanMessage(f"Hierarchy (id | label | level | parent id):\n{listing}\n\n"
                                                f"Group: {group}")], max_tokens=12000)
        return res

    q("MATCH ()-[r:USES {doc: $d}]->() DELETE r", d=BY)
    q("MATCH ()-[r:RELATED {doc: $d}]->() DELETE r", d=BY)
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(lambda k: _safe(one, k), range(len(chunks))))
    n_uses = n_rel = 0
    for res in results:
        if res is None:
            continue
        uses = sorted({(a, b) for u in res.uses if (a := resolve_name(u.user, ids, by_key))
                       and (b := resolve_name(u.used, ids, by_key)) and a != b})
        q("""UNWIND $uses AS u MATCH (a:Concept {id: u[0]}), (b:Concept {id: u[1]})
             MERGE (a)-[r:USES {doc: $d}]->(b) SET r.model = $model""", uses=[list(u) for u in uses], d=BY,
          model=model)
        rel = resolve_related([r.model_dump(mode="json") for r in res.related], ids, by_key)
        write_related(rel, BY, model)
        n_uses, n_rel = n_uses + len(uses), n_rel + len(rel)
    print(f"  {len(chunks)} chunks: {n_uses} uses, {n_rel} related edges")


def _safe(fn, k):
    try:
        return fn(k)
    except llm.ItemError as exc:
        print(f"  chunk {k}: {exc.status} ({exc})")
        return None
