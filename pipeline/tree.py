"""The concept tree as JSON for the API: nested hierarchy + connections between concepts.

    python -m pipeline tree [--root computer-science] [--out tree.json]

{
  "root": "computer-science",
  "tree": {"id", "label", "level", "definition", "page": "concept/{id}",
           "taught_in": [{section, title, slide_link}],          primary COVERS of lecture sections
           "children": [ … same shape, sorted by label … ]},
  "connections": [{"source", "target", "type": "uses" | "related", "kind", "label"}],   both ends inside the tree
  "counts": {"concepts", "connections"}
}
"""

import json
from pathlib import Path

from .graph_seed import q


def build(root: str = "computer-science") -> dict:
    rows = q("""MATCH p = (c:Concept)-[:PART_OF*0..]->(:Concept {id: $root})
                OPTIONAL MATCH (c)-[:PART_OF]->(parent:Concept)
                OPTIONAL MATCH (s:Section)-[:COVERS {role: 'primary'}]->(c)
                RETURN c.id AS id, c.label AS label, c.level AS level, c.definition AS definition,
                       CASE WHEN c.id = $root THEN null ELSE parent.id END AS parent,
                       collect(DISTINCT CASE WHEN s IS NULL THEN null
                               ELSE {section: s.id, title: s.title, slide_link: s.slide_link} END) AS taught_in""",
             root=root)
    if not rows:
        raise SystemExit(f"No concept {root!r} in the graph")
    nodes = {r["id"]: {"id": r["id"], "label": r["label"], "level": r["level"], "definition": r["definition"] or "",
                       "page": f"concept/{r['id']}", "taught_in": sorted(r["taught_in"], key=lambda x: x["section"]),
                       "children": []} for r in rows}
    for r in rows:
        if r["parent"] in nodes:
            nodes[r["parent"]]["children"].append(nodes[r["id"]])
    for n in nodes.values():
        n["children"].sort(key=lambda x: x["label"].lower())
    edges = q("""MATCH (a:Concept)-[r:USES|RELATED]->(b:Concept) WHERE a.id IN $ids AND b.id IN $ids
                 RETURN DISTINCT a.id AS source, b.id AS target, toLower(type(r)) AS type, r.kind AS kind,
                        r.label AS label ORDER BY source, target""", ids=list(nodes))
    seen, connections = set(), []
    for e in edges:  # one edge per (source, target, type, kind); the first label wins
        key = (e["source"], e["target"], e["type"], e["kind"])
        if key not in seen:
            seen.add(key)
            connections.append({k: v for k, v in dict(e).items() if v is not None})
    return {"root": root, "tree": nodes[root], "connections": connections,
            "counts": {"concepts": len(nodes), "connections": len(connections)}}


def write(root: str, out: str | None) -> None:
    data = json.dumps(build(root), indent=1, ensure_ascii=False)
    if out:
        Path(out).write_text(data)
        print(f"  wrote {out}")
    else:
        print(data)
