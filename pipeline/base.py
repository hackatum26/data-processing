"""The base wiki as a snapshot in the repo (base/), loaded into empty databases — not built by the pipeline.

The pipeline only adds one lecture at a time (with its exercise / exam and reading) on top of the base. The base
itself (ML, I2DL, Datenbanksysteme from mock-data) was built once, curated by hand (concept hierarchy, sections) and
exported here:

    base/mongo/{collection}.json   courses, documents, summaries, wiki_pages, lecture_stats (MongoDB extended JSON)
    base/graph.json                Neo4j nodes (labels, properties) and relationships (type, properties)
    base/reports/…                 lecture reports (reports bucket)
    base/raw_files.json            raw bucket key -> PDF under mock-data/ (the PDFs themselves are not in the repo)

    python -m pipeline base export   current databases -> base/
    python -m pipeline base load     base/ -> empty databases (refuses if the wiki already has documents; --force wipes)
"""

import json
from pathlib import Path

from bson import json_util

from . import catalog, config, raw
from .graph_seed import constraints, q
from .ingest import list_keys

DIR = Path(__file__).resolve().parent.parent / "base"
COLLECTIONS = ("courses", "documents", "summaries", "wiki_pages", "lecture_stats")
WIPE = (*COLLECTIONS, "wiki_history", "jobs", "eval_runs")  # `runs` (cost log) is kept


def _json_default(v):
    if hasattr(v, "iso_format"):  # neo4j.time.DateTime / Date
        return v.iso_format()
    raise TypeError(type(v))


def export(out: Path = DIR) -> None:
    (out / "mongo").mkdir(parents=True, exist_ok=True)
    db = raw.db()
    for name in COLLECTIONS:
        rows = list(db[name].find().sort("_id", 1))
        (out / "mongo" / f"{name}.json").write_text(json_util.dumps(rows, indent=1, ensure_ascii=False))
        print(f"  mongo {name}: {len(rows)}")
    nodes = [{"eid": r["eid"], "labels": sorted(r["labels"]), "props": r["props"]} for r in q(
        "MATCH (n) RETURN elementId(n) AS eid, labels(n) AS labels, properties(n) AS props ORDER BY eid")]
    rels = [{"a": r["a"], "b": r["b"], "type": r["type"], "props": r["props"]} for r in q(
        """MATCH (a)-[r]->(b) RETURN elementId(a) AS a, elementId(b) AS b, type(r) AS type, properties(r) AS props
           ORDER BY a, type, b""")]
    (out / "graph.json").write_text(json.dumps({"nodes": nodes, "relationships": rels}, indent=1, ensure_ascii=False,
                                               default=_json_default))
    print(f"  graph: {len(nodes)} nodes, {len(rels)} relationships")
    n = 0
    for obj in list_keys(config.REPORTS_BUCKET):
        path = out / "reports" / obj["Key"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw.get(obj["Key"], config.REPORTS_BUCKET))
        n += 1
    print(f"  reports: {n} files")
    files = raw_files()
    (out / "raw_files.json").write_text(json.dumps(files, indent=1, ensure_ascii=False))
    print(f"  raw files: {len(files)} (PDFs stay in mock-data/)")


def raw_files() -> dict[str, str]:
    """raw bucket key -> path under DATA_DIR, for every PDF of the base (from base.toml, the way it was uploaded)."""
    cat = catalog.load()
    out = {}
    for doc in cat.documents(list(cat.base), list(catalog.KINDS), config.DATA_DIR):
        folder = cat.base[doc.course]["folder"]
        for rel in [doc.pdf_rel, doc.solution_rel]:
            if rel:
                key = f"{doc.course}/{doc.kind}/{rel.split('/')[-1] if doc.kind == 'lecture' else rel}"
                out[key] = f"{folder}/{rel}"
    return out


def load(src: Path = DIR, force: bool = False) -> None:
    db = raw.db()
    if db["documents"].estimated_document_count() and not force:
        raise SystemExit("The wiki already has documents; `base load --force` wipes the databases and loads the base")
    for name in WIPE:
        db[name].delete_many({})
    q("MATCH (n) DETACH DELETE n")
    for bucket in (config.S3_BUCKET, config.REPORTS_BUCKET):
        for obj in list_keys(bucket):
            raw.client().delete_object(Bucket=bucket, Key=obj["Key"])
    for name in COLLECTIONS:
        rows = json_util.loads((src / "mongo" / f"{name}.json").read_text())
        if rows:
            db[name].insert_many(rows)
        print(f"  mongo {name}: {len(rows)}")
    graph = json.loads((src / "graph.json").read_text())
    constraints()
    by_labels: dict[tuple, list] = {}
    for n in graph["nodes"]:
        by_labels.setdefault(tuple(n["labels"]), []).append({"eid": n["eid"], "props": n["props"]})
    for labels, rows in by_labels.items():
        for i in range(0, len(rows), 1000):
            q(f"UNWIND $rows AS r CREATE (n:{':'.join(f'`{x}`' for x in labels)}) SET n = r.props, n._eid = r.eid",
              rows=rows[i:i + 1000])
    q("CREATE INDEX base_eid IF NOT EXISTS FOR (n:Concept) ON (n._eid)")
    by_type: dict[str, list] = {}
    for r in graph["relationships"]:
        by_type.setdefault(r["type"], []).append(r)
    for typ, rows in by_type.items():
        for i in range(0, len(rows), 1000):
            q(f"""UNWIND $rows AS r MATCH (a {{_eid: r.a}}), (b {{_eid: r.b}})
                  CREATE (a)-[x:`{typ}`]->(b) SET x = r.props""", rows=rows[i:i + 1000])
    q("MATCH (n) WHERE n._eid IS NOT NULL REMOVE n._eid")
    print(f"  graph: {len(graph['nodes'])} nodes, {len(graph['relationships'])} relationships")
    n = 0
    for path in sorted((src / "reports").rglob("*")):
        if path.is_file():
            key = str(path.relative_to(src / "reports"))
            raw.client().put_object(Bucket=config.REPORTS_BUCKET, Key=key, Body=path.read_bytes(),
                                    ContentType="text/markdown" if key.endswith(".md") else "application/json")
            n += 1
    print(f"  reports: {n} files")
    files = json.loads((src / "raw_files.json").read_text())
    missing = 0
    docs = {d["raw_key"]: d for d in db["documents"].find({}, {"raw_key": 1, "sha256": 1, "pages": 1, "course": 1,
                                                               "kind": 1})}
    probs = {d["problem"]["raw_key"]: d for d in db["documents"].find({"problem": {"$ne": None}}, {"problem": 1})}
    for key, rel in files.items():
        path = config.DATA_DIR / rel
        if not path.exists():
            missing += 1
            continue
        meta = {"source": "base"}
        if d := docs.get(key):
            meta |= {"sha256": d["sha256"], "pages": str(d["pages"]), "course": d["course"], "kind": d["kind"]}
        elif p := probs.get(key):
            meta |= {"sha256": p["problem"]["sha256"], "pages": str(p["problem"]["pages"])}
        raw.client().put_object(Bucket=config.S3_BUCKET, Key=key, Body=path.read_bytes(),
                                ContentType="application/pdf", Metadata=meta)
    print(f"  raw bucket: {len(files) - missing} PDFs from {config.DATA_DIR}"
          + (f", {missing} missing (mock-data not complete)" if missing else ""))
