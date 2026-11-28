"""Live demo: upload one lecture into the queue like a user would and print what the worker does, as a timeline.

    docker compose run --rm pipeline demo "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf"

The worker (`docker compose up -d worker`) does all the work; this command only uploads and reads MongoDB `jobs`.
The lecture's earlier results are removed first, otherwise the unchanged file would simply be skipped.
"""

import time
from datetime import UTC, datetime
from pathlib import Path

from . import catalog, config, raw
from .flow import jobs
from .graph_seed import q
from .lecture_stats import collection as stats_collection
from .summarize import summaries

ICONS = {"ingest": "⇣", "summary": "✎", "mapping": "⤳", "stats": "★", "concepts": "◆", "done": "✔"}


def resolve(path: str) -> Path:
    """A file under DATA_DIR (mock-data): relative to it, or a local path containing /mock-data/."""
    if "/mock-data/" in path:
        path = path.split("/mock-data/", 1)[1]
    p = Path(path)
    return p if p.is_absolute() else config.DATA_DIR / p


def reset(doc_id: str) -> None:
    """Remove a document's results from all three databases (its queue/raw files are replaced by the upload)."""
    old = raw.documents().find_one({"_id": doc_id})
    if old:
        for key in [old["raw_key"], *([old["problem"]["raw_key"]] if old.get("problem") else [])]:
            raw.client().delete_object(Bucket=config.S3_BUCKET, Key=key)
    course, _, no = doc_id.partition("/")
    for suffix in (".json", ".md"):
        raw.client().delete_object(Bucket=config.REPORTS_BUCKET, Key=f"{course}/{no}{suffix}")
    for coll in (raw.documents(), summaries(), stats_collection()):
        coll.delete_one({"_id": doc_id})
    jobs().delete_many({"doc": doc_id})
    q("MATCH ()-[r:USES {source: 'llm', doc: $d}]->() DELETE r", d=doc_id)
    q("MATCH (p:ProposedConcept)-[:FROM_DOCUMENT]->(:Document {id: $d}) DETACH DELETE p", d=doc_id)
    q("MATCH (d:Document {id: $d}) OPTIONAL MATCH (d)-[:HAS_SECTION]->(s) DETACH DELETE s, d", d=doc_id)


def run(cat: catalog.Catalog, path: str, course: str, timeout: float = 600) -> int:
    src = resolve(path)
    if not src.exists():
        raise SystemExit(f"Not found: {src}")
    key = f"{course}/lecture/{src.name}"
    docs = catalog.documents_from_keys(cat, [key])
    doc_id = docs[0].id
    print(f"Demo: {src.name} -> s3://{config.QUEUE_BUCKET}/{key}  (document {doc_id})")
    reset(doc_id)
    data = src.read_bytes()
    t0 = time.monotonic()
    start = datetime.now(UTC)
    raw.client().put_object(Bucket=config.QUEUE_BUCKET, Key=key, Body=data, ContentType="application/pdf")
    print(f"  00.0 s  ⇧ uploaded {len(data) / 1e6:.1f} MB into the queue bucket")
    seen = 0
    while time.monotonic() - t0 < timeout:
        events = list(jobs().find({"doc": doc_id, "at": {"$gte": start}}).sort("at", 1))
        for e in events[seen:]:
            secs = (e["at"].replace(tzinfo=UTC) - start).total_seconds()
            mark = "" if e["status"] in ("ok", "running", "done") else f" [{e['status']}]"
            print(f"  {secs:4.1f} s  {ICONS.get(e['stage'], '·')} {e['stage']:<8} {e['text']}{mark}")
            if e["stage"] == "done" or e["status"] == "stopped":
                return _results(doc_id, secs)
        seen = len(events)
        time.sleep(0.3)
    print(f"  no result after {timeout:.0f} s: is the worker running? docker compose up -d worker")
    return 1


def _results(doc_id: str, total: float) -> int:
    course, _, no = doc_id.partition("/")
    s = summaries().find_one({"_id": doc_id}, {"sections": 1})
    blocks = sum(len(x.get("blocks") or []) for x in (s or {}).get("sections", {}).values())
    print(f"\nDone in {total:.0f} s: {len(s.get('sections', {})) if s else 0} sections, {blocks} summary blocks.")
    print("Show:")
    print(f"  summary   MongoDB Compass: wiki.summaries, filter {{_id: \"{doc_id}\"}} (field markdown)")
    print(f"  report    s3://{config.REPORTS_BUCKET}/{course}/{no}.md")
    print(f"  graph     http://localhost:7474  MATCH p=(:Document {{id:'{doc_id}'}})-[:HAS_SECTION]->()"
          f"-[:COVERS]->() RETURN p")
    return 0
