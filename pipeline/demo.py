"""Live demo: a professor adds one new lecture / exercise / reading to an existing course of the wiki.

    docker compose run --rm pipeline demo "I2DL/Lectures/2.Linear.pdf" --course i2dl
    docker compose run --rm pipeline demo paper.pdf --course ml --kind reading
    docker compose run --rm pipeline demo sheet.pdf --solution solution.pdf --course dbs --kind exercise

The file is uploaded to queue/{course id}/{kind}/{file}, exactly like any other client would do it; the worker
(`docker compose up -d worker`) does all the work, this command only prints MongoDB `jobs` as a timeline. If the same
document was added before, its earlier results are removed first (otherwise the unchanged file would be skipped).
"""

import time
from datetime import UTC, datetime
from pathlib import Path

from . import catalog, config, raw
from .flow import jobs
from .graph_seed import q
from .lecture_stats import collection as stats_collection
from .summarize import summaries

ICONS = {"ingest": "⇣", "structure": "☰", "summary": "✎", "stats": "★", "concepts": "◆", "wiki": "▤", "done": "✔"}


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
    q("MATCH ()-[r:USES {doc: $d}]->() DELETE r", d=doc_id)
    q("MATCH ()-[r:DEFINED_IN {doc: $d}]->() DELETE r", d=doc_id)
    q("MATCH (d:Document {id: $d}) OPTIONAL MATCH (d)-[:HAS_SECTION]->(s) DETACH DELETE s, d", d=doc_id)
    # concepts and concept pages stay: other documents may teach them too (the wiki keeps growing)


def run(cat: catalog.Catalog, path: str, course: str, kind: str = "lecture", solution: str | None = None,
        timeout: float = 900) -> int:
    if course not in cat.courses:
        raise SystemExit(f"Unknown course {course!r}: the wiki has {', '.join(sorted(cat.courses)) or 'no courses yet'}"
                         " (python -m pipeline courses)")
    files = [resolve(path)] + ([resolve(solution)] if solution else [])
    for f in files:
        if not f.exists():
            raise SystemExit(f"Not found: {f}")
    keys = [f"{course}/{kind}/{f.name}" for f in files]
    docs = catalog.documents_from_keys(cat, keys)
    doc_id = docs[0].id
    c = cat.courses[course]
    print(f"Demo: add {files[0].name} as {kind} to {c.title} ({course}) -> s3://{config.QUEUE_BUCKET}/{keys[0]}"
          f"  (document {doc_id})")
    reset(doc_id)
    t0 = time.monotonic()
    start = datetime.now(UTC)
    size = 0
    for f, key in zip(files, keys):
        data = f.read_bytes()
        size += len(data)
        raw.client().put_object(Bucket=config.QUEUE_BUCKET, Key=key, Body=data, ContentType="application/pdf")
    print(f"  00.0 s  ⇧ uploaded {size / 1e6:.1f} MB into the queue bucket")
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
    print(f"  wiki      MongoDB Compass: wiki.wiki_pages, filter {{_id: \"lecture/{doc_id}\"}}, "
          f"{{_id: \"course/{course}\"}}, {{kind: \"concept\"}}")
    print(f"  graph     http://localhost:7474  MATCH p=(:Document {{id:'{doc_id}'}})-[:HAS_SECTION]->()"
          f"-[:COVERS]->(:Concept)-[:PART_OF*]->() RETURN p")
    return 0
