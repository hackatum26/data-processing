"""Upload: what the frontend will do when a professor adds one lecture (with its exercises / exam and additional
reading from the three upload sections) to an existing course, plus a live timeline of the worker.

    docker compose run --rm pipeline upload "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf" --course ml \
        --exercise sheet_02.pdf --solution sheet_02_solution.pdf --reading bishop_ch2.pdf
    docker compose run --rm pipeline upload --course ml --lecture 2.1 --reading paper.pdf   (material for a lecture)

The files are uploaded to queue/{course}/lecture/{file}, queue/{course}/exercise/{lecture no}/{file} and
queue/{course}/reading/{lecture no}/{file}, exactly like any other client would do it; the worker
(`docker compose up -d worker`) does all the work, this command only prints MongoDB `jobs` as a timeline. If the same
documents were added before, its earlier results are removed first (otherwise the unchanged file would be skipped).
"""

import time
from datetime import UTC, datetime
from pathlib import Path

from . import catalog, config, raw
from .flow import jobs
from .graph_seed import q
from .lecture_stats import collection as stats_collection
from .summarize import summaries

ICONS = {"ingest": "⇣", "structure": "☰", "summary": "✎", "stats": "★", "concepts": "◆", "wiki": "▤", "eval": "✓", "done": "✔"}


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


def upload_plan(cat: catalog.Catalog, course: str, lecture: str | None, lecture_no: str | None,
                exercises: list[str], solutions: list[str], readings: list[str]) -> list[tuple[Path, str]]:
    """(local file, queue key) for one lecture and its material: {course}/lecture/{file},
    {course}/exercise/{lecture no}/{file}, {course}/reading/{lecture no}/{file}."""
    files: list[tuple[Path, str]] = []
    if lecture:
        src = resolve(lecture)
        files.append((src, f"{course}/lecture/{src.name}"))
        lecture_no = lecture_no or catalog.lecture_no(src.stem)
    if (exercises or readings) and not lecture_no:
        raise SystemExit("exercises / reading belong to a lecture: give the lecture PDF or --lecture NO")
    for path in [*exercises, *solutions]:
        files.append((resolve(path), f"{course}/exercise/{lecture_no}/{resolve(path).name}"))
    for path in readings:
        files.append((resolve(path), f"{course}/reading/{lecture_no}/{resolve(path).name}"))
    for f, _ in files:
        if not f.exists():
            raise SystemExit(f"Not found: {f}")
    return files


def run(cat: catalog.Catalog, course: str, lecture: str | None = None, lecture_no: str | None = None,
        exercises: list[str] | None = None, solutions: list[str] | None = None, readings: list[str] | None = None,
        timeout: float = 1200) -> int:
    """Upload one lecture (+ its exercises and reading) to an existing course and print the worker's timeline."""
    if course not in cat.courses:
        raise SystemExit(f"Unknown course {course!r}: the wiki has {', '.join(sorted(cat.courses)) or 'no courses yet'}"
                         " (python -m pipeline courses)")
    files = upload_plan(cat, course, lecture, lecture_no, exercises or [], solutions or [], readings or [])
    if not files:
        raise SystemExit("nothing to upload: give a lecture PDF and / or --exercise / --reading with --lecture NO")
    docs = catalog.documents_from_keys(cat, [k for _, k in files])
    ids = [d.id for d in docs]
    c = cat.courses[course]
    print(f"Upload to {c.title} ({course}): " + ", ".join(f"{d.kind} {d.id}" for d in docs))
    for doc_id in ids:
        reset(doc_id)
    t0 = time.monotonic()
    start = datetime.now(UTC)
    size = 0
    for f, key in files:
        data = f.read_bytes()
        size += len(data)
        raw.client().put_object(Bucket=config.QUEUE_BUCKET, Key=key, Body=data, ContentType="application/pdf")
    print(f"  00.0 s  ⇧ uploaded {len(files)} files, {size / 1e6:.1f} MB into the queue bucket")
    seen, done = 0, set()
    multi = len(ids) > 1
    while time.monotonic() - t0 < timeout:
        events = list(jobs().find({"doc": {"$in": ids}, "at": {"$gte": start}}).sort("at", 1))
        for e in events[seen:]:
            secs = (e["at"].replace(tzinfo=UTC) - start).total_seconds()
            mark = "" if e["status"] in ("ok", "running", "done") else f" [{e['status']}]"
            who = f"{e['doc'].split('/', 1)[1]:<22} " if multi else ""
            print(f"  {secs:5.1f} s  {ICONS.get(e['stage'], '·')} {who}{e['stage']:<9} {e['text']}{mark}")
            if e["stage"] == "done":
                done.add(e["doc"])
            if e["status"] == "stopped" or len(done) == len(ids):
                return _results(ids, course, secs)
        seen = len(events)
        time.sleep(0.3)
    print(f"  not finished after {timeout:.0f} s: is the worker running? docker compose up -d worker")
    return 1


def _results(ids: list[str], course: str, total: float) -> int:
    print(f"\nDone in {total:.0f} s.")
    for doc_id in ids:
        s = summaries().find_one({"_id": doc_id}, {"sections": 1, "kind": 1})
        blocks = sum(len(x.get("blocks") or []) for x in (s or {}).get("sections", {}).values())
        print(f"  {doc_id}: {len((s or {}).get('sections', {}))} sections, {blocks} summary blocks")
    lec = next((i for i in ids if "/exercise/" not in i and "/reading/" not in i), None)
    print("Show:")
    print(f"  wiki      MongoDB Compass: wiki.wiki_pages, filter {{_id: \"course/{course}\"}}"
          + (f", {{_id: \"lecture/{lec}\"}}" if lec else "") + ", {kind: \"concept\"} sorted by updated_at")
    print(f"  summary   wiki.summaries, filter {{_id: {{$in: {ids}}}}} (field markdown)")
    if lec:
        print(f"  stats     s3://{config.REPORTS_BUCKET}/{course}/{lec.split('/', 1)[1]}.md  (wiki.lecture_stats)")
        print(f"  graph     http://localhost:7474  MATCH p=(:Document {{id:'{lec}'}})-[:HAS_SECTION]->()"
              f"-[:COVERS]->(:Concept)-[:PART_OF*]->() RETURN p")
    return 0
