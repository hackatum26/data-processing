"""Queue bucket -> Raw DB. Users upload PDFs into the `queue` bucket:

    {course id}/lecture/…pdf     {course id}/exercise/…pdf     {course id}/reading/…pdf
    (course id = an existing course of the wiki, see `python -m pipeline courses`; "lectures", "exercises" also ok)
Files for an unknown course id are moved to _rejected/{key} in the queue bucket (with a `jobs` event).

`ingest` takes every queue file whose ETag / size did not change between two polls (S3 uploads are atomic; this only
guards against a client re-uploading; QUEUE_SETTLE_SECONDS adds a minimum age, default 0), builds documents (lecture number from the file name, exercises paired with their solutions, also
with files ingested earlier), stores them in the `raw` bucket under the same key + MongoDB `documents`, and then
deletes them from the queue. Files that don't fit the layout stay in the queue and are reported.
A crash between storing and deleting is harmless: the next ingest finds the same content and skips it.
"""

import time
from datetime import UTC, datetime, timedelta

from . import catalog, config, raw

_seen: dict[str, str] = {}  # key -> "etag|size" at the previous poll (the worker polls every WATCH_INTERVAL s)


def list_keys(bucket: str, prefix: str = "") -> list[dict]:
    out, token = [], None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix, **({"ContinuationToken": token} if token else {})}
        page = raw.client().list_objects_v2(**kw)
        out += page.get("Contents", [])
        if not page.get("IsTruncated"):
            return out
        token = page["NextContinuationToken"]


def _queue() -> list[dict]:
    return [o for o in list_keys(config.QUEUE_BUCKET) if not o["Key"].startswith("_rejected/")]


def pending(settle: int | None = None) -> tuple[list[str], list[str], list[str]]:
    """(ready keys, keys still settling, keys with an unknown layout) in the queue."""
    settle = config.QUEUE_SETTLE_SECONDS if settle is None else settle
    cutoff = datetime.now(UTC) - timedelta(seconds=settle)
    objs = _queue()
    if objs and not _seen:  # first poll of this process: look twice, 1 s apart
        _remember(objs)
        time.sleep(1)
        objs = _queue()
    ready, settling, bad = [], [], []
    for obj in objs:
        key = obj["Key"]
        state = f"{obj.get('ETag')}|{obj['Size']}"
        if catalog.parse_key(key) is None:
            bad.append(key)
        elif _seen.get(key) != state or obj["LastModified"] > cutoff:
            settling.append(key)
        else:
            ready.append(key)
    _remember(objs)
    return ready, settling, bad


def _remember(objs: list[dict]) -> None:
    _seen.clear()
    _seen.update({o["Key"]: f"{o.get('ETag')}|{o['Size']}" for o in objs})


def ingest(cat: catalog.Catalog, settle: int | None = None) -> list[str]:
    """Move ready queue files into the Raw DB. Returns the ids of the documents that were (re)stored."""
    ready, settling, bad = pending(settle)
    if bad:
        print(f"  queue: {len(bad)} files outside {{course}}/{{lecture|exercise|reading}}/…pdf, left in the queue: "
              f"{', '.join(bad[:3])}{' …' if len(bad) > 3 else ''}")
    if settling:
        print(f"  queue: {len(settling)} new files, ingesting at the next poll")
    catalog.refresh(cat)
    rejected = [k for k in ready if catalog.resolve_course(cat, k.split("/")[0]) is None]
    for key in rejected:
        _reject(key, f"unknown course id {key.split('/')[0]!r}; existing: {', '.join(sorted(cat.courses))}")
    ready = [k for k in ready if k not in rejected]
    if not ready:
        return []
    # pair with files of the same course / kind ingested earlier (e.g. a solution uploaded after its sheet)
    prefixes = {"/".join(k.split("/")[:2]) + "/" for k in ready}
    done = {o["Key"] for p in prefixes for o in list_keys(config.S3_BUCKET, p)}
    ready_set = set(ready)
    stored: list[str] = []
    for doc in catalog.documents_from_keys(cat, sorted(ready_set | done)):
        keys = [k for k in (doc.raw_key, doc.solution_raw_key) if k]
        if not ready_set & set(keys):
            continue  # nothing new for this document
        def read(key: str) -> bytes:
            return raw.get(key, config.QUEUE_BUCKET if key in ready_set else config.S3_BUCKET)

        data = read(doc.raw_key)
        sol = read(doc.solution_raw_key) if doc.solution_raw_key else None
        doc.source = source(doc.raw_key, config.QUEUE_BUCKET if doc.raw_key in ready_set else config.S3_BUCKET)
        raw.store(doc, cat, data, sol)
        for key in keys:
            if key in ready_set:
                raw.client().delete_object(Bucket=config.QUEUE_BUCKET, Key=key)
        stored.append(doc.id)
    return stored


def source(key: str, bucket: str) -> str:
    """'base' for the wiki's base material (uploaded by `base` with metadata source=base), else 'upload'."""
    try:
        meta = raw.client().head_object(Bucket=bucket, Key=key).get("Metadata", {})
    except Exception:  # noqa: BLE001 - missing object: treat as a normal upload
        return "upload"
    return "base" if meta.get("source") == "base" else "upload"


def _reject(key: str, reason: str) -> None:
    from .flow import event

    c = raw.client()
    c.copy_object(Bucket=config.QUEUE_BUCKET, Key=f"_rejected/{key}",
                  CopySource={"Bucket": config.QUEUE_BUCKET, "Key": key})
    c.delete_object(Bucket=config.QUEUE_BUCKET, Key=key)
    event(key, "ingest", "rejected", reason)
    print(f"  queue: rejected {key}: {reason}")


def reindex(cat: catalog.Catalog) -> list[str]:
    """Rebuild the documents index from the raw bucket (e.g. after a change of how sections are cut)."""
    keys = [o["Key"] for o in list_keys(config.S3_BUCKET)]
    ids = []
    for doc in catalog.documents_from_keys(cat, keys):
        data = raw.get(doc.raw_key)
        sol = raw.get(doc.solution_raw_key) if doc.solution_raw_key else None
        doc.source = source(doc.raw_key, config.S3_BUCKET)
        raw.store(doc, cat, data, sol)
        ids.append(doc.id)
    return ids


def register_base(cat: catalog.Catalog, courses: list[str]) -> None:
    """Register the base courses (base.toml) in MongoDB `courses`; the structure agent names them later."""
    for cid in courses:
        src = cat.base.get(cid)
        if src is None:
            raise SystemExit(f"Unknown course {cid!r} in base.toml: known are {', '.join(cat.base)}")
        course = cat.courses.get(cid) or catalog.Course(cid, src.get("title", src["folder"]), cid,
                                                         src.get("label", ""))
        cat.courses[cid] = course
        raw.register_course(course)


def upload_base(cat: catalog.Catalog, courses: list[str], kinds: list[str], only: list[str] | None = None) -> int:
    """Upload the wiki's base material (DATA_DIR = mock-data, as listed in base.toml) into the queue:
    {course id}/{kind}/{file}. The worker builds the base wiki from it."""
    register_base(cat, courses)
    docs = cat.select(cat.documents(courses, kinds, config.DATA_DIR), only)
    n = 0
    for doc in docs:
        folder = config.DATA_DIR / cat.base[doc.course]["folder"]
        for rel in [doc.pdf_rel, doc.solution_rel]:
            if not rel:
                continue
            key = f"{doc.course}/{doc.kind}/{rel.split('/')[-1] if doc.kind == 'lecture' else rel}"
            raw.client().put_object(Bucket=config.QUEUE_BUCKET, Key=key, Body=(folder / rel).read_bytes(),
                                    ContentType="application/pdf", Metadata={"source": "base"})
            n += 1
    print(f"  uploaded {n} base files ({len(docs)} documents) into s3://{config.QUEUE_BUCKET}/")
    return n
