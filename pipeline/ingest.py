"""Queue bucket -> Raw DB. Users upload PDFs into the `queue` bucket:

    {course}/lecture/…pdf     {course}/exercise/…pdf     {course}/reading/…pdf
    (course = wiki id like "ml" or the course name like "Maschinelles Lernen (TUM)"; "lectures", "exercises" also ok)

`ingest` takes every queue file whose ETag / size did not change between two polls (S3 uploads are atomic; this only
guards against a client re-uploading; QUEUE_SETTLE_SECONDS adds a minimum age, default 0), builds documents (lectures matched to the wiki by file name, exercises paired with their solutions, also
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


def pending(settle: int | None = None) -> tuple[list[str], list[str], list[str]]:
    """(ready keys, keys still settling, keys with an unknown layout) in the queue."""
    settle = config.QUEUE_SETTLE_SECONDS if settle is None else settle
    cutoff = datetime.now(UTC) - timedelta(seconds=settle)
    objs = list_keys(config.QUEUE_BUCKET)
    if objs and not _seen:  # first poll of this process: look twice, 1 s apart
        _remember(objs)
        time.sleep(1)
        objs = list_keys(config.QUEUE_BUCKET)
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
        raw.store(doc, cat, data, sol)
        for key in keys:
            if key in ready_set:
                raw.client().delete_object(Bucket=config.QUEUE_BUCKET, Key=key)
        stored.append(doc.id)
    return stored


def reindex(cat: catalog.Catalog) -> list[str]:
    """Rebuild the documents index from the raw bucket (e.g. after a change of how sections are cut)."""
    keys = [o["Key"] for o in list_keys(config.S3_BUCKET)]
    ids = []
    for doc in catalog.documents_from_keys(cat, keys):
        data = raw.get(doc.raw_key)
        sol = raw.get(doc.solution_raw_key) if doc.solution_raw_key else None
        raw.store(doc, cat, data, sol)
        ids.append(doc.id)
    return ids


def enqueue(cat: catalog.Catalog, courses: list[str], kinds: list[str], only: list[str] | None = None) -> int:
    """Development: upload local course folders (DATA_DIR, as selected by the wiki + sources.toml) into the queue,
    the way a user would: {course id}/{kind}/{file name}."""
    docs = cat.select(cat.documents(courses, kinds, config.DATA_DIR), only)
    n = 0
    for doc in docs:
        folder = config.DATA_DIR / cat.courses[doc.course].folder
        for rel in [doc.pdf_rel, doc.solution_rel]:
            if not rel:
                continue
            key = f"{doc.course}/{doc.kind}/{rel.split('/')[-1] if doc.kind == 'lecture' else rel}"
            raw.client().put_object(Bucket=config.QUEUE_BUCKET, Key=key, Body=(folder / rel).read_bytes(),
                                    ContentType="application/pdf")
            n += 1
    print(f"  enqueued {n} files ({len(docs)} documents) into s3://{config.QUEUE_BUCKET}/")
    return n
