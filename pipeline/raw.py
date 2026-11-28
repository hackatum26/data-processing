"""(1) Raw DB: PDFs stored unchanged in Garage (S3) + an index of them in MongoDB (`documents`).

Users upload into the `queue` bucket ({course}/{lecture|exercise|reading}/…pdf, see ingest.py). Ingested PDFs are
stored under the same key in the `raw` bucket (the done mirror), metadata sha256 + pages + kind.
`documents` (one per lecture / exercise / reading document) is what the later stages read, never the input folders:
    {_id: "ml/2.1" | "ml/exercise/exam-2019", course, kind, no, title, pdf_path, pdf_rel, raw_key, sha256, pages,
     solution: {raw_key, sha256, pages, pdf_path} | null, content_sha256, sections: [{index, title, start, end}], box_ids}
"""

import hashlib
import logging
import re
from datetime import UTC, datetime
from functools import cache
from io import BytesIO

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from pymongo import MongoClient
from pypdf import PdfReader

from . import catalog, config

logging.getLogger("pypdf").setLevel(logging.ERROR)  # lecture PDFs trigger many harmless parser warnings

MAX_PAGES_PER_CALL = 100  # Claude on Bedrock: PDF pages per request (problem + solution together)


@cache
def client():
    return boto3.client(
        "s3",
        endpoint_url=config.S3_ENDPOINT,
        aws_access_key_id=config.require("S3_ACCESS_KEY"),  # explicit Garage keys: never the Bedrock env credentials
        aws_secret_access_key=config.require("S3_SECRET_KEY"),
        region_name="garage",
        config=Config(
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


@cache
def documents():
    return MongoClient(config.MONGO_URI)[config.MONGO_DB]["documents"]


def get(key: str, bucket: str | None = None) -> bytes:
    return client().get_object(Bucket=bucket or config.S3_BUCKET, Key=key)["Body"].read()


def _stored_sha(key: str) -> str | None:
    try:
        return client().head_object(Bucket=config.S3_BUCKET, Key=key)["Metadata"].get("sha256")
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
            return None
        raise


def _put(key: str, data: bytes, sha: str, pages: int, doc: catalog.Document) -> bool:
    if _stored_sha(key) == sha:
        return False
    client().put_object(
        Bucket=config.S3_BUCKET, Key=key, Body=data, ContentType="application/pdf",
        Metadata={"sha256": sha, "pages": str(pages), "course": doc.course, "kind": doc.kind},  # ASCII only
    )
    return True


def outline(reader: PdfReader) -> list[tuple[int, int, str]]:
    """PDF bookmarks as [(depth, 1-based page, title)]."""
    out: list[tuple[int, int, str]] = []

    def walk(items, depth):
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
                continue
            try:
                out.append((depth, reader.get_destination_page_number(item) + 1, str(item.title or "")))
            except Exception:  # noqa: BLE001 - broken bookmarks are skipped
                pass

    try:
        walk(reader.outline, 0)
    except Exception:  # noqa: BLE001
        return []
    return out


def sections_for(doc: catalog.Document, course: catalog.Course, reader: PdfReader) -> list[catalog.Section]:
    pages = len(reader.pages)
    if doc.kind == "lecture" and doc.sections:
        return catalog.with_ranges(doc, pages, course.skip_pages.get(doc.pdf_rel))
    if doc.kind == "exercise":  # a whole sheet / exam in one call, split only if it is very long
        return catalog.outline_sections(doc.title, pages, outline(reader), single_max=MAX_PAGES_PER_CALL, max_pages=40)
    return catalog.outline_sections(doc.title, pages, outline(reader))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def store(doc: catalog.Document, cat: catalog.Catalog, data: bytes, sol_data: bytes | None = None) -> str:
    """Put a document (and its solution) into the raw bucket and index it. Returns uploaded / unchanged."""
    course = cat.courses[doc.course]
    reader = PdfReader(BytesIO(data))
    pages, sha = len(reader.pages), _sha(data)
    solution = None
    if sol_data is not None:
        sol_pages = len(PdfReader(BytesIO(sol_data)).pages)
        if pages + sol_pages > MAX_PAGES_PER_CALL:  # too long for one request: the solution repeats the questions
            print(f"  {doc.id}: problem + solution > {MAX_PAGES_PER_CALL} pages, using only the solution file")
            _put(doc.raw_key, data, sha, pages, doc)  # keep the problem file in the mirror anyway
            doc.pdf_rel, doc.raw_key = doc.solution_rel, doc.solution_raw_key
            doc.solution_rel = doc.solution_raw_key = None
            data, reader, pages, sha = sol_data, PdfReader(BytesIO(sol_data)), sol_pages, _sha(sol_data)
        else:
            solution = {"raw_key": doc.solution_raw_key, "sha256": _sha(sol_data), "pages": sol_pages,
                        "pdf_path": cat.path(doc, doc.solution_rel)}
            _put(doc.solution_raw_key, sol_data, solution["sha256"], sol_pages, doc)
    changed = _put(doc.raw_key, data, sha, pages, doc)
    sections = sections_for(doc, course, reader)
    documents().update_one({"_id": doc.id}, {"$set": {
        "course": doc.course, "kind": doc.kind, "no": doc.no, "title": doc.title, "pdf_path": cat.path(doc),
        "pdf_rel": doc.pdf_rel, "raw_key": doc.raw_key, "sha256": sha, "pages": pages, "solution": solution,
        "content_sha256": _sha(f"{sha}|{solution['sha256'] if solution else ''}".encode()),
        "sections": [{"index": s.index, "title": s.title, "start": s.start, "end": s.end} for s in sections],
        "box_ids": doc.box_ids, "updated_at": datetime.now(UTC),
    }}, upsert=True)
    extra = f" + solution ({solution['pages']} p.)" if solution else ""
    status = "stored" if changed else "unchanged"
    print(f"  {status} {doc.id}: {pages} pages{extra}, {len(sections)} sections")
    return status


def index_documents(courses: list[str] | None = None, kinds: list[str] | None = None) -> list[catalog.Document]:
    """Documents in the Raw DB index (what later stages work on), in course / kind / id order."""
    query = {}
    if courses:
        query["course"] = {"$in": courses}
    if kinds:
        query["kind"] = {"$in": kinds}
    order = {k: i for i, k in enumerate(catalog.KINDS)}
    rows = sorted(documents().find(query), key=lambda d: (d["course"], order.get(d["kind"], 9), _natural(d["_id"])))
    return [catalog.Document(d["course"], d["no"], d["title"], d.get("pdf_rel") or d["pdf_path"].split("/", 1)[-1],
                             [], d.get("box_ids") or [], kind=d["kind"], raw_key=d["raw_key"]) for d in rows]


def _natural(text: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def indexed(docs: list[catalog.Document]) -> list[dict]:
    """Index entries for the selected documents, in selection order; warns about documents not uploaded yet."""
    found = {d["_id"]: d for d in documents().find({"_id": {"$in": [doc.id for doc in docs]}})}
    missing = [doc.id for doc in docs if doc.id not in found]
    if missing:
        print(f"  not in the Raw DB yet (ingest first): {', '.join(missing[:5])}{' …' if len(missing) > 5 else ''}")
    return [found[doc.id] for doc in docs if doc.id in found]
