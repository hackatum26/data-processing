"""(1) Raw DB: PDFs stored unchanged in Garage (S3) + an index of them in MongoDB (`documents`).

Users upload into the `queue` bucket ({course}/{lecture|exercise|reading}/…pdf, see ingest.py). Ingested PDFs are
stored under the same key in the `raw` bucket (the done mirror), metadata sha256 + pages + kind.
`documents` (one per lecture / exercise / reading document) is what the later stages read, never the input folders:
    {_id: "ml/2.1" | "ml/exercise/exam-2019", course, kind, no, title, pdf_path (= raw key), pdf_rel, raw_key, sha256,
     pages, problem: {raw_key, sha256, pages, pdf_path} | null, content_sha256, sections: [{index, title, start, end}],
     structured: bool, lecture: "ml/2.1" | null (exercise / reading of that lecture; null = whole course),
     source: "base" (loaded from the base/ snapshot) | "upload" (added by a professor; only these get lecture statistics)}
Lectures are indexed with sections [] and structured false; the structure agent (structure.py) adds title + sections.
`courses` is the course registry: {_id, folder, title, label, created_at}.
An exercise with a solution file is indexed by its solution file (it restates the problems, checked on all ML / I2DL
exams); `problem` points to the problem sheet, which is stored in the raw bucket too.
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

MAX_PAGES_PER_CALL = 100  # Claude on Bedrock: PDF pages per request
READING_CHUNK = 20  # pages per reading call
EXERCISE_CHUNK = 4  # pages per exercise call: full worked solutions are long, one call per exam would hit max_tokens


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
def db():
    return MongoClient(config.MONGO_URI)[config.MONGO_DB]


def documents():
    return db()["documents"]


def courses():
    return db()["courses"]


def register_course(course: catalog.Course) -> None:
    courses().update_one({"_id": course.id}, {"$setOnInsert": {
        "folder": course.folder, "title": course.title, "label": course.label, "created_at": datetime.now(UTC)}},
        upsert=True)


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
        Metadata={"sha256": sha, "pages": str(pages), "course": doc.course, "kind": doc.kind,  # ASCII only
                  "source": doc.source},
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


def sections_for(doc: catalog.Document, reader: PdfReader) -> list[catalog.Section]:
    pages = len(reader.pages)
    if doc.kind == "lecture":  # sections come from the structure agent
        return []
    if doc.kind == "exercise":  # fixed chunks of <= 4 pages, summarized in parallel; exam bookmarks are per
        # sub-question (1-2 pages), the prompt assigns each problem to the chunk where it starts instead
        return catalog.outline_sections(doc.title, pages, [], single_max=EXERCISE_CHUNK + 1, max_pages=EXERCISE_CHUNK)
    # reading: outline chapters, at most READING_CHUNK pages (a 40-page chapter summary hit max_tokens)
    return catalog.outline_sections(doc.title, pages, outline(reader), single_max=READING_CHUNK, max_pages=READING_CHUNK)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def store(doc: catalog.Document, cat: catalog.Catalog, data: bytes, sol_data: bytes | None = None) -> str:
    """Put a document (and its solution) into the raw bucket and index it. Returns uploaded / unchanged."""
    register_course(cat.courses[doc.course])
    reader = PdfReader(BytesIO(data))
    pages, sha = len(reader.pages), _sha(data)
    problem = None
    if sol_data is not None:  # the solution file restates the problems: it becomes the document
        changed_problem = _put(doc.raw_key, data, sha, pages, doc)
        problem = {"raw_key": doc.raw_key, "sha256": sha, "pages": pages, "pdf_path": doc.raw_key}
        doc.pdf_rel, doc.raw_key = doc.solution_rel, doc.solution_raw_key
        doc.solution_rel = doc.solution_raw_key = None
        data, reader = sol_data, PdfReader(BytesIO(sol_data))
        pages, sha = len(reader.pages), _sha(sol_data)
    changed = _put(doc.raw_key, data, sha, pages, doc) or (problem is not None and changed_problem)
    content_sha = _sha(f"{sha}|{problem['sha256'] if problem else ''}".encode())
    old = documents().find_one({"_id": doc.id}, {"content_sha256": 1, "structured": 1, "title": 1, "sections": 1})
    fields = {"course": doc.course, "kind": doc.kind, "no": doc.no, "lecture": doc.lecture, "source": doc.source, "pdf_path": doc.raw_key, "pdf_rel": doc.pdf_rel,
              "raw_key": doc.raw_key, "sha256": sha, "pages": pages, "solution": None, "problem": problem,
              "content_sha256": content_sha, "updated_at": datetime.now(UTC)}
    if not (old and old.get("content_sha256") == content_sha and old.get("structured")):  # keep agent sections
        sections = sections_for(doc, reader)
        fields |= {"title": doc.title, "structured": doc.kind != "lecture",
                   "sections": [{"index": s.index, "title": s.title, "start": s.start, "end": s.end} for s in sections]}
    documents().update_one({"_id": doc.id}, {"$set": fields}, upsert=True)
    sections = fields.get("sections", old.get("sections") if old else [])
    extra = f" (solution file; problem sheet {problem['pages']} p.)" if problem else ""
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
    return [catalog.Document(d["course"], d["no"], d["title"], d.get("pdf_rel") or "", kind=d["kind"],
                             raw_key=d["raw_key"]) for d in rows]


def _natural(text: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def indexed(docs: list[catalog.Document]) -> list[dict]:
    """Index entries for the selected documents, in selection order; warns about documents not uploaded yet."""
    found = {d["_id"]: d for d in documents().find({"_id": {"$in": [doc.id for doc in docs]}})}
    missing = [doc.id for doc in docs if doc.id not in found]
    if missing:
        print(f"  not in the Raw DB yet (ingest first): {', '.join(missing[:5])}{' …' if len(missing) > 5 else ''}")
    return [found[doc.id] for doc in docs if doc.id in found]
