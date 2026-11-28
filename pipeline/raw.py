"""(1) Raw DB: lecture PDFs stored unchanged in Garage (S3), key raw/{course}/{pdf_rel}, with sha256 + page count."""

import hashlib
import urllib.parse
from dataclasses import dataclass
from functools import cache
from io import BytesIO

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from pypdf import PdfReader

from . import catalog, config


@dataclass
class RawPdf:
    key: str
    sha256: str
    pages: int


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


def key_for(lecture: catalog.Lecture) -> str:
    return f"raw/{lecture.course}/{lecture.pdf_rel}"


def page_count(data: bytes) -> int:
    return len(PdfReader(BytesIO(data)).pages)


def head(key: str) -> RawPdf | None:
    try:
        meta = client().head_object(Bucket=config.S3_BUCKET, Key=key)["Metadata"]
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
            return None
        raise
    return RawPdf(key, meta.get("sha256", ""), int(meta.get("pages", 0)))


def get(key: str) -> bytes:
    return client().get_object(Bucket=config.S3_BUCKET, Key=key)["Body"].read()


def upload(lectures: list[catalog.Lecture], cat: catalog.Catalog) -> None:
    for lec in lectures:
        path = config.DATA_DIR / cat.path(lec)
        if not path.exists():
            print(f"  missing {path} (skipped)")
            continue
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        key = key_for(lec)
        existing = head(key)
        if existing and existing.sha256 == sha:
            print(f"  unchanged s3://{config.S3_BUCKET}/{key}")
            continue
        client().put_object(
            Bucket=config.S3_BUCKET,
            Key=key,
            Body=data,
            ContentType="application/pdf",
            Metadata={  # S3 metadata must be ASCII
                "sha256": sha,
                "pages": str(page_count(data)),
                "course": lec.course,
                "lecture": urllib.parse.quote(lec.no),
            },
        )
        print(f"  uploaded s3://{config.S3_BUCKET}/{key}")
