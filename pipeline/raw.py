"""(1) Raw DB: lecture PDFs stored unchanged in a Garage S3 bucket."""

from functools import cache

import boto3
from botocore.config import Config

from . import config


@cache
def client():
    return boto3.client(
        "s3",
        endpoint_url=config.S3_ENDPOINT,
        aws_access_key_id=config.S3_ACCESS_KEY,
        aws_secret_access_key=config.S3_SECRET_KEY,
        region_name="garage",
        config=Config(
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def upload() -> list[str]:
    keys = []
    for pdf in sorted(config.DATA_DIR.glob(config.LECTURE_GLOB)):
        key = pdf.relative_to(config.DATA_DIR).as_posix()
        client().upload_file(str(pdf), config.S3_BUCKET, key, ExtraArgs={"ContentType": "application/pdf"})
        print(f"  uploaded s3://{config.S3_BUCKET}/{key}")
        keys.append(key)
    return keys


def list_keys() -> list[str]:
    pages = client().get_paginator("list_objects_v2").paginate(Bucket=config.S3_BUCKET)
    return [obj["Key"] for page in pages for obj in page.get("Contents", []) if obj["Key"].endswith(".pdf")]


def get(key: str) -> bytes:
    return client().get_object(Bucket=config.S3_BUCKET, Key=key)["Body"].read()
