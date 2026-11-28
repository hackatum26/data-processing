import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "mock-data"))
LECTURE_GLOB = os.environ.get("LECTURE_GLOB", "Maschinelles Lernen (TUM)/Lectures/*.pdf")

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "http://localhost:3900")
S3_ACCESS_KEY = os.environ["S3_ACCESS_KEY"]
S3_SECRET_KEY = os.environ["S3_SECRET_KEY"]
S3_BUCKET = os.environ.get("S3_BUCKET", "raw")

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = "wiki"

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_AUTH = ("neo4j", os.environ["NEO4J_PASSWORD"])

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
