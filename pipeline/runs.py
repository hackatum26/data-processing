"""Per-call log in MongoDB (`runs` collection): shows cost, latency and where a run stopped (e.g. on an expired key).
Never stores prompts, responses or keys."""

import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from functools import cache

from pymongo import MongoClient

from . import config

RUN_ID = uuid.uuid4().hex[:12]


@cache
def db():
    return MongoClient(config.MONGO_URI)[config.MONGO_DB]


def log(stage: str, item: str, provider: str, model: str, usage, latency_s: float, status: str, error: str | None = None):
    db()["runs"].insert_one(
        {
            "run_id": RUN_ID,
            "at": datetime.now(UTC),
            "stage": stage,
            "item": item,
            "provider": provider,
            "model": model,
            **asdict(usage),
            "latency_s": round(latency_s, 2),
            "status": status,
            "error": error,
        }
    )


def avg_latency(stage: str, model: str, default: float) -> float:
    rows = list(
        db()["runs"].aggregate(
            [
                {"$match": {"stage": stage, "model": model, "status": "ok"}},
                {"$sort": {"at": -1}},
                {"$limit": 50},
                {"$group": {"_id": None, "avg": {"$avg": "$latency_s"}}},
            ]
        )
    )
    return rows[0]["avg"] if rows else default
