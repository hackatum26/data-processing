"""python -m pipeline <command> [options]

    watch          worker: ingest the queue bucket and process everything pending, every WATCH_INTERVAL seconds
    ingest         (1) Raw DB: queue bucket -> raw bucket (done mirror) + `documents` index in MongoDB  (no LLM)
    summarize      (2) Summary DB: section summaries -> MongoDB `summaries`                            (LLM)
    stats          lecture statistics for the lecturer (informativity, self-containedness)
                   -> MongoDB `lecture_stats` + reports bucket {course}/{lecture}.json/.md             (LLM)
    seed           (3) Graph DB: wiki taxonomy + course/document/section skeleton                     (no LLM)
    conceptualize  (3) Graph DB: sections -> wiki concepts (COVERS)                                   (LLM)
    concepts       (3) Graph DB: glossary terms, `uses` relations, new concepts                       (LLM)
    all            ingest + all stages once, in this order
    eval           compare with the wiki (concept F1, summary checks; --judge adds an LLM check)
    enqueue        development: upload local course folders (mock-data) into the queue bucket
"""

import argparse
import hashlib
import os
import sys
import time
from datetime import timedelta

from . import catalog, config, llm

STAGES = ["ingest", "summarize", "stats", "seed", "conceptualize", "concepts"]
LLM_STAGES = {"summarize": "summarize", "stats": "judge", "conceptualize": "conceptualize", "concepts": "conceptualize"}
DEFAULT_LATENCY = {"summarize": 20.0, "conceptualize": 6.0}  # seconds per call, Phase 0 numbers (Haiku 5.5)
TOKENS_PER_PAGE = 1750  # Phase 0: 34-page PDF ~ 59k input tokens


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="pipeline", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", nargs="?", default="all", choices=[*STAGES, "all", "eval", "enqueue", "watch"])
    ap.add_argument("--courses", default=",".join(config.COURSES),
                    help="course ids, e.g. ml,i2dl, or 'all' (default: %(default)s; watch: all)")
    ap.add_argument("--kinds", default=",".join(config.KINDS),
                    help="lecture,exercise,reading or 'all' (default: %(default)s; watch: all)")
    ap.add_argument("--only", action="append", help="document id or prefix, e.g. ml/2.1 or ml/exercise (repeatable)")
    ap.add_argument("--limit", type=int, help="at most N documents")
    ap.add_argument("--force", action="store_true", help="redo sections even if they are up to date")
    ap.add_argument("--dry-run", action="store_true", help="show pending work and an estimate; no writes, no LLM calls")
    ap.add_argument("--allow-partial", action="store_true", help="start even if the key expires before the run ends")
    ap.add_argument("--judge", action="store_true", help="eval: also run the LLM judge against wiki key points")
    ap.add_argument("--concurrency", type=int, default=2, help="documents processed in parallel (default: %(default)s)")
    return ap.parse_args(argv)


def _filters(args) -> tuple[list[str] | None, list[str] | None]:
    courses = None if args.courses == "all" else [c for c in args.courses.split(",") if c]
    kinds = None if args.kinds == "all" else [k for k in args.kinds.split(",") if k]
    bad = [k for k in kinds or [] if k not in catalog.KINDS]
    if bad:
        raise SystemExit(f"Unknown kind {bad[0]!r}: use {', '.join(catalog.KINDS)}")
    if args.only:  # --only implies its course and kind
        courses, kinds = None, None
    return courses, kinds


def select(cat: catalog.Catalog, args, courses=None, kinds=None) -> list[catalog.Document]:
    """Documents from the Raw DB index (ingested from the queue)."""
    from . import raw

    return cat.select(raw.index_documents(courses, kinds), args.only, args.limit)


def estimate(docs, args) -> tuple[int, int, timedelta]:
    """(summarize calls, input tokens, duration) of the pending LLM work. Reads MongoDB, writes nothing."""
    from . import lecture_stats, raw, runs, summarize

    calls = tokens = 0
    for p in summarize.plan(docs, args.force):
        pages = p.doc["pages"] + ((p.doc.get("solution") or {}).get("pages") or 0)
        calls += len(p.sections)
        if p.doc["kind"] == "exercise" and pages <= raw.MAX_PAGES_PER_CALL:  # whole sheet + solution per call
            tokens += pages * TOKENS_PER_PAGE * len(p.sections)
        else:  # only the section's pages per call
            tokens += sum(s.end - s.start + 1 for s in p.sections) * TOKENS_PER_PAGE
    model = llm.provider().model_id("summarize")
    secs = calls * (runs.avg_latency("summarize", model, DEFAULT_LATENCY["summarize"])
                    + runs.avg_latency("conceptualize", model, DEFAULT_LATENCY["conceptualize"]))
    stats_todo = len(lecture_stats.plan(docs, args.force))
    secs += stats_todo * 35
    print(f"  pending: {calls} sections, {stats_todo} lecture reports; ~{tokens / 1e6:.1f} M input tokens (summaries)")
    return calls, tokens, timedelta(seconds=secs / max(1, args.concurrency))


def run_stages(cat: catalog.Catalog, docs: list[catalog.Document], stages: list[str], args) -> None:
    for stage in stages:
        if stage == "summarize":
            from . import summarize

            print("(2) Summary DB: section summaries -> MongoDB")
            summarize.run(summarize.plan(docs, args.force), cat, args.concurrency)
        elif stage == "stats":
            from . import lecture_stats

            print(f"Lecture statistics -> MongoDB lecture_stats + s3://{config.REPORTS_BUCKET}/")
            lecture_stats.run(lecture_stats.plan(docs, args.force), cat, args.concurrency)
        elif stage == "seed":
            from . import graph_seed

            print("(3) Graph DB: taxonomy + document skeleton -> Neo4j")
            graph_seed.run(docs, cat)
        elif stage == "conceptualize":
            from . import conceptualize

            print("(3) Graph DB: sections -> wiki concepts")
            conceptualize.run(conceptualize.plan(docs, args.force), cat, args.concurrency)
        elif stage == "concepts":
            from . import concepts

            print("(3) Graph DB: glossary terms, uses, new concepts")
            concepts.run(concepts.plan(docs, args.force), cat, args.concurrency)


def has_llm_work(docs: list[catalog.Document]) -> bool:
    from . import concepts, conceptualize, lecture_stats, summarize

    return (any(p.sections for p in summarize.plan(docs)) or bool(lecture_stats.plan(docs))
            or bool(conceptualize.plan(docs)) or bool(concepts.plan(docs)))


def watch(cat: catalog.Catalog, args) -> int:
    """Worker loop: ingest the queue, then process all pending work. Without a usable Bedrock key it keeps
    ingesting and pauses the LLM stages (refresh the key in .env, then `docker compose up -d pipeline`)."""
    from . import graph_seed, ingest, preflight

    paused_key = None  # hash of the key that failed preflight
    preflight_ok_until = 0.0
    seeded = False
    print(f"Watching s3://{config.QUEUE_BUCKET}/ every {config.WATCH_INTERVAL} s")
    while True:
        try:
            stored = ingest.ingest(cat)
            docs = select(cat, args)
            if docs and (stored or not seeded):  # taxonomy + skeleton of the new documents (all on the first tick)
                graph_seed.run([d for d in docs if d.id in stored] if seeded else docs, cat)
                seeded = True
            key_hash = hashlib.sha256(os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "").encode()).hexdigest()
            if paused_key != key_hash and has_llm_work(docs):
                if time.time() > preflight_ok_until:
                    preflight.check(list(dict.fromkeys(LLM_STAGES.values())), None, allow_partial=True)
                    preflight_ok_until = time.time() + 600
                run_stages(cat, docs, ["summarize", "stats", "conceptualize", "concepts"], args)
        except llm.FatalLLMError as exc:
            paused_key = hashlib.sha256(os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "").encode()).hexdigest()
            print(f"\n{exc}\nLLM stages paused; ingesting continues. After updating .env: docker compose up -d pipeline\n",
                  file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - keep the worker alive (DB restart, network); retried next tick
            print(f"  watch: {type(exc).__name__}: {llm.scrub(exc)}", file=sys.stderr)
        time.sleep(config.WATCH_INTERVAL)


def main(argv=None) -> int:
    args = parse_args(argv)
    cat = catalog.load()
    courses, kinds = _filters(args)

    if args.command == "enqueue":
        from . import ingest

        ingest.enqueue(cat, courses or list(cat.courses), kinds or list(catalog.KINDS), args.only)
        return 0
    if args.command == "watch":
        args.courses = args.kinds = "all"
        return watch(cat, args)
    if args.command == "eval":
        from . import evaluate

        docs = select(cat, args, courses, kinds)
        if args.judge:
            from . import preflight

            try:
                preflight.check(["judge"], None, args.allow_partial)
            except llm.FatalLLMError as exc:
                print(f"\n{exc}", file=sys.stderr)
                return 2
        print(f"Evaluating {len(docs)} documents against the wiki")
        evaluate.run(docs, cat, args.judge)
        return 0

    stages = STAGES if args.command == "all" else [args.command]
    if "ingest" in stages:
        from . import ingest

        if args.dry_run:
            ready, settling, bad = ingest.pending()
            print(f"queue: {len(ready)} files ready, {len(settling)} still uploading, {len(bad)} with unknown layout")
        else:
            print(f"(1) Raw DB: s3://{config.QUEUE_BUCKET}/ -> s3://{config.S3_BUCKET}/ + documents index")
            ingest.ingest(cat)
        stages = [s for s in stages if s != "ingest"]
        if not stages:
            return 0

    docs = select(cat, args, courses, kinds)
    print(f"{len(docs)} documents in the Raw DB selected, stages: {', '.join(stages)}")
    if not docs:
        return 0
    llm_tasks = [LLM_STAGES[s] for s in stages if s in LLM_STAGES]
    est = None
    if llm_tasks:
        _, _, est = estimate(docs, args)
        print(f"  ~{est.total_seconds() / 60:.0f} min with concurrency {args.concurrency}")
    if args.dry_run:
        for doc in docs:
            print(f"    {doc.id:50} {doc.kind:8} {doc.raw_key}")
        return 0
    try:
        if llm_tasks:
            from . import preflight

            preflight.check(llm_tasks, est, args.allow_partial)
        run_stages(cat, docs, stages, args)
    except llm.FatalLLMError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
