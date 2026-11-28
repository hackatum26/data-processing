"""python -m pipeline [upload|summarize|seed|conceptualize|all] [options]

    upload         (1) Raw DB: PDFs -> Garage + `documents` index in MongoDB          (no LLM)
    summarize      (2) Summary DB: section summaries -> MongoDB `summaries`           (LLM)
    stats          lecture statistics for the lecturer (informativity, self-containedness)
                   -> MongoDB `lecture_stats` + Garage stats/{course}/{lecture}.json/.md (LLM)
    seed           (3) Graph DB: wiki taxonomy + course/document/section skeleton    (no LLM)
    conceptualize  (3) Graph DB: sections -> wiki concepts (COVERS)                  (LLM)
    concepts       (3) Graph DB: glossary terms, `uses` relations, new concepts      (LLM)
    all            all of the above in this order
    eval           compare with the wiki (concept F1, summary checks; --judge adds an LLM check)
"""

import argparse
import sys
from datetime import timedelta
from io import BytesIO

from . import catalog, config, llm

STAGES = ["upload", "summarize", "stats", "seed", "conceptualize", "concepts"]
LLM_STAGES = {"summarize": "summarize", "stats": "judge", "conceptualize": "conceptualize", "concepts": "conceptualize"}
DEFAULT_LATENCY = {"summarize": 20.0, "conceptualize": 6.0}  # seconds per call, Phase 0 numbers (Haiku 5.5)
TOKENS_PER_PAGE = 1750  # Phase 0: 34-page PDF ~ 59k input tokens


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="pipeline", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all", choices=[*STAGES, "all", "eval"])
    ap.add_argument("--courses", default=",".join(config.COURSES), help="course ids, e.g. ml,i2dl (default: %(default)s)")
    ap.add_argument("--kinds", default=",".join(config.KINDS),
                    help="lecture,exercise,reading (default: %(default)s)")
    ap.add_argument("--only", action="append", help="document id or prefix, e.g. ml/2.1 or ml/exercise (repeatable)")
    ap.add_argument("--limit", type=int, help="at most N documents")
    ap.add_argument("--force", action="store_true", help="redo sections even if they are up to date")
    ap.add_argument("--dry-run", action="store_true", help="show pending work and an estimate; no writes, no LLM calls")
    ap.add_argument("--allow-partial", action="store_true", help="start even if the key expires before the run ends")
    ap.add_argument("--judge", action="store_true", help="eval: also run the LLM judge against wiki key points")
    ap.add_argument("--concurrency", type=int, default=2, help="documents processed in parallel (default: %(default)s)")
    return ap.parse_args(argv)


def select(args) -> tuple[catalog.Catalog, list[catalog.Document]]:
    cat = catalog.load()
    courses = [c for c in args.courses.split(",") if c]
    kinds = [k for k in args.kinds.split(",") if k]
    bad = [k for k in kinds if k not in catalog.KINDS]
    if bad:
        raise SystemExit(f"Unknown kind {bad[0]!r}: use {', '.join(catalog.KINDS)}")
    if args.only:  # --only implies its course and kind
        courses = sorted({o.split("/")[0] for o in args.only} | set(courses))
        kinds = list(catalog.KINDS)
    docs = cat.select(cat.documents(courses, kinds, config.DATA_DIR), args.only, args.limit)
    return cat, docs


def estimate(cat, docs, args) -> tuple[int, int, int, timedelta]:
    """(documents, summarize calls, input tokens, duration) of the pending LLM work. Reads MongoDB, writes nothing."""
    from pypdf import PdfReader

    from . import raw, runs, summarize

    pending = {p.doc["_id"]: p for p in summarize.plan(docs, args.force)}
    calls = tokens = 0
    for doc in docs:
        if doc.id in pending:
            p = pending[doc.id]
            sections, pages = p.sections, p.doc["pages"] + ((p.doc.get("solution") or {}).get("pages") or 0)
        else:  # not uploaded yet: count from the local file
            reader = PdfReader(BytesIO((config.DATA_DIR / cat.path(doc)).read_bytes()))
            sections, pages = raw.sections_for(doc, cat.courses[doc.course], reader), len(reader.pages)
        calls += len(sections)
        if not sections:
            continue
        if doc.kind == "exercise" and pages <= raw.MAX_PAGES_PER_CALL:  # whole sheet + solution per call
            tokens += pages * TOKENS_PER_PAGE * len(sections)
        else:  # only the section's pages per call
            tokens += sum(s.end - s.start + 1 for s in sections) * TOKENS_PER_PAGE
    model = llm.provider().model_id("summarize")
    secs = calls * (runs.avg_latency("summarize", model, DEFAULT_LATENCY["summarize"])
                    + runs.avg_latency("conceptualize", model, DEFAULT_LATENCY["conceptualize"]))
    return len(docs), calls, tokens, timedelta(seconds=secs / max(1, min(args.concurrency, len(docs) or 1)))


def main(argv=None) -> int:
    args = parse_args(argv)
    cat, docs = select(args)
    stages = STAGES if args.stage == "all" else [args.stage]
    if args.stage == "eval":
        from . import evaluate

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
    print(f"{len(docs)} documents ({args.courses}; {args.kinds}), stages: {', '.join(stages)}")
    if not docs:
        return 0

    llm_tasks = [LLM_STAGES[s] for s in stages if s in LLM_STAGES]
    est = None
    if llm_tasks:
        n, calls, tokens, est = estimate(cat, docs, args)
        if "stats" in stages:  # 2 calls per lecture (page ratings + concepts), PDF cached for the second
            from . import lecture_stats

            done = {d["_id"] for d in lecture_stats.collection().find({}, {"_id": 1})} if not args.force else set()
            todo = [d for d in lecture_stats.eligible(docs) if d.id not in done]
            est += timedelta(seconds=len(todo) * 2 * 30 / max(1, args.concurrency))
            print(f"  stats: {len(todo)} lectures pending (2 calls each)")
        print(f"  pending: {calls} sections in {n} documents; ~{tokens / 1e6:.1f} M input tokens (summaries); "
              f"~{est.total_seconds() / 60:.0f} min with concurrency {args.concurrency}")
    if args.dry_run:
        for doc in docs:
            sol = f" + {doc.solution_rel}" if doc.solution_rel else ""
            print(f"    {doc.id:50} {doc.kind:8} {doc.pdf_rel}{sol}")
        return 0

    try:
        if llm_tasks:
            from . import preflight

            preflight.check(llm_tasks, est, args.allow_partial)
        for stage in stages:
            if stage == "upload":
                from . import raw

                print("(1) Raw DB: PDFs -> Garage + documents index")
                raw.upload(docs, cat)
            elif stage == "summarize":
                from . import summarize

                print("(2) Summary DB: section summaries -> MongoDB")
                summarize.run(summarize.plan(docs, args.force), cat, args.concurrency)
            elif stage == "stats":
                from . import lecture_stats

                print("Lecture statistics -> MongoDB lecture_stats + Garage stats/")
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
    except llm.FatalLLMError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
