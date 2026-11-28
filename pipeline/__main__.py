"""python -m pipeline <command> [options]

    watch          worker: ingest the queue bucket and process everything pending, every WATCH_INTERVAL seconds
    base load      load the base wiki (base/: curated ML, I2DL, Datenbanksysteme) into empty databases
    base export    write the current databases to base/ (after curating the base)
    courses        list the wiki's courses (ids for uploads)
    upload PDF     add one lecture (+ its exercises / reading) to an existing course, like the frontend will;
                   prints the worker's timeline
    ingest         (1) Raw DB: queue bucket -> raw bucket (done mirror) + `documents` index in MongoDB  (no LLM)
    structure      (1) lecture title + main sections from the slides -> `documents`                   (LLM)
    summarize      (2) Summary DB: section summaries -> MongoDB `summaries`                            (LLM)
    stats          lecture statistics for the lecturer (informativity, self-containedness)
                   -> MongoDB `lecture_stats` + reports bucket {course}/{lecture}.json/.md             (LLM)
    seed           (3) Graph DB: course/document/section skeleton                                     (no LLM)
    concepts       (3) Graph DB: concepts + hierarchy (new upper levels), COVERS, glossary, uses      (LLM)
    wiki           wiki pages in MongoDB `wiki_pages` (concept pages by the page writer)              (LLM)
    all            ingest + all stages once (per document, sections in parallel: see flow.py)
    eval           checks of summaries, concept graph and pages (no LLM)
    tree           concept tree as JSON for the API: nested hierarchy + uses / related connections (--root, --out)
    relations      one-off: uses / related connections for every concept already in the graph            (LLM)
"""

import argparse
import sys
import time
from datetime import timedelta

from . import catalog, config, llm, raw

STAGES = ["ingest", "structure", "seed", "summarize", "stats", "concepts", "wiki"]
LLM_STAGES = {"structure": "summarize", "summarize": "summarize", "stats": "judge", "concepts": "conceptualize",
              "wiki": "summarize"}
DEFAULT_LATENCY = {"summarize": 20.0, "conceptualize": 6.0}  # seconds per call, Phase 0 numbers (Haiku 5.5)
TOKENS_PER_PAGE = 1750  # Phase 0: 34-page PDF ~ 59k input tokens


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="pipeline", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", nargs="?", default="all",
                    choices=[*STAGES, "all", "eval", "base", "courses", "watch", "upload", "tree", "relations"])
    ap.add_argument("path", nargs="?", help="upload: the lecture PDF (path under mock-data or absolute); "
                                            "base: load | export")
    ap.add_argument("--course", help="upload: id of an existing course (see `courses`)")
    ap.add_argument("--root", default="computer-science", help="tree: concept id to start at (default: %(default)s)")
    ap.add_argument("--out", help="tree: write the JSON to this file instead of stdout")
    ap.add_argument("--lecture", help="upload: number of an existing lecture to add material to (default: from the PDF)")
    ap.add_argument("--exercise", action="append", default=[], help="upload: exercise sheet / exam of this lecture")
    ap.add_argument("--solution", action="append", default=[], help="upload: solution file of an exercise")
    ap.add_argument("--reading", action="append", default=[], help="upload: book chapter / publication for this lecture")
    ap.add_argument("--reindex", action="store_true", help="ingest: rebuild the documents index from the raw bucket")
    ap.add_argument("--courses", default="all", help="course ids, e.g. ml,i2dl, or 'all' (default: %(default)s)")
    ap.add_argument("--kinds", default="all", help="lecture,exercise,reading or 'all' (default: %(default)s)")
    ap.add_argument("--only", action="append", help="document id or prefix, e.g. ml/2.1 or ml/exercise (repeatable)")
    ap.add_argument("--limit", type=int, help="at most N documents")
    ap.add_argument("--force", action="store_true", help="redo sections even if they are up to date")
    ap.add_argument("--dry-run", action="store_true", help="show pending work and an estimate; no writes, no LLM calls")
    ap.add_argument("--allow-partial", action="store_true", help="start even if the key expires before the run ends")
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
    from . import lecture_stats, runs, summarize

    calls = tokens = 0
    for p in summarize.plan(docs, args.force):
        calls += len(p.sections)
        for s in p.sections:  # the section's pages (+ 1 overlap page and the aligned problem pages for exercises)
            n = s.end - s.start + 1
            tokens += (n + 1) * (2 if p.doc.get("problem") else 1) * TOKENS_PER_PAGE if p.doc["kind"] == "exercise" \
                else n * TOKENS_PER_PAGE
    model = llm.provider().model_id("summarize")
    secs = calls * runs.avg_latency("summarize", model, DEFAULT_LATENCY["summarize"])
    stats_todo = len(lecture_stats.plan(docs, args.force))
    secs += stats_todo * 35
    print(f"  pending: {calls} sections, {stats_todo} lecture reports; ~{tokens / 1e6:.1f} M input tokens (summaries)")
    return calls, tokens, timedelta(seconds=secs / max(1, config.PARALLEL_CALLS))


def run_stages(cat: catalog.Catalog, docs: list[catalog.Document], stages: list[str], args) -> None:
    from . import concepts, graph_seed, lecture_stats, structure, summarize, wiki

    for stage in stages:
        if stage == "structure":
            print("(1) lecture structure (title + main sections)")
            for doc in structure.plan(docs, args.force):
                structure.run_one(doc, cat)
        elif stage == "seed":
            print("(3) Graph DB: course / document / section skeleton -> Neo4j")
            graph_seed.run(docs, cat)
        elif stage == "summarize":
            print("(2) Summary DB: section summaries -> MongoDB")
            summarize.run(summarize.plan(docs, args.force), cat, args.concurrency)
        elif stage == "stats":
            print(f"Lecture statistics -> MongoDB lecture_stats + s3://{config.REPORTS_BUCKET}/")
            lecture_stats.run(lecture_stats.plan(docs, args.force), cat, args.concurrency)
        elif stage == "concepts":
            print("(3) Graph DB: concepts, hierarchy, COVERS, glossary, uses")
            for doc in concepts.plan(docs, args.force):  # one after another: each sees the graph of the previous
                concepts.run_one(doc, cat)
        elif stage == "wiki":
            print("Wiki pages -> MongoDB wiki_pages")
            for d in docs:
                r = wiki.update(d.id, cat, None)
                print(f"  {d.id}: {len(r['created'])} pages created, {len(r['updated'])} updated")


def list_courses(cat: catalog.Catalog) -> int:
    rows = raw.documents().aggregate([{"$group": {"_id": {"c": "$course", "k": "$kind"}, "n": {"$sum": 1}}}])
    counts: dict[str, dict[str, int]] = {}
    for r in rows:
        counts.setdefault(r["_id"]["c"], {})[r["_id"]["k"]] = r["n"]
    print(f"{'id':8} {'label':6} {'title':40} lectures exercises reading")
    for c in sorted(cat.courses.values(), key=lambda c: c.id):
        n = counts.get(c.id, {})
        print(f"{c.id:8} {c.label:6} {c.title[:40]:40} {n.get('lecture', 0):8} {n.get('exercise', 0):9} "
              f"{n.get('reading', 0):7}")
    return 0


def watch(cat: catalog.Catalog, args) -> int:
    """Worker loop: poll the queue every WATCH_INTERVAL s, ingest new files and process every document through
    flow.py (all its stages, sections in parallel). Documents already in the Raw DB are checked once at start.
    Without a usable Bedrock key it keeps ingesting and pauses the LLM work (refresh the key in .env, then
    `docker compose up -d worker`)."""
    from . import flow, ingest, preflight

    print(f"Watching s3://{config.QUEUE_BUCKET}/ every {config.WATCH_INTERVAL:g} s, "
          f"{config.PARALLEL_CALLS} LLM calls in parallel")
    fl = flow.Flow(cat, parallel_docs=args.concurrency)
    llm_ok, checked_at, first = False, 0.0, True
    while True:
        try:
            stored = ingest.ingest(cat)
            for doc_id in stored:
                d = raw.documents().find_one({"_id": doc_id}, {"pages": 1, "sections": 1, "problem": 1})
                flow.event(doc_id, "ingest", "ok", f"{d['pages']} pages"
                           + (f", {len(d['sections'])} sections" if d["sections"] else "")
                           + (" (with problem sheet)" if d.get("problem") else ""))
            if stored or first:
                docs = select(cat, args)
                todo = [d for d in docs if d.id in stored] + ([d for d in docs if d.id not in stored] if first else [])
                if todo and time.time() - checked_at > 600 and not fl.stop.is_set():
                    preflight.check(list(dict.fromkeys(LLM_STAGES.values())), None, allow_partial=True)
                    llm_ok, checked_at = True, time.time()
                if llm_ok:
                    for d in todo:  # newest uploads first
                        fl.submit(d)
                first = False
            if fl.fatal and llm_ok:
                llm_ok = False
                print(f"\n{fl.fatal}\nLLM work paused; ingesting continues. After updating .env: "
                      "docker compose up -d worker\n", file=sys.stderr)
        except llm.FatalLLMError as exc:
            llm_ok, checked_at, first = False, time.time() + 1e9, False  # paused until restart
            print(f"\n{exc}\nLLM work paused; ingesting continues. After updating .env: docker compose up -d worker\n",
                  file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - keep the worker alive (DB restart, network); retried next tick
            print(f"  watch: {type(exc).__name__}: {llm.scrub(exc)}", file=sys.stderr)
        time.sleep(config.WATCH_INTERVAL)


def main(argv=None) -> int:
    args = parse_args(argv)
    cat = catalog.load()
    courses, kinds = _filters(args)

    if args.command == "base":
        from . import base

        if args.path == "export":
            base.export()
        elif args.path == "load":
            base.load(force=args.force)
        else:
            raise SystemExit("base load | base export")
        return 0
    if args.command == "courses":
        return list_courses(cat)
    if args.command == "tree":
        from . import tree

        tree.write(args.root, args.out)
        return 0
    if args.command == "relations":
        from . import preflight, relations

        preflight.check(["conceptualize"], None, allow_partial=True)
        relations.run()
        return 0
    if args.command == "watch":
        args.courses = args.kinds = "all"
        args.concurrency = max(args.concurrency, 8)
        return watch(cat, args)
    if args.command == "upload":
        from . import upload

        if not args.course or not (args.path or args.lecture):
            raise SystemExit("upload needs --course and a lecture PDF (or --lecture NO), e.g. "
                             "upload 'I2DL/Lectures/2.Linear.pdf' --course i2dl")
        return upload.run(cat, args.course, args.path, args.lecture, args.exercise, args.solution, args.reading)
    if args.command == "eval":
        from . import evaluate

        docs = select(cat, args, courses, kinds)
        print(f"Checking {len(docs)} documents, the concept graph and the wiki pages")
        evaluate.run(docs, cat)
        return 0

    stages = STAGES if args.command == "all" else [args.command]
    if "ingest" in stages:
        from . import ingest

        if args.dry_run:
            ready, settling, bad = ingest.pending()
            print(f"queue: {len(ready)} files ready, {len(settling)} still uploading, {len(bad)} with unknown layout")
        elif args.reindex:
            print(f"(1) Raw DB: rebuilding the documents index from s3://{config.S3_BUCKET}/")
            ingest.reindex(cat)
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
        print(f"  ~{est.total_seconds() / 60:.0f} min with {config.PARALLEL_CALLS} parallel calls")
    if args.dry_run:
        for doc in docs:
            print(f"    {doc.id:50} {doc.kind:8} {doc.raw_key}")
        return 0
    try:
        if llm_tasks:
            from . import preflight

            preflight.check(llm_tasks, est, args.allow_partial)
        if args.command == "all":  # per document, all stages, sections in parallel
            from . import flow

            flow.Flow(cat, parallel_docs=args.concurrency).run_all(docs)
        else:
            run_stages(cat, docs, stages, args)
    except llm.FatalLLMError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
