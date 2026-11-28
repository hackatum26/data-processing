"""Per-document flow: every stage of one document as a small DAG, sections in parallel.

    ingest ─ graph skeleton ─┬─ stats audit + notes (lectures only) ──────────────────────────────────┐
                             └─ structure (lectures: title + sections) ─┬─ summary §1 ─┐              │
                                                                        ├─ summary §2 ─┼─ concepts ─ wiki pages ┴─ eval ─ done
                                                                        └─ summary §n ─┘  (+ root agent)

LLM latency is dominated by output length (~250 tokens/s), not by the number of calls, so a document finishes in about
the time of its slowest chain instead of the sum of all its calls. All LLM calls of all documents share one thread
pool (PARALLEL_CALLS); Bedrock throttling is retried by botocore. Every step reuses the stage modules (same prompts,
same fingerprints), so a rerun skips finished work.

Progress goes to MongoDB `jobs` (one event per step: {doc, stage, section, status, text, at}), which the upload command
prints as a timeline and a frontend can poll.

Base documents (`source: "base"`, loaded from the base/ snapshot) are never processed: the base is curated by hand,
so a new prompt version must not redo its concepts or pages. Re-uploading a base lecture makes it an upload.
"""

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from functools import cache

from pymongo import MongoClient

from . import (
    catalog,
    config,
    evaluate,
    graph_seed,
    lecture_stats,
    llm,
    raw,
    structure,
    summarize,
    wiki,
)
from . import concepts as concepts_mod


@cache
def jobs():
    return MongoClient(config.MONGO_URI)[config.MONGO_DB]["jobs"]


def event(doc_id: str, stage: str, status: str = "ok", text: str = "", **detail) -> None:
    jobs().insert_one({"doc": doc_id, "stage": stage, "status": status, "text": text, "at": datetime.now(UTC),
                       **detail})


class Flow:
    def __init__(self, cat: catalog.Catalog, parallel_docs: int = 8, parallel_calls: int | None = None):
        self.cat = cat
        self.calls = ThreadPoolExecutor(parallel_calls or config.PARALLEL_CALLS, thread_name_prefix="call")
        self.docs = ThreadPoolExecutor(parallel_docs, thread_name_prefix="doc")
        self.summarizer = summarize.Summarizer(cat)
        self.stats_one = lecture_stats._worker(cat)
        self.stop = threading.Event()
        self.fatal: llm.FatalLLMError | None = None
        self._lock = threading.Lock()
        self._in_flight: dict[str, Future] = {}

    # ---------- scheduling ----------

    def submit(self, doc: catalog.Document) -> Future | None:
        """Process one document in the background (no-op while it is already running)."""
        with self._lock:
            if doc.id in self._in_flight or self.stop.is_set():
                return None
            fut = self.docs.submit(self._run, doc)
            self._in_flight[doc.id] = fut
        fut.add_done_callback(lambda _: self._done(doc.id))
        return fut

    def _done(self, doc_id: str) -> None:
        with self._lock:
            self._in_flight.pop(doc_id, None)

    def busy(self) -> bool:
        with self._lock:
            return bool(self._in_flight)

    def run_all(self, docs: list[catalog.Document]) -> None:
        """Process documents and wait; raises the first fatal LLM error (expired key, model denied)."""
        wait([f for f in (self.submit(d) for d in docs) if f])
        if self.fatal:
            raise self.fatal

    def _guard(self, doc_id: str, stage: str, fn, *args):
        if self.stop.is_set():
            return None
        try:
            return fn(*args)
        except llm.FatalLLMError as exc:
            self.fatal = self.fatal or exc
            self.stop.set()
            event(doc_id, stage, "stopped", "Bedrock key / model problem, see the worker log")
        except Exception as exc:  # noqa: BLE001 - one failing step must not stop the other documents
            msg = f"{type(exc).__name__}: {llm.scrub(exc)}"
            print(f"  {doc_id} {stage}: {msg}")
            event(doc_id, stage, "error", msg)
        return None

    # ---------- one document ----------

    def _run(self, d: catalog.Document) -> None:
        found = raw.indexed([d])
        if not found:
            return
        doc = found[0]
        if doc.get("source") == "base":  # curated snapshot: never redone by the pipeline
            return
        graph_seed.seed_documents([d], self.cat)
        stats_job = (self.calls.submit(self._guard, d.id, "stats", self._stats, doc)
                     if lecture_stats.plan([d]) else None)  # runs next to everything else, joined at the end
        if structure.plan([d]):
            if not self._guard(d.id, "structure", self._structure, doc):
                if stats_job:
                    stats_job.result()
                return
            doc = raw.indexed([d])[0]
            graph_seed.seed_documents([d], self.cat)
        self.summarizer.start(doc)
        pending = next((p.sections for p in summarize.plan([d])), [])
        if pending:
            data, problem = self.summarizer.pdf(doc)
            event(d.id, "summary", "running", f"{len(pending)} sections in parallel")
            wait([self.calls.submit(self._guard, d.id, "summary", self._section, doc, s, data, problem)
                  for s in pending])
        if self.stop.is_set():
            return
        status = self.summarizer.finish(doc)
        if pending:
            sumdoc = summarize.summaries().find_one({"_id": d.id}, {"sections_done": 1, "sections_total": 1})
            event(d.id, "summary", status, f"summary {status}: {sumdoc['sections_done']}/{sumdoc['sections_total']}"
                                           " sections")
        result = None
        todo = concepts_mod.plan([d])
        if todo:
            result = self._guard(d.id, "concepts", self._concepts, todo[0])
        if result is not None or not wiki.pages().find_one({"_id": f"lecture/{d.id}"}, {"_id": 1}):
            self._guard(d.id, "wiki", self._wiki, d.id, result)
        if stats_job:
            stats_job.result()
        if not self.stop.is_set():
            self._guard(d.id, "eval", self._eval, d.id)
            event(d.id, "done", "ok", "all results stored")

    def _structure(self, doc: dict) -> bool:
        event(doc["_id"], "structure", "running", f"finding the main sections of {doc['pages']} pages")
        secs = structure.run_one(doc, self.cat)
        if secs is None:
            event(doc["_id"], "structure", "failed", "no structure, see the worker log")
            return False
        title = raw.documents().find_one({"_id": doc["_id"]}, {"title": 1})["title"]
        event(doc["_id"], "structure", "ok", f"\"{title}\": " + "; ".join(f"§{s.index} {s.title} (p. {s.start}–{s.end})"
                                                                         for s in secs))
        return True

    def _section(self, doc: dict, s: catalog.Section, data: bytes, problem: bytes | None) -> None:
        t = time.monotonic()
        status = self.summarizer.section(doc, s, data, problem)
        key = summarize.section_key(s)
        sec = (summarize.summaries().find_one({"_id": doc["_id"]}, {f"sections.{key}": 1}) or {}).get(
            "sections", {}).get(key, {})
        heads = [b["heading"] for b in sec.get("blocks") or [] if b["heading"]]
        event(doc["_id"], "summary", status, f"§{s.index} {s.title}: {len(heads)} blocks"
              + (f" ({'; '.join(heads[:3])}{' …' if len(heads) > 3 else ''})" if heads else ""),
              section=s.index, seconds=round(time.monotonic() - t, 1))

    def _stats(self, doc: dict) -> None:
        event(doc["_id"], "stats", "running", "rating every page and concept of the slides")
        self.stats_one(doc, self.stop)
        st = lecture_stats.collection().find_one({"_id": doc["_id"]})
        if st:
            event(doc["_id"], "stats", "ok",
                  f"informativity {lecture_stats.star_text(st['informativity']['stars'])}, "
                  f"self-containedness {lecture_stats.star_text(st['self_containedness']['stars'])}")

    def _concepts(self, sumdoc: dict) -> dict | None:
        event(sumdoc["_id"], "concepts", "running", "placing the document's concepts into the graph")
        r = concepts_mod.run_one(sumdoc, self.cat)
        if r is None:
            event(sumdoc["_id"], "concepts", "failed", "concept call failed, see the worker log")
            return None
        new = ", ".join(r["new"][:8]) + (" …" if len(r["new"]) > 8 else "")
        event(sumdoc["_id"], "concepts", "ok",
              f"{len(r['new'])} new concepts{f' ({new})' if new else ''}, {len(r['primary'])} taught, "
              f"{r['terms']} glossary terms ({r['known_terms']} already in the wiki), {r['uses']} uses"
              + (f"; new upper levels: {', '.join(r['roots'])}" if r["roots"] else ""),
              new=r["new"], roots=r["roots"])
        return r

    def _eval(self, doc_id: str) -> None:
        r = evaluate.document_checks(doc_id)
        first = (r["checks"] + r["graph"] + r["pages"])[:3]
        event(doc_id, "eval", "ok" if not r["issues"] else "warning",
              f"{len(r['checks'])} summary, {len(r['graph'])} graph, {len(r['pages'])} page issues"
              + (f": {'; '.join(first)}" if first else ""), issues=r["issues"])

    def _wiki(self, doc_id: str, result: dict | None) -> None:
        event(doc_id, "wiki", "running", "updating the wiki pages")
        r = wiki.update(doc_id, self.cat, result, self.calls)
        names = [p.split("/", 1)[1] for p in r["created"] + r["updated"]]
        event(doc_id, "wiki", "ok", f"{len(r['created'])} pages created, {len(r['updated'])} updated"
              + (f" ({', '.join(names[:8])}{' …' if len(names) > 8 else ''})" if names else "")
              + f", lecture/{doc_id}, course/{doc_id.split('/')[0]}, glossary", **r)
