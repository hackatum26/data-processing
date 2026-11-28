"""Per-document flow: every stage of one document as a small DAG, sections in parallel.

    ingest ─┬─ graph skeleton (seed, no LLM)
            ├─ stats audit + notes (lectures only) ─────────────────────────────┐
            ├─ summary §1 ─ mapping §1 ─┐                                       │
            ├─ summary §2 ─ mapping §2 ─┼─ joined summary ─ concepts (glossary) ┴─ done
            └─ summary §n ─ mapping §n ─┘

LLM latency is dominated by output length (~250 tokens/s), not by the number of calls, so a document finishes in about
the time of its slowest chain instead of the sum of all its calls. All LLM calls of all documents share one thread
pool (PARALLEL_CALLS); Bedrock throttling is retried by botocore. Every step reuses the stage modules (same prompts,
same fingerprints), so the flow and the single-stage commands can be mixed freely and a rerun skips finished work.

Progress goes to MongoDB `jobs` (one event per step: {doc, stage, section, status, text, at}), which the demo command
prints as a timeline and a frontend can poll.
"""

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from functools import cache

from pymongo import MongoClient

from . import catalog, config, llm, raw
from . import concepts as concepts_mod
from . import conceptualize, graph_seed, lecture_stats, summarize
from .graph_seed import q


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
        self.mapper = conceptualize.Mapper(cat)
        self.stats_one = lecture_stats._worker(cat)
        self.concepts_one = concepts_mod._worker(cat)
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
        graph_seed.seed_documents([d], self.cat)
        self.summarizer.start(doc)
        pending = next((p.sections for p in summarize.plan([d])), [])
        jobs_: list[Future] = []

        stats_job = (self.calls.submit(self._guard, d.id, "stats", self._stats, doc)
                     if lecture_stats.plan([d]) else None)  # runs next to the summaries, joined at the end

        if pending:
            data, problem = self.summarizer.pdf(doc)
            event(d.id, "summary", "running", f"{len(pending)} sections in parallel")
            jobs_ += [self.calls.submit(self._guard, d.id, "summary", self._section, doc, s, data, problem)
                      for s in pending]
        pending_keys = {summarize.section_key(s) for s in pending}
        for sumdoc, secs in conceptualize.plan([d]):  # summaries done earlier but not mapped yet
            for sec in secs:
                if sec["id"].split("#")[-1] not in pending_keys:
                    jobs_.append(self.calls.submit(self._guard, d.id, "mapping", self._map, sumdoc, sec))

        wait(jobs_)
        if self.stop.is_set():
            return
        status = self.summarizer.finish(doc)
        if pending:
            sumdoc = summarize.summaries().find_one({"_id": d.id}, {"sections_done": 1, "sections_total": 1})
            event(d.id, "summary", status, f"summary {status}: {sumdoc['sections_done']}/{sumdoc['sections_total']}"
                                           " sections")
        if concepts_mod.plan([d]):
            self._guard(d.id, "concepts", self._concepts, d)
        if stats_job:
            stats_job.result()
        if not self.stop.is_set():
            event(d.id, "done", "ok", "all results stored")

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
        if status == "ok":
            sumdoc = summarize.summaries().find_one({"_id": doc["_id"]}, {"kind": 1, "title": 1, "no": 1})
            self._map(sumdoc, {"id": f"{doc['_id']}#{key}", **sec})

    def _map(self, sumdoc: dict, sec: dict) -> None:
        n = self.mapper.section(sumdoc, sec)
        if n is None:
            return
        ids = [r["id"] for r in q("MATCH (:Section {id: $sid})-[r:COVERS {source: 'llm'}]->(c) "
                                  "RETURN c.id AS id, r.role AS role ORDER BY r.role DESC", sid=sec["id"])]
        event(sumdoc["_id"], "mapping", "ok", f"§{int(sec['id'].split('#')[-1])} → {', '.join(ids[:5])}"
              + (" …" if len(ids) > 5 else ""), section=int(sec["id"].split("#")[-1]))

    def _stats(self, doc: dict) -> None:
        event(doc["_id"], "stats", "running", "rating every page and concept of the slides")
        self.stats_one(doc, self.stop)
        st = lecture_stats.collection().find_one({"_id": doc["_id"]})
        if st:
            event(doc["_id"], "stats", "ok",
                  f"informativity {lecture_stats.star_text(st['informativity']['stars'])}, "
                  f"self-containedness {lecture_stats.star_text(st['self_containedness']['stars'])}")

    def _concepts(self, d: catalog.Document) -> None:
        for sumdoc in concepts_mod.plan([d]):
            self.concepts_one(sumdoc, self.stop)
        r = q("""MATCH (t:Term)-[:DEFINED_IN {doc: $d}]->() WITH count(DISTINCT t) AS terms,
                       sum(CASE WHEN t.known THEN 1 ELSE 0 END) AS known
                 OPTIONAL MATCH ()-[u:USES {source: 'llm', doc: $d}]->()
                 RETURN terms, known, count(u) AS uses""", d=d.id)
        r = r[0] if r else {"terms": 0, "known": 0, "uses": 0}
        event(d.id, "concepts", "ok", f"{r['terms']} glossary terms ({r['known']} already in the wiki), "
                                      f"{r['uses']} uses relations")
