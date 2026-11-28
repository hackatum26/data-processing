"""Run per-lecture work in a small thread pool. A FatalLLMError (expired key, model not allowed) stops all workers:
running calls finish and are saved, nothing new starts, then the error is raised."""

import threading
from concurrent.futures import ThreadPoolExecutor

from .llm import FatalLLMError, scrub


def run_items(items, fn, concurrency: int = 2) -> None:
    """fn(item, stop) must check stop.is_set() between LLM calls."""
    stop = threading.Event()
    fatal: list[BaseException] = []

    def wrapped(item):
        if stop.is_set():
            return
        try:
            fn(item, stop)
        except Exception as exc:  # noqa: BLE001 - FatalLLMError, or e.g. throttling still failing after all retries
            fatal.append(exc)
            stop.set()

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(wrapped, items))
    if fatal:
        first = next((e for e in fatal if isinstance(e, FatalLLMError)), fatal[0])
        if not isinstance(first, FatalLLMError):
            raise FatalLLMError(f"Run stopped: {type(first).__name__}: {scrub(first)}. Finished sections are saved; "
                                "rerun the same command to continue.") from first
        raise first
