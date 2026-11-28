"""Run per-lecture work in a small thread pool. A FatalLLMError (expired key, model not allowed) stops all workers:
running calls finish and are saved, nothing new starts, then the error is raised."""

import threading
from concurrent.futures import ThreadPoolExecutor

from .llm import FatalLLMError


def run_items(items, fn, concurrency: int = 2) -> None:
    """fn(item, stop) must check stop.is_set() between LLM calls."""
    stop = threading.Event()
    fatal: list[FatalLLMError] = []

    def wrapped(item):
        if stop.is_set():
            return
        try:
            fn(item, stop)
        except FatalLLMError as exc:
            fatal.append(exc)
            stop.set()

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(wrapped, items))
    if fatal:
        raise fatal[0]
