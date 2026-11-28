"""Checks before any LLM stage starts: key present / not expired / right region, models usable, enough key time left."""

from datetime import timedelta

from . import llm

MIN_REMAINING = timedelta(minutes=10)


def check(tasks: list[str], estimate: timedelta | None, allow_partial: bool) -> None:
    p = llm.provider()
    info = p.preflight(tasks)  # raises FatalLLMError with a user-facing message
    models = ", ".join(sorted({p.model_id(t) for t in tasks}))
    if info is None:
        print(f"  preflight ok: {p.name}, models {models}")
        return
    left = info.remaining
    print(f"  preflight ok: {p.name} in {info.region}, models {models}; key valid until "
          f"{info.expires:%H:%M} UTC ({_fmt(left)} left)")
    if left < MIN_REMAINING:
        raise llm.FatalLLMError(f"The Bedrock API key expires in {_fmt(left)}: generate a new one first "
                                "(eu-central-1), put it in .env, rerun the same command")
    if estimate and estimate > left:
        msg = (f"This run needs about {_fmt(estimate)}, but the key expires in {_fmt(left)}. "
               "Finished sections are saved, so a rerun with a new key continues where it stopped.")
        if not allow_partial:
            raise llm.FatalLLMError(msg + " Start anyway with --allow-partial, or narrow the run (--only, --limit).")
        print(f"  warning: {msg}")


def _fmt(t: timedelta) -> str:
    minutes = max(0, int(t.total_seconds() // 60))
    return f"{minutes // 60} h {minutes % 60:02d} min"
