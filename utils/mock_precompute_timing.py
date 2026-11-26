"""Flushed wall-clock timing for CPU precompute; never part of cache identity."""
from contextlib import contextmanager
from functools import wraps
from time import perf_counter


@contextmanager
def precompute_timer(stage, **fields):
    """Log a stage on entry and exit, including exceptions and explicit failure."""
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    label = f"[mock-precompute-timing] stage={stage}" + (f" {details}" if details else "")
    started = perf_counter()
    outcome = {"status": "ok"}
    print(f"{label} event=start", flush=True)
    try:
        yield outcome
    except BaseException:
        outcome["status"] = "failed"
        raise
    finally:
        print(f"{label} event=end status={outcome['status']} "
              f"elapsed_s={perf_counter() - started:.3f}", flush=True)


def timed_precompute(stage, *, exit_code=False):
    """Time an entry point or stage without changing its return/exception contract."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with precompute_timer(stage) as outcome:
                result = function(*args, **kwargs)
                if exit_code and result != 0:
                    outcome["status"] = "failed"
                return result
        return wrapped
    return decorate
