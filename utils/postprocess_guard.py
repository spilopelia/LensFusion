"""Non-fatal guards for optional derived evaluation/visualization work.

Inference state construction and canonical artifact persistence remain outside
this module. Callers may invoke the guard immediately after an authoritative
scientific object has been prepared or after inference; only derived work whose
failure cannot change the scientific state belongs here.
"""

import json
import traceback
from pathlib import Path


def _cleanup_matplotlib():
    """Close any figures left open by a failed plotting callback."""
    try:
        import matplotlib.pyplot as plt

        plt.close("all")
    except Exception:
        pass


def _append_failure_record(root, record):
    """Best-effort JSONL persistence that cannot mask the original failure."""
    if root is None:
        return
    try:
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        with (root_path / "postprocess_failures.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    except Exception as log_error:
        print(
            "[postprocess] failed to persist failure record: "
            f"{type(log_error).__name__}: {log_error}",
            flush=True,
        )


def run_nonfatal_postprocess(func, *args, root=None, stage, default=None, **kwargs):
    """Run one optional derived step without aborting scientific execution.

    Exceptions are reported to stderr/stdout through a full formatted traceback
    and appended to ``postprocess_failures.jsonl`` under the result root.  The
    caller receives ``default`` and may skip dependent postprocessing.  Only
    ``Exception`` is caught; interrupts and process-exit signals still propagate.
    """
    try:
        return func(*args, **kwargs)
    except Exception as error:
        traceback_text = traceback.format_exc()
        record = {
            "stage": str(stage),
            "exception_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback_text,
        }
        print(
            f"[postprocess:{stage}] non-fatal failure: "
            f"{type(error).__name__}: {error}",
            flush=True,
        )
        print(traceback_text, flush=True)
        _append_failure_record(root, record)
        _cleanup_matplotlib()
        return default
