"""Run observer, loaded automatically by Python in this sandbox; it is not part of the code being run.

It records what the framework itself sends, receives and loads during a run (participants, payload keys,
dtypes, sizes, and whether the model a client trains from equals the model the server sent). It wraps a
few framework functions at import time, calls the original functions unchanged and returns their results
unchanged; an observer error is recorded and never raised. Events go to $OBS_EVENTS_DIR/events_<pid>.jsonl.
Nothing else is changed in the process (the multiprocessing start method is Python's own default).
"""
import os
import sys

if os.environ.get("OBS_EVENTS_DIR") and os.environ.get("OBS_FRAMEWORK"):
    try:
        import obs_common
        obs_common.install(os.environ["OBS_FRAMEWORK"])
    except Exception as exc:  # never break the run
        try:
            sys.stderr.write(f"[observer disabled: {exc!r}]\n")
        except Exception:
            pass
