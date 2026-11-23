"""Build the framework maps (map + runnable skeleton) with the generator model given by the environment.

  PAPER2FRAME_MAPS_DIR=... PAPER2FRAME_GEN_PROVIDER=anthropic PAPER2FRAME_GEN_MODEL=claude-sonnet-5-5 python api_maps.py appfl nvflare [flower]

Each framework gets the map stage and, if its skeleton does not run yet, one fix stage with the concrete problems
(pipeline.ensure_map). Running it again continues an unfinished map. This is the only place maps are built: a
generation run (pipeline.py --arm paper2frame) stops with status map_not_ready when its map is not READY.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("core", "paper2frame")]
import pipeline as P  # noqa: E402


def one(fw):
    try:
        rep = P.ensure_map(fw, P.generator())
        return fw, f"READY ({rep.get('totals')})"
    except SystemExit as exc:
        return fw, f"FAILED: {str(exc)[:1500]}"


targets = sys.argv[1:] or ["appfl", "nvflare"]
print("maps dir:", P.MAPS)
with ThreadPoolExecutor(len(targets)) as pool:
    for fw, msg in pool.map(one, targets):
        print(fw, msg, flush=True)
