"""Thin CLI around run_v3.compute_rules for an arbitrary records/games pair.

Lets run_v4.py (or any future script) get past-only rule predictions for a new
holdout without hardcoding run_v3.py's own HOLDOUT3 paths.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_v3  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--games", required=True)
    ap.add_argument("--meta", required=True, help="meta.json with raw_games_skipped/scanned.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text())
    run_v3.compute_rules(
        Path(args.records),
        Path(args.games),
        run_v3.bsd.DEFAULT_ARCHIVE,
        meta["raw_games_skipped"],
        meta["raw_games_scanned_after_skip"],
        Path(args.out),
        args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
