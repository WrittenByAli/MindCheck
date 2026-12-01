"""The leak-prevention arithmetic for the v4 extra-training-data build."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_extra_train as bet  # noqa: E402


def _meta(tmp: Path, name: str, **fields) -> Path:
    d = tmp / name
    d.mkdir()
    (d / "meta.json").write_text(json.dumps(fields))
    return d


def test_skip_is_the_sum_of_every_earlier_scan(tmp_path) -> None:
    base = _meta(tmp_path, "scaled_80k", games_scanned=100)
    h1 = _meta(tmp_path, "holdout_full", raw_games_scanned_after_skip=20)
    h2 = _meta(tmp_path, "holdout2_full", raw_games_scanned_after_skip=30)
    h3 = _meta(tmp_path, "holdout3_full", raw_games_scanned_after_skip=10)
    assert bet.compute_skip(base, [h1, h2, h3]) == 160
    # Matches the real repo's chain (regression guard for the actual overnight run).
    real = _ROOT / "data" / "processed"
    if (real / "scaled_80k" / "meta.json").exists():
        assert (
            bet.compute_skip(
                real / "scaled_80k",
                [real / "holdout_full", real / "holdout2_full", real / "holdout3_full"],
            )
            == 99755
        )
