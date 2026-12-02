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


def test_games_sharing_a_fallback_base_id_get_distinct_ids() -> None:
    # default_game_id falls back to White_Black_Date_Round when Site is missing, which is
    # not guaranteed unique: two different games can land on the same base id (the bug a
    # real overnight build hit: colliding window_ids failed the uniqueness check).
    base_seen: dict = __import__("collections").Counter()
    results = [
        {"base_id": "shared", "rows": [{"ply_index": 12}, {"ply_index": 13}]},
        {"base_id": "shared", "rows": [{"ply_index": 12}]},  # a different game, same base id
        {"base_id": "other", "rows": [{"ply_index": 12}]},
    ]
    ids = [bet._finalize_rows(r, base_seen) for r in results]
    assert ids == ["v4:shared", "v4:shared~2", "v4:other"]
    window_ids = [row["window_id"] for r in results for row in r["rows"]]
    assert len(window_ids) == len(set(window_ids))
    assert all(row["split"] == "train" for r in results for row in r["rows"])
    assert results[1]["rows"][0]["base_game_id"] == "shared"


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
