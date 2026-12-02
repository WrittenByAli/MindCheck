"""combine_train_v4 must produce the same rows as a plain concatenation, without
ever materializing both full tensor arrays in memory (the bug a real overnight
build hit: an eager np.load + np.concatenate needed ~18 GB and crashed)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import combine_train_v4 as cv4  # noqa: E402

FIELDS = ["window_id", "game_id", "ply_index", "label_id", "label_status"]


def _write_split(root: Path, split: str, n: int, label_prefix: str) -> None:
    rng = np.random.default_rng(abs(hash((root.name, split))) % 2**32)
    tensors = rng.integers(0, 2, size=(n, 112, 8, 8)).astype(np.uint8)
    masks = np.ones((n, 8), np.uint8)
    labels = rng.integers(0, 6, size=n).astype(np.int64)
    np.save(root / f"{split}_tensors.npy", tensors)
    np.save(root / f"{split}_masks.npy", masks)
    np.save(root / f"{split}_labels.npy", labels)
    rows = [
        {
            "window_id": f"{label_prefix}{i}#12",
            "game_id": f"{label_prefix}{i}",
            "ply_index": 12,
            "label_id": int(labels[i]),
            "label_status": "plan",
        }
        for i in range(n)
    ]
    with (root / f"{split}_records.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return tensors


@pytest.fixture
def sources(tmp_path, monkeypatch):
    base, extra, out = (
        tmp_path / "allpos_stm",
        tmp_path / "extra_train_v4",
        tmp_path / "allpos_stm_v4",
    )
    base.mkdir()
    extra.mkdir()
    base_tensors = _write_split(base, "train", 7, "base")
    _write_split(base, "val", 3, "basev")
    extra_tensors = _write_split(extra, "train", 5, "extra")
    (base / "meta_train.json").write_text(json.dumps({"games_written": 7, "checks": {"ok": True}}))
    (base / "meta_val.json").write_text(json.dumps({"checks": {"ok": True}}))
    (extra / "meta.json").write_text(json.dumps({"games_valid": 5, "checks": {"ok": True}}))
    monkeypatch.setattr(cv4, "BASE", base)
    monkeypatch.setattr(cv4, "EXTRA", extra)
    monkeypatch.setattr(cv4, "OUT", out)
    return out, base_tensors, extra_tensors


def test_combined_tensors_equal_a_plain_concatenation(sources) -> None:
    out, base_tensors, extra_tensors = sources
    assert cv4.main() == 0
    combined = np.load(out / "train_tensors.npy")
    assert np.array_equal(combined, np.concatenate([base_tensors, extra_tensors]))
    assert combined.shape[0] == 12
    labels = np.load(out / "train_labels.npy")
    assert len(labels) == 12
    val = np.load(out / "val_labels.npy")
    assert len(val) == 3  # validation is untouched


def test_stream_concat_matches_plain_concatenation_across_block_boundaries(tmp_path) -> None:
    # A tiny block size forces several writes per source and a write that straddles
    # the a/b boundary -- the exact path the real 11.9 GB base / 5.94 GB extra build
    # exercises, which an eager np.load + np.concatenate crashed on for lack of RAM.
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, size=(7, 112, 8, 8)).astype(np.uint8)
    b = rng.integers(0, 2, size=(5, 112, 8, 8)).astype(np.uint8)
    a_path, b_path, out_path = tmp_path / "a.npy", tmp_path / "b.npy", tmp_path / "out.npy"
    np.save(a_path, a)
    np.save(b_path, b)
    for block in (1, 2, 3, 100):
        cv4.stream_concat(a_path, b_path, out_path, block)
        assert np.array_equal(np.load(out_path), np.concatenate([a, b]))
        out_path.unlink()


def test_overlapping_window_ids_are_rejected(sources, monkeypatch) -> None:
    extra_records = cv4.bsd._read_csv(cv4.EXTRA / "train_records.csv")
    extra_records[0]["window_id"] = "base0#12"  # collide with a base row
    with (cv4.EXTRA / "train_records.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(extra_records)
    with pytest.raises(AssertionError, match="collide"):
        cv4.main()
