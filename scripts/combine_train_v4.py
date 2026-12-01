"""Concatenate allpos_stm's train split with extra_train_v4 into allpos_stm_v4.

Validation is copied unchanged, so final_training.py / tune_logit_bias.py read
allpos_stm_v4 exactly like any other cache; v4's validation numbers stay directly
comparable to v3's. See docs/V4_PROTOCOL.md.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_scaled_dataset as bsd  # noqa: E402
import numpy as np  # noqa: E402

BASE = _REPO_ROOT / "data" / "processed" / "allpos_stm"
EXTRA = _REPO_ROOT / "data" / "processed" / "extra_train_v4"
OUT = _REPO_ROOT / "data" / "processed" / "allpos_stm_v4"


def stream_concat(a_path: Path, b_path: Path, out_path: Path, block: int) -> None:
    """Write ``concatenate([load(a_path), load(b_path)])`` to ``out_path`` without ever
    holding either full source or the full result in memory at once."""
    a = np.load(a_path, mmap_mode="r")
    b = np.load(b_path, mmap_mode="r")
    out = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=a.dtype, shape=(len(a) + len(b),) + a.shape[1:]
    )
    for src, offset in ((a, 0), (b, len(a))):
        for lo in range(0, len(src), block):
            # Bound explicitly by this source's own length: slicing `out` only clamps
            # against the COMBINED array's length, so a block >= len(src) would
            # otherwise let the write spill into the region meant for the other source.
            hi = min(lo + block, len(src))
            out[offset + lo : offset + hi] = src[lo:hi]
    out.flush()
    del out, a, b


def main() -> int:
    if OUT.exists():
        raise FileExistsError(f"{OUT} already exists; refusing to overwrite.")
    for name, meta in (("base train", BASE / "meta_train.json"), ("extra", EXTRA / "meta.json")):
        checks = json.loads(meta.read_text())["checks"]
        if not all(checks.values()):
            raise AssertionError(f"{name} ({meta}) has a failed integrity check: {checks}")

    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.mkdir(parents=True)
    for name in ("val_tensors.npy", "val_masks.npy", "val_labels.npy"):
        shutil.copy2(BASE / name, tmp / name)
    shutil.copy2(BASE / "val_records.csv", tmp / "val_records.csv")
    shutil.copy2(BASE / "meta_val.json", tmp / "meta_val.json")

    base_records = bsd._read_csv(BASE / "train_records.csv")
    extra_records = bsd._read_csv(EXTRA / "train_records.csv")
    base_ids = {r["window_id"] for r in base_records}
    overlap = base_ids & {r["window_id"] for r in extra_records}
    if overlap:
        raise AssertionError(f"{len(overlap)} window ids collide between base and extra train.")

    # Streamed via memmap: the tensors array alone is tens of GB, far more than loading
    # both sources plus the concatenated result into RAM would allow (the bug a real
    # overnight build hit: an eager np.load + np.concatenate needed ~18 GB and crashed).
    for suffix, block in (("tensors", 20_000), ("masks", 200_000), ("labels", 1_000_000)):
        stream_concat(
            BASE / f"train_{suffix}.npy",
            EXTRA / f"train_{suffix}.npy",
            tmp / f"train_{suffix}.npy",
            block,
        )

    fields = list(base_records[0]) if base_records else list(extra_records[0])
    with (tmp / "train_records.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = bsd.csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in base_records + extra_records:
            writer.writerow({k: r.get(k, "") for k in fields})

    combined_labels = np.load(tmp / "train_labels.npy")
    if len(combined_labels) != len(base_records) + len(extra_records):
        raise AssertionError("combined row count does not match combined label count.")

    meta = {
        "base_train_games": json.loads((BASE / "meta_train.json").read_text())["games_written"],
        "extra_train_games": json.loads((EXTRA / "meta.json").read_text())["games_valid"],
        "combined_train_windows": int(len(combined_labels)),
        "val_windows": int(np.load(tmp / "val_labels.npy").shape[0]),
        "label_version": "side_to_move_v2",
        "checks": {
            "no_window_id_overlap": not overlap,
            "label_count_matches_row_count": len(combined_labels)
            == len(base_records) + len(extra_records),
            "val_unchanged": True,
        },
    }
    (tmp / "meta_train.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(OUT)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
