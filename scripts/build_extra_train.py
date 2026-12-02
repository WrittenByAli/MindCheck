"""Build extra, never-scanned TRAINING-only data (v4: "more data" experiment).

Scans the archive forward from exactly where the 80k build + holdouts 1-3 left off (a
disjoint region), labels every valid game with the corrected side_to_move_v2 labeler,
and keeps the same natural per-game sample build_allpos_dataset.py uses for train: up
to --per-game random positions plus every extra CHAIN_UNDERMINE position. Every row is
written split="train" -- these games were never part of the original 70/15/15 split.

Annotation-benchmark games/inputs are excluded exactly as in build_allpos_dataset.py.
meta.json/games.csv are written in the shape build_fresh_holdout.py's --after-holdout
reads, so holdout 4 can exclude these games too. See docs/V4_PROTOCOL.md.

A worker chunk that doesn't return within --chunk-timeout is treated as a stall: the
pool is killed and recreated with one fewer worker, up to --max-stalls times.

Usage::

    python scripts/build_extra_train.py --max-games 35000 --workers 4
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import sys
import time
from collections import Counter, deque
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_allpos_dataset as bad  # noqa: E402
import build_scaled_dataset as bsd  # noqa: E402
import chess  # noqa: E402
import numpy as np  # noqa: E402

from src.data.weak_labeler import LABEL_VERSION, default_game_id  # noqa: E402
from src.data.window_extractor import extract_windows  # noqa: E402

DEFAULT_OUT = _REPO_ROOT / "data" / "processed" / "extra_train_v4"
FIELDS = bad.FIELDS
_WORKER: Dict[str, Any] = {}


def compute_skip(scaled_80k: Path, holdouts: Sequence[Path]) -> int:
    """Raw games already scanned by the 80k build and the given holdout dirs."""
    skip = int(json.loads((scaled_80k / "meta.json").read_text())["games_scanned"])
    for h in holdouts:
        skip += int(json.loads((h / "meta.json").read_text())["raw_games_scanned_after_skip"])
    return skip


def _init_worker(cfg: Dict[str, Any], per_game: int, bench_games: Set[str], bench_inputs: Set[str]):
    _WORKER.clear()
    _WORKER.update(
        bsd._make_state(cfg), per_game=per_game, bench_games=bench_games, bench_inputs=bench_inputs
    )


def _process_game(text: str) -> Optional[Dict[str, Any]]:
    cfg = _WORKER["cfg"]
    game = next(_WORKER["parser"].iter_games(io.StringIO(text)), None)
    if game is None:
        return None
    move_hash = bsd._move_hash(game)
    if move_hash in _WORKER["bench_games"]:
        return {"move_hash": move_hash, "benchmark_game": True}
    base_id = default_game_id(game)
    records = {r.ply_index: r for r in _WORKER["labeler"].label_game(game, game_id=base_id)}
    if not records:
        return {"move_hash": move_hash, "benchmark_game": False, "empty": True}
    chosen = bad.select_plies(
        {p: r.label_id for p, r in records.items()},
        _WORKER["per_game"],
        True,  # enrich CHAIN_UNDERMINE, as build_allpos_dataset does for train
        __import__("random").Random(f"{cfg['seed']}:{move_hash}"),
    )
    kind_of = dict(chosen)
    rows, tensors, masks, dropped = [], [], [], 0
    for window in extract_windows(
        game, game_id=base_id, history_length=cfg["history_length"], start_ply=cfg["start_ply"]
    ):
        kind = kind_of.get(window.ply_index)
        if kind is None:
            continue
        tensor, mask = _WORKER["encoder"].encode_position_window(window)
        tensor = tensor.astype(np.uint8)
        if bad.input_key(tensor) in _WORKER["bench_inputs"]:
            dropped += 1
            continue
        r = records[window.ply_index]
        tensors.append(tensor)
        masks.append(mask.astype(np.uint8))
        rows.append(
            {
                # game_id/window_id are finalized by the main process, which alone sees every
                # worker's results and can tell two different games with the same base_id
                # apart (default_game_id falls back to White_Black_Date_Round when Site is
                # missing, which is not always unique).
                "base_game_id": base_id,
                "ply_index": r.ply_index,
                "turn": r.turn,
                "label_class": r.label_class,
                "label_id": r.label_id,
                "weak_confidence": r.weak_confidence,
                "label_status": r.label_status,
                "material_balance": r.material_balance,
                "split": "train",
                "fen": r.fen,
                "sample_kind": kind,
            }
        )
    return {
        "move_hash": move_hash,
        "benchmark_game": False,
        "base_id": base_id,
        "n_positions": len(records),
        "dropped_benchmark_inputs": dropped,
        "rows": rows,
        "tensors": np.stack(tensors) if tensors else np.zeros((0, 112, 8, 8), np.uint8),
        "masks": np.stack(masks) if masks else np.zeros((0, 8), np.uint8),
    }


def _process_chunk(texts: Sequence[str]) -> List[Optional[Dict[str, Any]]]:
    return [_process_game(t) for t in texts]


def _finalize_rows(result: Dict[str, Any], base_seen: Counter) -> str:
    """Assign a game id unique across every worker's results (single aggregator thread
    only), the same collision rule build_scaled_dataset.py's _Sink.add uses, and write
    it plus the derived window_id/game_id/split into every row in place. Returns the id.
    """
    base = result["base_id"]
    seen_before = base_seen[base]
    base_seen[base] += 1
    unique = f"v4:{base}" if not seen_before else f"v4:{base}~{seen_before + 1}"
    for row in result["rows"]:
        row["game_id"] = unique
        row["base_game_id"] = base
        row["window_id"] = f"{unique}#{row['ply_index']}"
        row["split"] = "train"
    return unique


def build(  # noqa: C901 - a resumable streaming pool loop; splitting it would obscure the control flow
    skip: int,
    max_games: int,
    out_dir: Path = DEFAULT_OUT,
    source: Path = bsd.DEFAULT_ARCHIVE,
    workers: int = 4,
    per_game: int = bad.PER_GAME["train"],
    chunk_games: int = 20,
    chunk_timeout: float = 240.0,
    max_stalls: int = 3,
    log=print,
) -> Dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; refusing to overwrite.")
    bench_games, bench_inputs = bad.benchmark_keys()
    cfg = bsd._default_cfg()
    job_args = (cfg, per_game, bench_games, bench_inputs)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    tmp.mkdir(parents=True)
    writer = bad._Writer(tmp, "train")
    written: Dict[str, str] = {}
    base_seen: Counter = Counter()
    positions = dropped_inputs = dropped_games = empties = 0
    scanned = 0
    start = time.time()
    stalls = 0

    with bsd.open_pgn_text(source) as handle:
        texts = islice(bsd.iter_raw_games(handle), skip, skip + max_games * 3)  # generous margin
        chunks = bsd._chunked(texts, chunk_games)
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=job_args)
        pending: deque = deque()
        try:
            for chunk in chunks:
                pending.append((pool.apply_async(_process_chunk, (chunk,)), len(chunk)))
                while len(pending) >= workers * 3 or (len(written) >= max_games and pending):
                    async_result, n_in_chunk = pending.popleft()
                    try:
                        results = async_result.get(timeout=chunk_timeout)
                    except mp.TimeoutError:
                        stalls += 1
                        log(f"  stall detected (#{stalls}); killing and restarting pool")
                        pool.terminate()
                        pool.join()
                        if stalls > max_stalls:
                            raise RuntimeError(f"gave up after {stalls} stalls")
                        workers = max(1, workers - 1)
                        pool = mp.get_context("spawn").Pool(
                            workers, initializer=_init_worker, initargs=job_args
                        )
                        pending.clear()
                        continue
                    scanned += n_in_chunk
                    for result in results:
                        if result is None:
                            continue
                        if result.get("benchmark_game"):
                            dropped_games += 1
                            continue
                        if result.get("empty"):
                            empties += 1
                            continue
                        if result["move_hash"] in written:
                            continue
                        unique = _finalize_rows(result, base_seen)
                        written[result["move_hash"]] = (unique, result["base_id"])
                        positions += result["n_positions"]
                        dropped_inputs += result["dropped_benchmark_inputs"]
                        writer.add(result["tensors"], result["masks"], result["rows"])
                        if len(written) % 2000 == 0:
                            mins = (time.time() - start) / 60
                            log(
                                f"  {len(written)}/{max_games} games, {writer.n} windows, {mins:.1f} min"
                            )
                    if len(written) >= max_games:
                        break
                if len(written) >= max_games:
                    break
            while pending and len(written) < max_games:
                async_result, n_in_chunk = pending.popleft()
                try:
                    results = async_result.get(timeout=chunk_timeout)
                except mp.TimeoutError:
                    continue
                scanned += n_in_chunk
                for result in results:
                    if result and not result.get("benchmark_game") and not result.get("empty"):
                        if result["move_hash"] not in written:
                            unique = _finalize_rows(result, base_seen)
                            written[result["move_hash"]] = (unique, result["base_id"])
                            positions += result["n_positions"]
                            writer.add(result["tensors"], result["masks"], result["rows"])
        finally:
            pool.terminate()
            pool.join()
            writer.close()

    if len(written) == 0:
        raise ValueError(f"No valid games found after skipping {skip} raw games.")
    bsd._finalize_arrays(tmp, writer)
    with (tmp / "games.csv").open("w", newline="", encoding="utf-8") as fh:
        table = bsd.csv.DictWriter(fh, fieldnames=bsd.GAME_FIELDS)
        table.writeheader()
        for h, (gid, base) in written.items():
            table.writerow(
                {
                    "game_id": gid,
                    "base_game_id": base,
                    "split": "train",
                    "move_hash": h,
                    "n_plies": "",
                    "n_raw": "",
                    "n_kept": "",
                }
            )
    checks = _integrity_checks(tmp, bench_games, bench_inputs)
    records = bsd._read_csv(tmp / "train_records.csv")
    meta = {
        "label_version": LABEL_VERSION,
        "source": str(source),
        "raw_games_skipped": skip,
        "raw_games_scanned_after_skip": scanned,
        "games_valid": len(written),
        "windows": writer.n,
        "windows_by_kind": dict(Counter(r["sample_kind"] for r in records)),
        "class_counts": dict(Counter(r["label_class"] for r in records)),
        "status_counts": dict(Counter(r["label_status"] for r in records)),
        "benchmark_games_dropped": dropped_games,
        "benchmark_input_windows_dropped": dropped_inputs,
        "empty_games_dropped": empties,
        "build_seconds": round(time.time() - start, 1),
        "checks": checks,
    }
    failed = [n for n, ok in checks.items() if not ok]
    if failed:
        (tmp / "meta_failed.json").write_text(json.dumps(meta, indent=2))
        raise AssertionError(f"integrity checks FAILED: {failed} (kept in {tmp})")
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(out_dir)
    log(f"Wrote {out_dir}: {writer.n} windows from {len(written)} games")
    return meta


def _integrity_checks(tmp: Path, bench_games: Set[str], bench_inputs: Set[str]) -> Dict[str, bool]:
    records = bsd._read_csv(tmp / "train_records.csv")
    games = bsd._read_csv(tmp / "games.csv")
    tensors = np.load(tmp / "train_tensors.npy", mmap_mode="r")
    masks = np.load(tmp / "train_masks.npy", mmap_mode="r")
    labels = np.load(tmp / "train_labels.npy")
    n = len(records)
    encoder = bad.BoardPlaneEncoder()
    mismatches = 0
    for i in range(0, n, max(1, n // 2000)):
        board = chess.Board(records[i]["fen"])
        expected = encoder.encode(board, board.turn)[:12].astype(np.uint8)
        mismatches += int(not np.array_equal(tensors[i, 98:110], expected))
    leaked = 0
    for lo in range(0, n, 20000):
        block = np.asarray(tensors[lo : lo + 20000, -bad.KEY_CHANNELS :])
        leaked += sum(
            __import__("hashlib").sha1(row.tobytes()).hexdigest() in bench_inputs for row in block
        )
    return {
        "not_empty": n > 0,
        "window_ids_unique": len({r["window_id"] for r in records}) == n,
        "arrays_consistent_with_records": bool(
            tensors.shape == (n, 112, 8, 8)
            and masks.shape == (n, 8)
            and labels.shape == (n,)
            and all(int(r["label_id"]) == int(v) for r, v in zip(records, labels))
        ),
        "every_row_has_status": all(r["label_status"] for r in records),
        "every_row_is_train_split": all(r["split"] == "train" for r in records),
        "last_slot_equals_labeled_ply_board": mismatches == 0,
        "no_annotation_model_input": leaked == 0,
        "no_annotation_game": not (set(h for h in (g["move_hash"] for g in games)) & bench_games),
        "games_match_record_game_ids": {r["game_id"] for r in records}
        <= {g["game_id"] for g in games},
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build extra never-scanned training data (v4).")
    ap.add_argument("--max-games", type=int, required=True)
    ap.add_argument("--skip", type=int, default=None, help="Default: computed from the chain.")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--source", default=str(bsd.DEFAULT_ARCHIVE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-game", type=int, default=bad.PER_GAME["train"])
    ap.add_argument("--chunk-timeout", type=float, default=240.0)
    args = ap.parse_args(argv)
    skip = args.skip
    if skip is None:
        root = _REPO_ROOT / "data" / "processed"
        skip = compute_skip(
            root / "scaled_80k",
            [root / "holdout_full", root / "holdout2_full", root / "holdout3_full"],
        )
    meta = build(
        skip,
        args.max_games,
        Path(args.out_dir),
        Path(args.source),
        workers=args.workers,
        per_game=args.per_game,
        chunk_timeout=args.chunk_timeout,
        log=lambda s: print(s, flush=True),
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
