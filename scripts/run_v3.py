"""Run the pre-registered v3 protocol (docs/V3_PROTOCOL.md).

Resumable: a step whose output file exists is skipped. Stages run in order:

1. ``screen``   train S1-S4 (seed 42), score the comparisons, pick the winner;
2. ``confirm``  three seeds of S1, the winner and S0; gates A-C; record the
   choice in ``experiments/v3/selection.json``;
3. ``holdout``  build holdout 3 (only after the choice is recorded), score each
   model once, gates D and E;
4. ``export``   save the final seed as ``mindcheck_v3_candidate``.

Nothing here writes ``mindcheck_final``: replacing the app model is a separate,
manual step. All labels are rule-engine weak labels.

Prerequisite: ``data/processed/allpos_stm`` (build_allpos_dataset.py, val and
train). Usage::

    .venv\\Scripts\\python.exe -u scripts/run_v3.py --cpu-python <python> --workers 8
"""

from __future__ import annotations

import argparse
import ctypes
import io
import multiprocessing as mp
import subprocess
import sys
import time
from collections import deque
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_scaled_dataset as bsd  # noqa: E402
import numpy as np  # noqa: E402
from run_v2 import _read, _write, fold_mean, per_game_sample  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.data.weak_labeler import PLAN_ORDER, RetrospectiveWeakLabeler  # noqa: E402

CLASS_NAMES = PLAN_ORDER + ["NO_PLAN"]
NO_PLAN = len(PLAN_ORDER)
BASE, ONE_PLY = "S1_stm_base", "S0_stm_1ply"
SCREEN = [BASE, "S2_stm_no_class_weights", "S3_stm_no_ties", "S4_stm_8ply"]
SEEDS = [42, 123, 999]
EPOCHS, PATIENCE = 16, 3
MIN_SCREEN_GAIN = 0.005
MIN_GAIN = 0.010  # gates A and E
MAX_F1_GAP, MAX_ACC_GAP = 0.03, 0.02  # gate B
MAX_SEED_STD = 0.005  # gate C
MAX_HOLDOUT_DIFF = 0.020  # gate D
PER_GAME = 25
FILTER_CONFIDENCE, FILTER_MATERIAL = 0.55, 800
V1 = {"variant": "D_random_balance", "seed": 999, "tag": "_loopr2"}
V2 = {"variant": "G_allpos_uniform", "seed": 42, "tag": "_v2"}
TAG = "_v3"

DATA = _REPO_ROOT / "data" / "processed" / "allpos_stm"
OUT = _REPO_ROOT / "experiments" / "v3"
LOGS = _REPO_ROOT / "experiments" / "logs"
CKPT = _REPO_ROOT / "models" / "checkpoints"
PROCESSED = _REPO_ROOT / "data" / "processed"
USED_HOLDOUTS = [PROCESSED / "holdout_full", PROCESSED / "holdout2_full"]
HOLDOUT3 = {k: PROCESSED / f"holdout3_{k}" for k in ("filtered", "full")}


# ------------------------------ pure rules ------------------------------- #
def qualifying(scores: Dict[str, float], base: str = BASE) -> List[str]:
    """Changes at least ``MIN_SCREEN_GAIN`` above the baseline, best first."""
    good = [v for v, s in scores.items() if v != base and s >= scores[base] + MIN_SCREEN_GAIN]
    return sorted(good, key=lambda v: (-scores[v], v))


def pick_winner(scores: Dict[str, float], combined: Optional[str] = None) -> str:
    """Protocol selection. ``combined`` names the combined run, if one was allowed."""
    good = qualifying({v: s for v, s in scores.items() if v != combined})
    if not good:
        return BASE
    if combined is not None and scores[combined] >= scores[good[0]] + MIN_SCREEN_GAIN:
        return combined
    return good[0]


def validation_gates(seeds: Dict[int, Dict[str, float]], v1_score: float) -> Dict[str, Any]:
    """Gates A-C. ``seeds[s]`` needs score, raw_f1, f1_gap and acc_gap."""
    mean = float(np.mean([r["score"] for r in seeds.values()]))
    std = float(np.std([r["raw_f1"] for r in seeds.values()], ddof=1))
    bad = [s for s, r in seeds.items() if r["f1_gap"] > MAX_F1_GAP or r["acc_gap"] > MAX_ACC_GAP]
    return {
        "A": {"passed": mean >= v1_score + MIN_GAIN, "mean": mean, "v1_refit": v1_score},
        "B": {"passed": not bad, "failed_seeds": bad},
        "C": {"passed": std <= MAX_SEED_STD, "std": std},
    }


def holdout_gates(
    seeds: Dict[int, Dict[str, float]], v1_biased: float, chosen: int
) -> Dict[str, Any]:
    """Gates D and E on the 25-per-game sample of holdout 3."""
    diffs = {s: abs(r["holdout_raw_f1"] - r["val_raw_f1"]) for s, r in seeds.items()}
    mean = float(np.mean([r["holdout_biased_f1"] for r in seeds.values()]))
    return {
        "D": {"passed": max(diffs.values()) <= MAX_HOLDOUT_DIFF, "abs_diff": diffs},
        "E": {
            "passed": mean >= v1_biased + MIN_GAIN
            and seeds[chosen]["holdout_biased_f1"] > v1_biased,
            "mean_biased": mean,
            "v1_refit_biased": v1_biased,
        },
    }


def filtered_mask(records: Sequence[Dict[str, str]]) -> np.ndarray:
    return np.array(
        [
            float(r["weak_confidence"]) >= FILTER_CONFIDENCE
            and abs(int(r["material_balance"])) <= FILTER_MATERIAL
            for r in records
        ],
        dtype=bool,
    )


def metrics(y: np.ndarray, pred: np.ndarray, probs: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Every metric the protocol reports for one set of predictions."""
    labels = list(range(len(CLASS_NAMES)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out: Dict[str, Any] = {
        "n": int(len(y)),
        "accuracy": float(np.mean(y == pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {
            n: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, n in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
    }
    if probs is not None:
        out["macro_auc_ovr"] = float(roc_auc_score(y, probs, multi_class="ovr", labels=labels))
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def bootstrap_f1_diff(
    y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    games: Sequence[str],
    draws: int = 1000,
    seed: int = 42,
) -> List[float]:
    """95% game-bootstrap interval of macro-F1(a) - macro-F1(b)."""
    k = len(CLASS_NAMES)
    _, group = np.unique(np.asarray(games), return_inverse=True)
    n_games = int(group.max()) + 1
    tables = []
    for pred in (a, b):
        table = np.zeros((n_games, k, k), np.int64)
        np.add.at(table, (group, y, pred), 1)
        tables.append(table.reshape(n_games, k * k))

    def f1(flat: np.ndarray) -> float:
        cm = flat.reshape(k, k)
        den = cm.sum(0) + cm.sum(1)
        return float(np.mean(np.divide(2 * np.diag(cm), den, out=np.zeros(k), where=den > 0)))

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        weight = np.bincount(rng.integers(0, n_games, n_games), minlength=n_games)
        diffs.append(f1(weight @ tables[0]) - f1(weight @ tables[1]))
    return [float(v) for v in np.percentile(diffs, [2.5, 97.5])]


# --------------------------- past-only rules ----------------------------- #
_RULES: Dict[str, Any] = {}


def rule_predictions_for_game(
    labeler: RetrospectiveWeakLabeler, boards: List[Any], plies: Sequence[int]
) -> List[Tuple[int, int, int, List[float]]]:
    """``(ply, prediction from 4 boards, from 8 boards, 8-board scores)``.

    Both use only boards up to the ply, for the player to move there.
    """
    out = []
    for t in plies:
        mover = boards[t].turn
        preds, scores8 = [], []
        for n in (4, 8):
            scores = labeler.engine.scores_by_color(boards[max(0, t - n + 1) : t + 1])[mover]
            preds.append(labeler._decide(scores)[1])
            scores8 = [scores[p] for p in PLAN_ORDER]
        out.append((t, preds[0], preds[1], scores8))
    return out


def _init_rules(wanted: Dict[str, Dict[int, Tuple[int, str]]]) -> None:
    _RULES.update(
        wanted=wanted,
        state=bsd._make_state(bsd._default_cfg()),
        labeler=RetrospectiveWeakLabeler(),
    )


def _rules_for_text(text: str) -> Optional[Tuple[str, List[Tuple[int, int, int, List[float]]]]]:
    game = next(_RULES["state"]["parser"].iter_games(io.StringIO(text)), None)
    if game is None:
        return None
    move_hash = bsd._move_hash(game)
    rows = _RULES["wanted"].get(move_hash)
    if rows is None:
        return None
    board = game.board()
    boards = [board.copy(stack=False)]
    for move in game.mainline_moves():
        board.push(move)
        boards.append(board.copy(stack=False))
    results = rule_predictions_for_game(_RULES["labeler"], boards, sorted(rows))
    out = []
    for t, four, eight, scores in results:
        row, fen = rows[t]
        if boards[t].fen() != fen:
            return None  # same moves under another start; the matching copy is elsewhere
        out.append((row, four, eight, scores))
    return move_hash, out


def compute_rules(
    records_csv: Path,
    games_csv: Path,
    source: Path,
    skip: int,
    limit: Optional[int],
    out: Path,
    workers: int,
) -> None:
    """Past-only rule predictions aligned to ``records_csv`` (saved as ``.npz``)."""
    records = bsd._read_csv(records_csv)
    hash_of = {g["game_id"]: g["move_hash"] for g in bsd._read_csv(games_csv)}
    wanted: Dict[str, Dict[int, Tuple[int, str]]] = {}
    for i, r in enumerate(records):
        wanted.setdefault(hash_of[r["game_id"]], {})[int(r["ply_index"])] = (i, r["fen"])
    n = len(records)
    four = np.full(n, -1, np.int64)
    eight = np.full(n, -1, np.int64)
    scores = np.zeros((n, len(PLAN_ORDER)), np.float32)
    done: set = set()
    with bsd.open_pgn_text(source) as handle:
        texts = islice(
            bsd.iter_raw_games(handle), skip, None if limit is None else skip + int(limit)
        )
        with mp.get_context("spawn").Pool(workers, _init_rules, (wanted,)) as pool:
            pending: deque = deque()

            def take() -> None:
                result = pending.popleft().get()
                if result and result[0] not in done:
                    done.add(result[0])
                    for row, p4, p8, s in result[1]:
                        four[row], eight[row], scores[row] = p4, p8, s

            for text in texts:
                pending.append(pool.apply_async(_rules_for_text, (text,)))
                if len(pending) >= workers * 20:
                    take()
                if len(done) == len(wanted):
                    break
            while pending:
                take()
    if (four < 0).any():
        raise SystemExit(f"rules missing for {(four < 0).sum()} of {n} rows in {records_csv}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rules4=four, rules8=eight, scores8=scores)


# ------------------------------- steps ----------------------------------- #
def _run(name: str, args: List[str], done: Path, python: Optional[str] = None) -> None:
    if done.exists():
        print(f"skip {name} ({done.name} exists)", flush=True)
        return
    print(f"running {name}", flush=True)
    start = time.time()
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / f"v3_{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.call(
            [python or sys.executable, "-u", *args],
            cwd=_REPO_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if code != 0 or not done.exists():
        raise SystemExit(f"FAILED {name} (exit {code}); see experiments/logs/v3_{name}.log")
    print(f"finished {name} in {(time.time() - start) / 60:.1f} min", flush=True)


def _script(name: str) -> str:
    return str(_REPO_ROOT / "scripts" / name)


def _logits(variant: str, seed: int, tag: str, tensors: Path, rows: Optional[np.ndarray] = None):
    """Raw logits of one checkpoint on ``rows`` (all rows when ``None``)."""
    import final_training as ft  # noqa: PLC0415 - needs torch only here
    import torch  # noqa: PLC0415

    from src.models.logger import load_checkpoint  # noqa: PLC0415

    cfg = ft.VARIANTS[variant]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ft._build_model(cfg)
    load_checkpoint(ft._ckpt_path(variant, seed, tag), model)
    model.to(device).eval()
    x = np.load(tensors, mmap_mode="r")
    rows = np.arange(len(x)) if rows is None else np.asarray(rows)
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 2048):
            batch = np.array(x[rows[i : i + 2048], -cfg["keep"] :], np.float32)
            out.append(model(torch.from_numpy(batch).to(device)).cpu().numpy())
    return np.concatenate(out)


def _both(y: np.ndarray, logits: np.ndarray, bias: Dict[str, float], auc: bool = False):
    """Metrics of the raw and the bias-adjusted output."""
    vec = np.array([bias[c] for c in CLASS_NAMES], np.float32)
    return {
        "raw": metrics(y, logits.argmax(1), softmax(logits) if auc else None),
        "adjusted": metrics(y, (logits + vec).argmax(1), softmax(logits + vec) if auc else None),
    }


def _fit_bias(name: str, variant: str, seed: int, tag: str) -> Dict[str, Any]:
    out = OUT / f"bias_{name}.json"
    _run(
        f"bias_{name}",
        [_script("tune_logit_bias.py"), "--variant", variant, "--seed", str(seed)]
        + ["--tag", tag, "--data-dir", str(DATA), "--out", str(out)],
        out,
    )
    return _read(out)


def run_seed(variant: str, seed: int) -> Dict[str, Any]:
    """Train, fit the bias, measure the gap and score validation for one run."""
    stem = f"{variant}_s{seed}"
    train_out, gap_out = OUT / f"train_{stem}.json", OUT / f"gap_{stem}.json"
    common = ["--variant", variant, "--tag", TAG, "--data-dir", str(DATA)]
    _run(
        f"train_{stem}",
        [_script("final_training.py"), "--phase", "train", *common, "--seeds", str(seed)]
        + ["--epochs", str(EPOCHS), "--patience", str(PATIENCE), "--threads", "8"]
        + ["--out", str(train_out)],
        train_out,
    )
    bias = _fit_bias(stem, variant, seed, TAG)
    _run(
        f"gap_{stem}",
        [_script("measure_gap.py"), *common, "--seed", str(seed), "--threads", "8"]
        + ["--out", str(gap_out)],
        gap_out,
    )
    gap, train = _read(gap_out), _read(train_out)[-1]
    val_out = OUT / f"val_{stem}.json"
    if not val_out.exists():
        y = np.load(DATA / "val_labels.npy")
        keep = filtered_mask(bsd._read_csv(DATA / "val_records.csv"))
        z = _logits(variant, seed, TAG, DATA / "val_tensors.npy")
        _write(
            val_out,
            {
                "all_positions": _both(y, z, bias["bias"]),
                "filtered": _both(y[keep], z[keep], bias["bias"]),
            },
        )
    return {
        "score": fold_mean(bias),
        "raw_f1": bias["val_macro_f1_before"],
        "bias": bias["bias"],
        "f1_gap": gap["macro_f1_gap_natural"],
        "acc_gap": gap["accuracy_gap_natural"],
        "chain_recall_gap": gap["recall_gap_trained_on_minus_val"]["CHAIN_UNDERMINE"],
        "best_epoch": train["best_epoch"],
        "epochs_run": train["epochs_run"],
        "train_rows": train["train_windows"],
        "minutes": round(train["seconds"] / 60, 1),
    }


def comparisons(cpu_python: str, workers: int) -> Dict[str, Any]:
    """Always no-plan, past-only rules and the refitted old models on validation."""
    meta = _read(DATA / "meta_val.json")
    reference = _read(Path(meta["reference"]) / "meta.json")
    rules_file = OUT / "rules_val.npz"
    _run(
        "rules_val",
        [_script("run_v3.py"), "--rules-only", "val", "--workers", str(workers)],
        rules_file,
        cpu_python,
    )
    v1 = _fit_bias("v1_refit", **V1)
    v2 = _fit_bias("v2_refit", **V2)
    out = OUT / "comparisons_val.json"
    if out.exists():
        return _read(out)
    y = np.load(DATA / "val_labels.npy")
    keep = filtered_mask(bsd._read_csv(DATA / "val_records.csv"))
    rules = np.load(rules_file)
    shipped = _read(CKPT / "mindcheck_final.json")["logit_bias"]
    z1 = _logits(tensors=DATA / "val_tensors.npy", **V1)
    z2 = _logits(tensors=DATA / "val_tensors.npy", **V2)
    table: Dict[str, Any] = {
        "primary": {"v1_refit": fold_mean(v1), "v2_refit": fold_mean(v2)},
        "bias": {"v1_refit": v1["bias"], "v2_refit": v2["bias"], "v1_shipped": shipped},
        "games_scanned_by_reference": reference["games_scanned"],
    }
    for view, idx in (("all_positions", np.ones(len(y), bool)), ("filtered", keep)):
        table[view] = {
            "always_no_plan": metrics(y[idx], np.full(int(idx.sum()), NO_PLAN)),
            "rules_4_boards": metrics(y[idx], rules["rules4"][idx]),
            "rules_8_boards": metrics(y[idx], rules["rules8"][idx]),
            "v1_shipped": _both(y[idx], z1[idx], shipped)["adjusted"],
            "v1_refit": _both(y[idx], z1[idx], v1["bias"]),
            "v2_refit": _both(y[idx], z2[idx], v2["bias"]),
        }
    _write(out, table)
    return table


def screen() -> str:
    runs = {v: run_seed(v, 42) for v in SCREEN}
    scores = {v: r["score"] for v, r in runs.items()}
    good = qualifying(scores)
    combined = None
    if len(good) >= 2:
        import final_training as ft  # noqa: PLC0415

        combined = ft.combined_name(good[0], good[1])
        runs[combined] = run_seed(combined, 42)
        scores[combined] = runs[combined]["score"]
    winner = pick_winner(scores, combined)
    _write(
        OUT / "screen.json",
        {"runs": runs, "qualifying": good, "combined": combined, "winner": winner},
    )
    print(f"decision screen: scores { {v: round(s, 4) for v, s in scores.items()} }", flush=True)
    print(f"decision screen: winner {winner}", flush=True)
    return winner


def confirm(winner: str, v1_score: float) -> Dict[str, Any]:
    out = OUT / "selection.json"
    variants = list(dict.fromkeys([BASE, winner, ONE_PLY]))
    runs = {v: {s: run_seed(v, s) for s in SEEDS} for v in variants}
    if out.exists():
        return _read(out)
    chosen = max(SEEDS, key=lambda s: runs[winner][s]["score"])
    summary = {
        v: {
            key: {
                "mean": float(np.mean([r[key] for r in by_seed.values()])),
                "std": float(np.std([r[key] for r in by_seed.values()], ddof=1)),
                "min": float(min(r[key] for r in by_seed.values())),
                "max": float(max(r[key] for r in by_seed.values())),
            }
            for key in ("score", "raw_f1", "f1_gap", "acc_gap")
        }
        for v, by_seed in runs.items()
    }
    selection = {
        "winner": winner,
        "chosen_seed": chosen,
        "one_ply_seed": max(SEEDS, key=lambda s: runs[ONE_PLY][s]["score"]),
        "gates_validation": validation_gates(runs[winner], v1_score),
        "runs": {v: {str(s): r for s, r in by_seed.items()} for v, by_seed in runs.items()},
        "summary": summary,
        "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write(out, selection)
    gates = {k: g["passed"] for k, g in selection["gates_validation"].items()}
    print(f"decision confirm: seed {chosen}, validation gates {gates}", flush=True)
    return _read(out)


def training_metrics(selection: Dict[str, Any]) -> None:
    """Metrics on every row each confirmation run trained on (balanced class mix)."""
    import final_training as ft  # noqa: PLC0415

    out = OUT / "training_metrics.json"
    if out.exists():
        return
    table: Dict[str, Any] = {}
    for variant, by_seed in selection["runs"].items():
        cfg = ft.VARIANTS[variant]
        train = bsd.load_scaled_dataset(
            DATA,
            balance_train=True,
            seed=42,
            splits=("train",),
            balance_select=cfg["balance"],
            train_sample_kinds=cfg.get("rows"),
            exclude_train_status=cfg.get("drop_status"),
        )["train"]
        rows, y = train.tensors.indices, np.asarray(train.labels)
        for seed, run in by_seed.items():
            z = _logits(variant, int(seed), TAG, DATA / "train_tensors.npy", rows)
            table[f"{variant}_s{seed}"] = _both(y, z, run["bias"])
    _write(out, table)


def _app_output(logits: np.ndarray, bias: Dict[str, float], rule_scores: np.ndarray, alpha: float):
    """Class ids the app would show: temperature 1.2, blend, then the abstention gates."""
    from src.tracking.fusion import PLAN_LABELS, HybridFusionEngine, temperature_scale

    if list(PLAN_LABELS) != CLASS_NAMES:
        raise SystemExit("fusion class order differs from the label order.")
    engine = HybridFusionEngine(alpha=alpha, temperature=1.2)
    biased = logits + np.array([bias[c] for c in CLASS_NAMES], np.float32)
    shown = np.empty(len(biased), np.int64)
    for i, row in enumerate(biased):
        rule = {p: float(v) for p, v in zip(PLAN_ORDER, rule_scores[i])}
        rule["NO_PLAN"] = 0.0
        fused = engine.fuse_probs(temperature_scale(row.tolist(), 1.2), rule)
        shown[i] = CLASS_NAMES.index(fused.predicted_class)
    return shown


def evaluate_holdout(
    selection: Dict[str, Any], comparisons_val: Dict[str, Any], cpu_python: str, workers: int
) -> Dict[str, Any]:
    """Score every listed model once on holdout 3 (guarded by a marker)."""
    result_path, marker = OUT / "holdout3_results.json", OUT / "HOLDOUT3_USED.marker"
    if result_path.exists():
        return _read(result_path)
    rules_file = OUT / "rules_holdout3.npz"
    _run(
        "rules_holdout3",
        [_script("run_v3.py"), "--rules-only", "holdout3", "--workers", str(workers)],
        rules_file,
        cpu_python,
    )
    if marker.exists():
        raise SystemExit(f"{marker} exists but no result: inspect before touching the holdout.")
    marker.write_text("third holdout evaluation started\n", encoding="utf-8")
    full = HOLDOUT3["full"]
    y = np.load(full / "test_labels.npy")
    records = bsd._read_csv(full / "test_records.csv")
    games = [r["game_id"] for r in records]
    kept = {r["window_id"] for r in bsd._read_csv(HOLDOUT3["filtered"] / "test_records.csv")}
    filtered = np.array([i for i, r in enumerate(records) if r["window_id"] in kept])
    if len(filtered) != len(kept):
        raise SystemExit("filtered holdout windows do not all appear in the full holdout.")
    views = {
        "all_positions": np.arange(len(y)),
        "filtered": filtered,
        "per_game_25": per_game_sample(games, PER_GAME),
    }
    rules = np.load(rules_file)
    bias_of = comparisons_val["bias"]
    models: Dict[str, Tuple[str, int, str, Dict[str, float]]] = {
        "v1_refit": (V1["variant"], V1["seed"], V1["tag"], bias_of["v1_refit"]),
        "v2_refit": (V2["variant"], V2["seed"], V2["tag"], bias_of["v2_refit"]),
    }
    for variant, by_seed in selection["runs"].items():
        for seed, run in by_seed.items():
            models[f"{variant}_s{seed}"] = (variant, int(seed), TAG, run["bias"])

    winner, chosen = selection["winner"], selection["chosen_seed"]
    final_name = f"{winner}_s{chosen}"
    one_ply_name = f"{ONE_PLY}_s{selection['one_ply_seed']}"
    table: Dict[str, Any] = {"models": {}, "views": {k: int(len(v)) for k, v in views.items()}}
    adjusted: Dict[str, np.ndarray] = {}
    full_tensors = full / "test_tensors.npy"
    for name, (variant, seed, tag, bias) in models.items():
        z = _logits(variant, seed, tag, full_tensors)
        table["models"][name] = {
            view: _both(y[idx], z[idx], bias, auc=view == "all_positions")
            for view, idx in views.items()
        }
        vec = np.array([bias[c] for c in CLASS_NAMES], np.float32)
        adjusted[name] = (z + vec).argmax(1)
        if name == "v1_refit":
            shipped = bias_of["v1_shipped"]
            table["models"]["v1_shipped"] = {
                view: {"adjusted": _both(y[idx], z[idx], shipped)["adjusted"]}
                for view, idx in views.items()
            }
        if name == final_name:
            for label, alpha in (("app_neural_only", 1.0), ("app_hybrid", 0.70)):
                shown = _app_output(z, bias, rules["scores8"], alpha)
                table[label] = {view: metrics(y[idx], shown[idx]) for view, idx in views.items()}
    for label, pred in (
        ("always_no_plan", np.full_like(y, NO_PLAN)),
        ("rules_4_boards", rules["rules4"]),
        ("rules_8_boards", rules["rules8"]),
    ):
        table["models"][label] = {view: metrics(y[idx], pred[idx]) for view, idx in views.items()}
    table["final_model"] = final_name
    table["one_ply_model"] = one_ply_name
    table["bootstrap_macro_f1_diff_95"] = {
        f"final_minus_{other}": bootstrap_f1_diff(y, adjusted[final_name], pred, games)
        for other, pred in (
            ("rules_4_boards", rules["rules4"]),
            ("rules_8_boards", rules["rules8"]),
            ("one_ply", adjusted[one_ply_name]),
            ("v1_refit", adjusted["v1_refit"]),
        )
    }
    _write(result_path, table)
    return table


def export_candidate(selection: Dict[str, Any], gates: Dict[str, Any]) -> None:
    """Save the final seed as ``mindcheck_v3_candidate`` (never ``mindcheck_final``)."""
    import final_training as ft  # noqa: PLC0415

    from src.models.export import export_to_onnx, export_to_torchscript, verify_onnx_matches
    from src.models.inference import DeployableModel, load_deployable, save_deployable
    from src.models.logger import load_checkpoint

    winner, seed = selection["winner"], selection["chosen_seed"]
    run = selection["runs"][winner][str(seed)]
    cfg = ft.VARIANTS[winner]
    model = DeployableModel(
        keep=cfg["keep"], bias=[run["bias"][c] for c in CLASS_NAMES], dropout=cfg["dropout"]
    )
    load_checkpoint(ft._ckpt_path(winner, seed, TAG), model.backbone)
    model.eval()
    base = CKPT / "mindcheck_v3_candidate"
    pt = save_deployable(model, base.with_suffix(".pt"), {"variant": winner, "seed": seed})
    onnx_path = export_to_onnx(model, base.with_suffix(".onnx"))
    if not verify_onnx_matches(load_deployable(pt), onnx_path):
        raise SystemExit("ONNX export does not match PyTorch output.")
    export_to_torchscript(model, CKPT / "mindcheck_v3_candidate.ts.pt")
    _write(
        base.with_suffix(".json"),
        {
            "version": "v3 candidate",
            "variant": winner,
            "seed": seed,
            "keep_channels": cfg["keep"],
            "input": "(B,112,8,8) float32; the newest channels are sliced internally",
            "class_names": CLASS_NAMES,
            "logit_bias": run["bias"],
            "labels": "rule-engine weak labels (side_to_move_v2); not human annotation",
            "gates": gates,
            "protocol": "docs/V3_PROTOCOL.md",
        },
    )


def _rules_only(split: str, workers: int) -> None:
    if split == "val":
        reference = _read(Path(_read(DATA / "meta_val.json")["reference"]) / "meta.json")
        compute_rules(
            DATA / "val_records.csv",
            Path(_read(DATA / "meta_val.json")["reference"]) / "games.csv",
            bsd.DEFAULT_ARCHIVE,
            0,
            reference["games_scanned"],
            OUT / "rules_val.npz",
            workers,
        )
        return
    meta = _read(HOLDOUT3["full"] / "meta.json")
    compute_rules(
        HOLDOUT3["full"] / "test_records.csv",
        HOLDOUT3["full"] / "games.csv",
        bsd.DEFAULT_ARCHIVE,
        meta["raw_games_skipped"],
        meta["raw_games_scanned_after_skip"],
        OUT / "rules_holdout3.npz",
        workers,
    )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run the pre-registered v3 protocol.")
    ap.add_argument("--cpu-python", default=sys.executable, help="Interpreter for CPU-only stages.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rules-only", choices=["val", "holdout3"], help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.rules_only:
        _rules_only(args.rules_only, args.workers)
        return 0
    for split in ("train", "val"):
        meta = _read(DATA / f"meta_{split}.json")
        if not all(meta["checks"].values()) or meta.get("label_version") != "side_to_move_v2":
            raise SystemExit(f"{split} data is not a verified side_to_move_v2 build.")
    OUT.mkdir(parents=True, exist_ok=True)
    if hasattr(ctypes, "windll"):  # keep Windows awake while running only
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    table = comparisons(args.cpu_python, args.workers)
    print(f"decision comparisons: primary {table['primary']}", flush=True)
    winner = screen()
    selection = confirm(winner, table["primary"]["v1_refit"])
    training_metrics(selection)

    # The choice above is on disk before holdout 3 exists.
    _run(
        "holdout3_build",
        [_script("build_fresh_holdout.py"), "--max-games", "6000"]
        + ["--out-filtered", str(HOLDOUT3["filtered"]), "--out-full", str(HOLDOUT3["full"])]
        + ["--after-holdout", *map(str, USED_HOLDOUTS), "--workers", str(args.workers)],
        HOLDOUT3["full"] / "meta.json",
        args.cpu_python,
    )
    results = evaluate_holdout(selection, table, args.cpu_python, args.workers)
    winner, chosen = selection["winner"], selection["chosen_seed"]
    seeds = {
        int(s): {
            "val_raw_f1": run["raw_f1"],
            "holdout_raw_f1": results["models"][f"{winner}_s{s}"]["per_game_25"]["raw"]["macro_f1"],
            "holdout_biased_f1": results["models"][f"{winner}_s{s}"]["per_game_25"]["adjusted"][
                "macro_f1"
            ],
        }
        for s, run in selection["runs"][winner].items()
    }
    gates = dict(selection["gates_validation"])
    gates.update(
        holdout_gates(
            seeds,
            results["models"]["v1_refit"]["per_game_25"]["adjusted"]["macro_f1"],
            chosen,
        )
    )
    passed = all(gates[g]["passed"] for g in "ABCDE")
    export_candidate(selection, gates)
    _write(
        OUT / "final.json",
        {"winner": winner, "chosen_seed": chosen, "gates": gates, "all_gates_passed": passed},
    )
    print(
        f"COMPLETE. gates { {k: g['passed'] for k, g in gates.items()} } all_passed={passed}. "
        "mindcheck_final was not changed.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
