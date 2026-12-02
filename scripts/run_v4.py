"""Run the v4 protocol (docs/V4_PROTOCOL.md): more training data + a seed ensemble.

Resumable (a step whose output file exists is skipped) and self-healing: each step
runs under a watchdog that kills and restarts it if its log stops growing for
--stall-minutes, up to --max-retries times, after which the step is reported FAILED
and the whole run stops (nothing is left half-finished silently).

Never writes mindcheck_final. Prerequisite: data/processed/allpos_stm_v4 (built by
build_extra_train.py + combine_train_v4.py). Usage::

    .venv\\Scripts\\python.exe -u scripts/run_v4.py --cpu-python <python> --workers 3
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import run_v3  # noqa: E402
from run_v2 import _read, _write, fold_mean  # noqa: E402
from run_v3 import CLASS_NAMES, NO_PLAN  # noqa: E402

SEEDS = [42, 123, 999]
EPOCHS, PATIENCE = 16, 3
VARIANT, TAG = "S3_stm_no_ties", "_v4"
DATA = _REPO_ROOT / "data" / "processed" / "allpos_stm_v4"
OUT = _REPO_ROOT / "experiments" / "v4"
LOGS = _REPO_ROOT / "experiments" / "logs"
CKPT = _REPO_ROOT / "models" / "checkpoints"
HOLDOUT4 = {k: _REPO_ROOT / "data" / "processed" / f"holdout4_{k}" for k in ("filtered", "full")}
EARLIER_HOLDOUTS = [
    _REPO_ROOT / "data" / "processed" / n
    for n in ("holdout_full", "holdout2_full", "holdout3_full")
]
EXTRA_TRAIN_DIR = _REPO_ROOT / "data" / "processed" / "extra_train_v4"
V3_DIR = _REPO_ROOT / "experiments" / "v3"
V1 = {"variant": "D_random_balance", "seed": 999, "tag": "_loopr2"}
V3_CANDIDATE = {"variant": VARIANT, "seed": 42, "tag": "_v3"}


class StepFailed(RuntimeError):
    pass


def _run(
    name: str,
    args: List[str],
    done: Path,
    python: Optional[str],
    stall_minutes: float,
    max_retries: int,
) -> None:
    """Run ``args`` under ``python``; kill and retry on a stalled log, skip if already done."""
    if done.exists():
        print(f"skip {name} ({done.name} exists)", flush=True)
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"v4_{name}.log"
    for attempt in range(1, max_retries + 2):
        print(f"running {name} (attempt {attempt})", flush=True)
        start = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(args)}\n")
            log.flush()
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            proc = subprocess.Popen(
                [python or sys.executable, "-u", *args],
                cwd=_REPO_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
                creationflags=flags,
            )
            last_size, last_growth = log_path.stat().st_size, time.time()
            while proc.poll() is None:
                time.sleep(30)
                size = log_path.stat().st_size
                if size > last_size:
                    last_size, last_growth = size, time.time()
                elif time.time() - last_growth > stall_minutes * 60:
                    log.write(f"\n[watchdog] no output for {stall_minutes} min; killing\n")
                    log.flush()
                    if sys.platform == "win32":
                        subprocess.call(["taskkill", "/PID", str(proc.pid), "/T", "/F"])
                    else:
                        proc.terminate()
                    proc.wait(timeout=30)
                    break
            code = proc.poll()
        if code == 0 and done.exists():
            print(f"finished {name} in {(time.time() - start) / 60:.1f} min", flush=True)
            return
        print(f"{name} attempt {attempt} did not finish cleanly (exit {code})", flush=True)
    raise StepFailed(f"step {name} failed after {max_retries + 1} attempts; see {log_path}")


def _script(name: str) -> str:
    return str(_REPO_ROOT / "scripts" / name)


def run_seed(seed: int, python: Optional[str], stall: float, retries: int) -> Dict[str, Any]:
    stem = f"{VARIANT}_s{seed}"
    train_out, gap_out, val_out = (OUT / f"{k}_{stem}.json" for k in ("train", "gap", "val"))
    bias_out = OUT / f"bias_{stem}.json"
    common = ["--variant", VARIANT, "--tag", TAG, "--data-dir", str(DATA)]
    _run(
        f"train_{stem}",
        [_script("final_training.py"), "--phase", "train", *common, "--seeds", str(seed)]
        + [
            "--epochs",
            str(EPOCHS),
            "--patience",
            str(PATIENCE),
            "--threads",
            "8",
            "--out",
            str(train_out),
        ],
        train_out,
        python,
        stall,
        retries,
    )
    _run(
        f"bias_{stem}",
        [_script("tune_logit_bias.py"), "--variant", VARIANT, "--seed", str(seed), "--tag", TAG]
        + ["--data-dir", str(DATA), "--out", str(bias_out)],
        bias_out,
        python,
        stall,
        retries,
    )
    _run(
        f"gap_{stem}",
        [_script("measure_gap.py"), "--variant", VARIANT, "--seed", str(seed), "--tag", TAG]
        + ["--data-dir", str(DATA), "--threads", "8", "--out", str(gap_out)],
        gap_out,
        python,
        stall,
        retries,
    )
    bias, gap, train = _read(bias_out), _read(gap_out), _read(train_out)[-1]
    if not val_out.exists():
        y = np.load(DATA / "val_labels.npy")
        keep = run_v3.filtered_mask(run_v3.bsd._read_csv(DATA / "val_records.csv"))
        z = run_v3._logits(VARIANT, seed, TAG, DATA / "val_tensors.npy")
        _write(
            val_out,
            {
                "all_positions": run_v3._both(y, z, bias["bias"]),
                "filtered": run_v3._both(y[keep], z[keep], bias["bias"]),
            },
        )
    return {
        "seed": seed,
        "score": fold_mean(bias),
        "raw_f1": bias["val_macro_f1_before"],
        "bias": bias["bias"],
        "f1_gap": gap["macro_f1_gap_natural"],
        "acc_gap": gap["accuracy_gap_natural"],
        "train_windows": train["train_windows"],
        "best_epoch": train["best_epoch"],
        "epochs_run": train["epochs_run"],
    }


def ensemble_logits(tensors: Path, runs: Dict[int, Dict[str, Any]]) -> np.ndarray:
    total = None
    for seed, run in runs.items():
        z = run_v3._logits(VARIANT, seed, TAG, tensors)
        vec = np.array([run["bias"][c] for c in CLASS_NAMES], np.float32)
        total = (z + vec) if total is None else total + (z + vec)
    return total / len(runs)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run the v4 protocol.")
    ap.add_argument("--cpu-python", default=sys.executable)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--stall-minutes", type=float, default=25.0)
    ap.add_argument("--max-retries", type=int, default=1)
    args = ap.parse_args(argv)
    meta = _read(DATA / "meta_train.json") if (DATA / "meta_train.json").exists() else None
    if not meta or not all(meta["checks"].values()):
        raise SystemExit(f"{DATA} missing or has a failed check; run combine_train_v4.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    if hasattr(ctypes, "windll"):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    stall, retries = args.stall_minutes, args.max_retries

    runs = {s: run_seed(s, None, stall, retries) for s in SEEDS}
    val_y = np.load(DATA / "val_labels.npy")
    ens_logits_val = ensemble_logits(DATA / "val_tensors.npy", runs)
    ens_val = run_v3.metrics(val_y, ens_logits_val.argmax(1))
    scores = {s: r["score"] for s, r in runs.items()}
    mean_score = float(np.mean(list(scores.values())))
    v3_sel = _read(V3_DIR / "selection.json")
    v3_score = v3_sel["runs"][VARIANT][str(42)]["score"]
    comparisons = _read(V3_DIR / "comparisons_val.json")
    v1_score = comparisons["primary"]["v1_refit"]
    improved = (mean_score >= v3_score + 0.005) or (ens_val["macro_f1"] >= v3_score + 0.005)
    best_seed = max(runs, key=lambda s: runs[s]["score"])
    gate_a = mean_score >= v1_score + 0.010 or ens_val["macro_f1"] >= v1_score + 0.010
    bad_gap = [s for s, r in runs.items() if r["f1_gap"] > 0.03 or r["acc_gap"] > 0.02]
    gate_b = not bad_gap
    gate_c = float(np.std([r["raw_f1"] for r in runs.values()], ddof=1)) <= 0.005
    selection = {
        "mean_score": mean_score,
        "ensemble_score": ens_val["macro_f1"],
        "v3_candidate_score": v3_score,
        "improved_over_v3": improved,
        "best_seed": best_seed,
        "gates_validation": {
            "A": {"passed": gate_a},
            "B": {"passed": gate_b, "failed_seeds": bad_gap},
            "C": {"passed": gate_c},
        },
        "runs": runs,
    }
    _write(OUT / "selection.json", selection)
    print(
        f"decision v4 screen: {json.dumps({k: v for k, v in selection.items() if k != 'runs'}, default=str)}",
        flush=True,
    )

    _run(
        "holdout4_build",
        [
            _script("build_fresh_holdout.py"),
            "--max-games",
            "6000",
            "--out-filtered",
            str(HOLDOUT4["filtered"]),
        ]
        + [
            "--out-full",
            str(HOLDOUT4["full"]),
            "--after-holdout",
            *map(str, EARLIER_HOLDOUTS),
            str(EXTRA_TRAIN_DIR),
        ]
        + ["--workers", str(args.workers)],
        HOLDOUT4["full"] / "meta.json",
        args.cpu_python,
        stall,
        retries,
    )
    rules_file = OUT / "rules_holdout4.npz"
    _run(
        "rules_holdout4",
        [_script("compute_rules_for.py"), "--records", str(HOLDOUT4["full"] / "test_records.csv")]
        + [
            "--games",
            str(HOLDOUT4["full"] / "games.csv"),
            "--meta",
            str(HOLDOUT4["full"] / "meta.json"),
        ]
        + ["--out", str(rules_file), "--workers", str(max(1, args.workers - 1))],
        rules_file,
        args.cpu_python,
        stall,
        retries,
    )

    y = np.load(HOLDOUT4["full"] / "test_labels.npy")
    records = run_v3.bsd._read_csv(HOLDOUT4["full"] / "test_records.csv")
    kept = {r["window_id"] for r in run_v3.bsd._read_csv(HOLDOUT4["filtered"] / "test_records.csv")}
    filtered = np.array([i for i, r in enumerate(records) if r["window_id"] in kept])
    views = {"all_positions": np.arange(len(y)), "filtered": filtered}
    rules = np.load(rules_file)
    full_tensors = HOLDOUT4["full"] / "test_tensors.npy"

    v1_bias = comparisons["bias"]["v1_refit"]
    v1_logits = run_v3._logits(V1["variant"], V1["seed"], V1["tag"], full_tensors)
    v3_bias = _read(V3_DIR / f"bias_{VARIANT}_s42.json")["bias"]
    v3_logits = run_v3._logits(
        V3_CANDIDATE["variant"], V3_CANDIDATE["seed"], V3_CANDIDATE["tag"], full_tensors
    )
    table: Dict[str, Any] = {"models": {}}
    table["models"]["v1_refit"] = {
        v: run_v3._both(y[i], v1_logits[i], v1_bias) for v, i in views.items()
    }
    table["models"]["v3_candidate"] = {
        v: run_v3._both(y[i], v3_logits[i], v3_bias) for v, i in views.items()
    }
    for seed, run in runs.items():
        z = run_v3._logits(VARIANT, seed, TAG, full_tensors)
        table["models"][f"v4_s{seed}"] = {
            v: run_v3._both(y[i], z[i], run["bias"]) for v, i in views.items()
        }
    ens_full = ensemble_logits(full_tensors, runs)
    table["models"]["v4_ensemble"] = {
        v: {"adjusted": run_v3.metrics(y[i], ens_full[i].argmax(1))} for v, i in views.items()
    }
    for name, pred in (
        ("always_no_plan", np.full_like(y, NO_PLAN)),
        ("rules_4_boards", rules["rules4"]),
        ("rules_8_boards", rules["rules8"]),
    ):
        table["models"][name] = {v: run_v3.metrics(y[i], pred[i]) for v, i in views.items()}

    games = [r["game_id"] for r in records]
    best_v4_pred = (
        ensemble_logits(full_tensors, runs).argmax(1)
        if ens_val["macro_f1"] >= max(r["score"] for r in runs.values())
        else (
            run_v3._logits(VARIANT, best_seed, TAG, full_tensors)
            + np.array([runs[best_seed]["bias"][c] for c in CLASS_NAMES])
        ).argmax(1)
    )
    table["chosen_v4_predictor"] = (
        "ensemble"
        if ens_val["macro_f1"] >= max(r["score"] for r in runs.values())
        else f"seed_{best_seed}"
    )
    table["bootstrap_macro_f1_diff_95"] = {
        "v4_minus_v3_candidate": run_v3.bootstrap_f1_diff(
            y, best_v4_pred, v3_logits.argmax(1), games
        ),
        "v4_minus_v1_refit": run_v3.bootstrap_f1_diff(
            y,
            best_v4_pred,
            (v1_logits + np.array([v1_bias[c] for c in CLASS_NAMES])).argmax(1),
            games,
        ),
        "v4_minus_rules_4_boards": run_v3.bootstrap_f1_diff(
            y, best_v4_pred, rules["rules4"], games
        ),
    }
    diffs = {
        s: abs(table["models"][f"v4_s{s}"]["all_positions"]["raw"]["macro_f1"] - run["raw_f1"])
        for s, run in runs.items()
    }
    gate_d = max(diffs.values()) <= 0.020
    biased_full = {
        s: table["models"][f"v4_s{s}"]["all_positions"]["adjusted"]["macro_f1"] for s in runs
    }
    gate_e = (
        float(np.mean(list(biased_full.values()))) >= v1_score + 0.010
        and biased_full[best_seed]
        > table["models"]["v1_refit"]["all_positions"]["adjusted"]["macro_f1"]
    )
    gates = {
        **selection["gates_validation"],
        "D": {"passed": gate_d, "abs_diff": diffs},
        "E": {"passed": gate_e},
    }
    all_passed = all(gates[g]["passed"] for g in "ABCDE")

    import final_training as ft  # noqa: PLC0415

    from src.models.export import (  # noqa: PLC0415
        export_to_onnx,
        export_to_torchscript,
        verify_onnx_matches,
    )
    from src.models.inference import (  # noqa: PLC0415
        DeployableModel,
        load_deployable,
        save_deployable,
    )
    from src.models.logger import load_checkpoint  # noqa: PLC0415

    export_seed = best_seed
    cfg = ft.VARIANTS[VARIANT]
    model = DeployableModel(
        keep=cfg["keep"],
        bias=[runs[export_seed]["bias"][c] for c in CLASS_NAMES],
        dropout=cfg["dropout"],
    )
    load_checkpoint(ft._ckpt_path(VARIANT, export_seed, TAG), model.backbone)
    model.eval()
    base = CKPT / "mindcheck_v4_candidate"
    pt = save_deployable(model, base.with_suffix(".pt"), {"variant": VARIANT, "seed": export_seed})
    export_to_onnx(model, base.with_suffix(".onnx"))
    if not verify_onnx_matches(load_deployable(pt), base.with_suffix(".onnx")):
        raise StepFailed("ONNX export does not match PyTorch output.")
    export_to_torchscript(model, CKPT / "mindcheck_v4_candidate.ts.pt")
    _write(
        base.with_suffix(".json"),
        {
            "version": "v4 candidate (more data + ensemble)",
            "variant": VARIANT,
            "seed": export_seed,
            "predictor_used_for_gates": table["chosen_v4_predictor"],
            "class_names": CLASS_NAMES,
            "logit_bias": runs[export_seed]["bias"],
            "labels": "rule-engine weak labels (side_to_move_v2); not human annotation",
            "gates": gates,
            "protocol": "docs/V4_PROTOCOL.md",
        },
    )
    _write(OUT / "holdout4_results.json", table)
    _write(
        OUT / "final.json",
        {
            "gates": gates,
            "all_gates_passed": all_passed,
            "chosen_predictor": table["chosen_v4_predictor"],
        },
    )
    gate_status = {g: v["passed"] for g, v in gates.items()}
    print(
        f"V4 COMPLETE. gates {gate_status} all_passed={all_passed}. mindcheck_final was not changed.",
        flush=True,
    )
    (OUT / "ALL_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
