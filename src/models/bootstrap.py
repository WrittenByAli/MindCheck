"""Game-cluster bootstrap confidence interval calculator (Task 2.7, Subtask 2.7.3).

Computes 95% confidence intervals for Macro-F1 by resampling game IDs with
replacement B = 1,000 times (cluster bootstrap).  Respecting game-level
clustering prevents artificially narrow CIs that arise from treating correlated
within-game windows as independent observations.

Outputs:
    ``experiments/bootstrap_confidence_intervals.json`` (per system)
    ``experiments/bootstrap_paired_differences.json`` (system A minus system B)

Report as: Macro-F1 = point_estimate  [95% CI: p2.5, p97.5]

CLI usage:
    python -m src.models.bootstrap \\
        --results    experiments/evaluation_results.csv \\
        --output_dir experiments/ \\
        --n_bootstrap 1000 \\
        --seed 42

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.tracking.fusion import PLAN_LABELS  # noqa: E402

__all__ = [
    "cluster_bootstrap_f1",
    "paired_bootstrap_difference",
    "run_bootstrap",
]

logger = logging.getLogger(__name__)

_SYSTEMS: Dict[str, str] = {
    "history_resnet": "hist_pred",
    "single_board": "single_pred",
    "rule_baseline": "rule_pred",
    "hybrid": "hybrid_pred",
}


# Reported comparisons: (name, system A, system B) -> macro_f1(A) - macro_f1(B).
_COMPARISONS = [
    ("history_minus_single_board", "history_resnet", "single_board"),
    ("history_minus_rule", "history_resnet", "rule_baseline"),
    ("hybrid_minus_history", "hybrid", "history_resnet"),
]


# ── Core bootstrap algorithm ─────────────────────────────────────────────────


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=PLAN_LABELS, average="macro", zero_division=0))


def _game_resamples(game_ids: np.ndarray, n_bootstrap: int, seed: int) -> Iterator[np.ndarray]:
    """Yield row indices for each resample of whole games, with replacement."""
    rng = np.random.default_rng(seed)
    unique_ids = np.unique(game_ids)
    rows_of = {uid: np.where(game_ids == uid)[0] for uid in unique_ids}
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        yield np.concatenate([rows_of[gid] for gid in sampled])


def cluster_bootstrap_f1(
    game_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Cluster bootstrap for Macro-F1 with game-level resampling.

    Args:
        game_ids:    Array of game ID strings, one per window (len N).
        y_true:      True labels (len N).
        y_pred:      Predicted labels (len N).
        n_bootstrap: Number of bootstrap iterations.
        seed:        Random seed for reproducibility.
        alpha:       Two-tailed alpha level (default 0.05 → 95% CI).

    Returns:
        Dict with keys ``mean``, ``ci_lower``, ``ci_upper``, ``std``,
        ``n_windows``, ``n_games``.
    """
    boot_arr = np.array(
        [
            _macro_f1(y_true[idx], y_pred[idx])
            for idx in _game_resamples(game_ids, n_bootstrap, seed)
        ]
    )
    lower = float(np.percentile(boot_arr, alpha / 2 * 100))
    upper = float(np.percentile(boot_arr, (1 - alpha / 2) * 100))

    return {
        "point_estimate": round(_macro_f1(y_true, y_pred), 4),
        "mean": round(float(boot_arr.mean()), 4),
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "std": round(float(boot_arr.std()), 4),
        "n_windows": int(len(y_true)),
        "n_games": int(len(np.unique(game_ids))),
    }


def paired_bootstrap_difference(
    game_ids: np.ndarray,
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_bootstrap: int = 1_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """CI for ``macro_f1(pred_a) - macro_f1(pred_b)`` on the same resampled games.

    Pairing matters: comparing two separate intervals for overlap is not a test
    of whether one system is better than the other.
    """
    diffs = np.array(
        [
            _macro_f1(y_true[idx], pred_a[idx]) - _macro_f1(y_true[idx], pred_b[idx])
            for idx in _game_resamples(game_ids, n_bootstrap, seed)
        ]
    )
    return {
        "point_difference": round(_macro_f1(y_true, pred_a) - _macro_f1(y_true, pred_b), 4),
        "ci_lower": round(float(np.percentile(diffs, alpha / 2 * 100)), 4),
        "ci_upper": round(float(np.percentile(diffs, (1 - alpha / 2) * 100)), 4),
        "n_windows": int(len(y_true)),
        "n_games": int(len(np.unique(game_ids))),
    }


# ── Main entry point ──────────────────────────────────────────────────────────


def run_bootstrap(
    results_csv: str | Path,
    output_dir: str | Path,
    n_bootstrap: int = 1_000,
    seed: int = 42,
) -> Dict[str, Dict]:
    """Compute bootstrap CIs for all four systems and save to JSON.

    Args:
        results_csv:   Path to ``evaluation_results.csv``.
        output_dir:    Root output directory.
        n_bootstrap:   Bootstrap iterations.
        seed:          Random seed.

    Returns:
        Dict mapping system key → bootstrap result dict.
    """
    results_csv = Path(results_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_csv)
    game_ids = df["game_id"].values
    y_true = df["true_label"].values

    all_cis: Dict[str, Dict] = {}

    for sys_key, pred_col in _SYSTEMS.items():
        if pred_col not in df.columns:
            logger.warning("Column %s not in results CSV — skipping.", pred_col)
            continue

        y_pred = df[pred_col].values
        logger.info(
            "Bootstrapping %s (%d iterations, %d games)…",
            sys_key,
            n_bootstrap,
            len(np.unique(game_ids)),
        )
        ci = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=n_bootstrap, seed=seed)
        all_cis[sys_key] = ci
        logger.info(
            "  %s: Macro-F1 = %.4f  [95%% CI: %.4f, %.4f]",
            sys_key,
            ci["mean"],
            ci["ci_lower"],
            ci["ci_upper"],
        )

    out_path = output_dir / "bootstrap_confidence_intervals.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(all_cis, fh, indent=2)
    logger.info("Saved bootstrap CIs → %s", out_path)

    differences = {
        name: paired_bootstrap_difference(
            game_ids,
            y_true,
            df[_SYSTEMS[a]].values,
            df[_SYSTEMS[b]].values,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for name, a, b in _COMPARISONS
        if _SYSTEMS[a] in df.columns and _SYSTEMS[b] in df.columns
    }
    diff_path = output_dir / "bootstrap_paired_differences.json"
    diff_path.write_text(json.dumps(differences, indent=2), encoding="utf-8")
    logger.info("Saved paired differences → %s", diff_path)

    return all_cis


# ── CLI ───────────────────────────────────────────────────────────────────────


def _cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="MindCheck game-cluster bootstrap CI")
    p.add_argument("--results", required=True, help="Path to evaluation_results.csv")
    p.add_argument("--output_dir", default="experiments/", help="Output directory")
    p.add_argument("--n_bootstrap", type=int, default=1_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_bootstrap(args.results, args.output_dir, args.n_bootstrap, args.seed)


if __name__ == "__main__":
    _cli()
