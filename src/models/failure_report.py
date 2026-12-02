"""Generate the failure analysis from evaluation outputs (Task 2.7, Subtask 2.7.4).

Every statement in the report is computed: predictions and probabilities come
from ``evaluation_results.csv``, move histories from the source PGN, and board
observations from the deterministic rule engine. The script does not guess why a
model erred.

CLI usage (after ``evaluate``, ``metrics`` and ``bootstrap``):
    python -m src.models.failure_report

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.evaluate import WindowHistory, load_histories  # noqa: E402
from src.rules.rule_engine import SymbolicRuleEngine  # noqa: E402
from src.tracking.fusion import PLAN_LABELS  # noqa: E402

__all__ = ["select_cases", "build_report"]

NO_PLAN = "NO_PLAN"
_SYSTEM_NAMES = {
    "history_resnet": "History CNN",
    "single_board": "Current-position CNN (1-ply)",
    "rule_baseline": "Rule-only detector",
    "hybrid": "Neural-rule hybrid",
}
_COMPARISON_NAMES = {
    "history_minus_single_board": "History CNN minus 1-ply CNN",
    "history_minus_rule": "History CNN minus rule-only",
    "hybrid_minus_history": "Hybrid minus history CNN",
}


def select_cases(results: pd.DataFrame, n: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pick the history model's most confident false positives and negatives.

    False positive: labelled ``NO_PLAN`` but a plan was predicted.
    False negative: labelled a plan but ``NO_PLAN`` was predicted.
    """
    fp = results[(results["true_label"] == NO_PLAN) & (results["hist_pred"] != NO_PLAN)]
    fn = results[(results["true_label"] != NO_PLAN) & (results["hist_pred"] == NO_PLAN)]
    prob_cols = [f"hist_p_{lbl.lower()}" for lbl in PLAN_LABELS]

    def _most_confident(frame: pd.DataFrame) -> pd.DataFrame:
        ranked = frame.assign(_confidence=frame[prob_cols].max(axis=1))
        ranked = ranked.sort_values(["_confidence", "window_id"], ascending=[False, True])
        return ranked.head(n)

    return _most_confident(fp), _most_confident(fn)


def _numbered_moves(history: WindowHistory) -> str:
    """The recorded half-moves in standard move-number notation."""
    board = history.boards[-1]
    end_ply = 2 * (board.fullmove_number - 1) + (0 if board.turn == chess.WHITE else 1)
    first_ply = end_ply - len(history.moves_san)
    parts: List[str] = []
    for offset, san in enumerate(history.moves_san):
        ply = first_ply + offset
        if ply % 2 == 0:
            parts.append(f"{ply // 2 + 1}. {san}")
        elif offset == 0:
            parts.append(f"{ply // 2 + 1}... {san}")
        else:
            parts.append(san)
    return " ".join(parts)


def _case_section(
    title: str,
    row: pd.Series,
    history: WindowHistory,
    focus_plan: str,
    annotators: Dict[str, str],
    plies: int,
    engine: SymbolicRuleEngine,
) -> List[str]:
    current = history.boards[-1]
    side = "White" if current.turn == chess.WHITE else "Black"
    score, evidence = engine.evaluate_for_side(history.boards, current.turn)[focus_plan]
    seen_moves = history.moves_san[-(plies - 1) :]
    lines = [
        f"### {title}",
        "",
        f"- **Window:** `{row['window_id']}` ({side} to move)",
        f"- **FEN:** `{row['fen_current']}`",
        f"- **Last 8 half-moves (shown to annotators):** {_numbered_moves(history)}",
        f"- **Visible to the history CNN:** the current position and the {plies - 1} before it "
        f"(changes made by `{' '.join(seen_moves)}`)",
        f"- **Human label:** `{row['true_label']}`"
        + (f" (annotators: {annotators.get(row['window_id'])})" if annotators else ""),
        f"- **History CNN:** `{row['hist_pred']}`",
        f"- **Other systems:** 1-ply `{row['single_pred']}`, rule-only `{row['rule_pred']}`, "
        f"hybrid `{row['hybrid_pred']}`",
        "",
        "| " + " | ".join(PLAN_LABELS) + " |",
        "|" + "---|" * len(PLAN_LABELS),
        "| " + " | ".join(f"{row[f'hist_p_{p.lower()}']:.3f}" for p in PLAN_LABELS) + " |",
        "",
        f"**Rule check for {side} on `{focus_plan}`:** score {score:.2f}."
        + (f" {'; '.join(evidence)}." if evidence else " No supporting board facts found."),
        "",
    ]
    return lines


def _annotator_labels(paths: Sequence[Path]) -> Dict[str, str]:
    """``window_id -> "A / B"`` from the two raw annotation sheets."""
    sheets = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            sheets.append({r["window_id"]: r["primary_label"] for r in csv.DictReader(fh)})
    if len(sheets) != 2:
        return {}
    first, second = sheets
    return {wid: f"{first[wid]} / {second[wid]}" for wid in first.keys() & second.keys()}


def build_report(
    results_dir: str | Path,
    pgn_path: str | Path,
    out_path: str | Path,
    annotation_sheets: Sequence[str | Path] = (),
    n_cases: int = 5,
) -> Path:
    """Write the markdown failure analysis and return its path."""
    results_dir = Path(results_dir)
    results = pd.read_csv(results_dir / "evaluation_results.csv")

    def _json(name: str) -> Dict:
        return json.loads((results_dir / name).read_text(encoding="utf-8"))

    meta = _json("evaluation_metadata.json")
    metrics = _json("metrics_summary.json")
    intervals = _json("bootstrap_confidence_intervals.json")
    differences = _json("bootstrap_paired_differences.json")
    plies = meta["history_model"]["plies"]
    n_games = results["game_id"].nunique()

    lines = [
        "# MindCheck Failure Analysis",
        "",
        "Generated by `python -m src.models.failure_report`. Do not edit the numbers by hand.",
        "",
        f"Test data: {len(results)} human-labelled windows from {n_games} games. "
        f"{meta['n_excluded']} of {meta['n_records_in_test_csv']} labelled windows were excluded "
        "because of training-data overlap (`data/annotations/benchmark_exclusions.csv`).",
        f"History CNN: `{meta['history_model']['file']}`, {plies} plies. "
        f"Baseline: `{meta['baseline_model']['file']}`, 1 ply. Both were trained on rule-engine "
        "weak labels, not on human labels.",
        "",
        "> **Test-set history.** An earlier run on this test set was invalid: it gave the models "
        "a made-up history and used an untrained baseline. Those numbers are withdrawn. "
        "No model, threshold or setting was chosen using either run.",
        "",
        "## Overall results",
        "",
        "| System | Accuracy | Macro-F1 | 95% CI (game-cluster bootstrap) |",
        "|---|---|---|---|",
    ]
    for key, name in _SYSTEM_NAMES.items():
        ci = intervals[key]
        lines.append(
            f"| {name} | {metrics[key]['accuracy']:.3f} | {metrics[key]['macro_f1']:.3f} "
            f"| [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}] |"
        )
    lines += [
        "",
        "Paired differences in macro-F1 (same resampled games for both systems):",
        "",
        "| Comparison | Difference | 95% CI | Interval excludes zero? |",
        "|---|---|---|---|",
    ]
    for key, name in _COMPARISON_NAMES.items():
        d = differences[key]
        excludes = "Yes" if d["ci_lower"] > 0 or d["ci_upper"] < 0 else "No"
        lines.append(
            f"| {name} | {d['point_difference']:+.3f} "
            f"| [{d['ci_lower']:+.3f}, {d['ci_upper']:+.3f}] | {excludes} |"
        )

    lines += ["", "## Per-class F1", ""]
    lines.append("| Class | Support | " + " | ".join(_SYSTEM_NAMES.values()) + " |")
    lines.append("|---|---|" + "---|" * len(_SYSTEM_NAMES))
    for label in PLAN_LABELS:
        cells = [f"{metrics[k]['per_class'][label]['f1']:.3f}" for k in _SYSTEM_NAMES]
        support = metrics["history_resnet"]["per_class"][label]["support"]
        lines.append(f"| {label} | {support} | " + " | ".join(cells) + " |")

    wrong = results[results["true_label"] != results["hist_pred"]]
    pairs = wrong.groupby(["true_label", "hist_pred"]).size().sort_values(ascending=False)
    lines += [
        "",
        "## History CNN error pattern",
        "",
        f"{len(wrong)} of {len(results)} windows are wrong. Most frequent confusions:",
        "",
        "| Human label | Predicted | Windows |",
        "|---|---|---|",
    ]
    lines += [f"| {t} | {p} | {c} |" for (t, p), c in pairs.head(8).items()]
    lines += ["", "Labelled versus predicted counts:", "", "| Class | Labelled | Predicted |"]
    lines.append("|---|---|---|")
    for label in PLAN_LABELS:
        labelled = int((results["true_label"] == label).sum())
        predicted = int((results["hist_pred"] == label).sum())
        lines.append(f"| {label} | {labelled} | {predicted} |")

    false_pos, false_neg = select_cases(results, n_cases)
    chosen = pd.concat([false_pos, false_neg])
    histories = load_histories(pgn_path, chosen.to_dict("records"))
    annotators = _annotator_labels([Path(p) for p in annotation_sheets])
    engine = SymbolicRuleEngine()

    all_fp = int(((results["true_label"] == NO_PLAN) & (results["hist_pred"] != NO_PLAN)).sum())
    all_fn = int(((results["true_label"] != NO_PLAN) & (results["hist_pred"] == NO_PLAN)).sum())
    lines += [
        "",
        "## Case selection",
        "",
        "Cases are not hand-picked. They are the history CNN's most confident errors of each type.",
        "",
        f"- **False positive:** labelled `NO_PLAN`, a plan predicted ({all_fp} in total).",
        f"- **False negative:** labelled a plan, `NO_PLAN` predicted ({all_fn} in total).",
        "",
        "Each case shows a rule check for the side to move on the predicted plan (false "
        "positives) or the labelled plan (false negatives). A rule check reports board facts. "
        "It is not proof that either the label or the model is right.",
        "",
    ]
    for heading, frame, kind, focus_col in (
        ("False positives", false_pos, "FP", "hist_pred"),
        ("False negatives", false_neg, "FN", "true_label"),
    ):
        lines += [f"## {heading} ({len(frame)})", ""]
        for number, (_, row) in enumerate(frame.iterrows(), start=1):
            lines += _case_section(
                f"{kind}-{number}: label {row['true_label']}, predicted {row['hist_pred']}",
                row,
                histories[row["window_id"]],
                row[focus_col],
                annotators,
                plies,
                engine,
            )

    lines += [
        "## What this analysis does not establish",
        "",
        "- **Why** the model made each error. No attribution or input-perturbation test was run.",
        "- A chess assessment of each position. The task spec asks for one per case; a team "
        "member with chess knowledge needs to write and sign it.",
        "- That a human label is correct where the two annotators disagreed.",
        "",
    ]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _cli(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="MindCheck failure analysis generator")
    p.add_argument("--results_dir", default="experiments/")
    p.add_argument("--pgn", default="data/raw/lichess_elite_subset.pgn")
    p.add_argument("--out", default="docs/failure_analysis.md")
    p.add_argument(
        "--annotations",
        nargs="*",
        default=[
            "data/annotations/raw_annotations_member1.csv",
            "data/annotations/raw_annotations_member2.csv",
        ],
    )
    args = p.parse_args(argv)
    build_report(args.results_dir, args.pgn, args.out, args.annotations)


if __name__ == "__main__":
    _cli()
