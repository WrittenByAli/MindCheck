"""Classification metrics and confusion matrix generator (Task 2.7, Subtask 2.7.2).

Reads ``experiments/evaluation_results.csv`` produced by :mod:`src.models.evaluate`
and writes:

  * ``experiments/metrics_summary.json``  — accuracy, macro-F1, per-class P/R/F1
  * ``experiments/plots/confusion_matrix_{system}.png``  — normalised heatmaps for
    the four evaluated systems.

CLI usage:
    python -m src.models.metrics \\
        --results  experiments/evaluation_results.csv \\
        --output_dir experiments/

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.tracking.fusion import PLAN_LABELS  # noqa: E402

__all__ = [
    "compute_metrics",
    "plot_confusion_matrix",
    "generate_all_metrics",
]

logger = logging.getLogger(__name__)

# System column names in evaluation_results.csv
_SYSTEMS: Dict[str, str] = {
    "history_resnet": "hist_pred",
    "single_board": "single_pred",
    "rule_baseline": "rule_pred",
    "hybrid": "hybrid_pred",
}

_SYSTEM_DISPLAY: Dict[str, str] = {
    "history_resnet": "MindCheck History CNN",
    "single_board": "Current-Position CNN Baseline (1-ply)",
    "rule_baseline": "Rule-Only Symbolic Detector",
    "hybrid": "Neural-Rule Hybrid (α=0.70)",
}


def _load_run_metadata(results_csv: Path) -> Dict:
    """``evaluation_metadata.json`` written next to the results, if present."""
    path = results_csv.parent / "evaluation_metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ── Metric calculations ───────────────────────────────────────────────────────


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str] = PLAN_LABELS,
) -> Dict:
    """Compute accuracy, macro-F1, and per-class precision/recall/F1.

    Args:
        y_true:  Ground-truth labels.
        y_pred:  Predicted labels.
        labels:  Ordered label list (default: ``PLAN_LABELS``).

    Returns:
        Dict with keys ``accuracy``, ``macro_f1``, ``macro_precision``,
        ``macro_recall``, and ``per_class`` (dict keyed by label).
    """
    # Align to canonical label set for reproducibility
    all_labels = labels

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)
    macro_p = precision_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0)

    report = classification_report(
        y_true,
        y_pred,
        labels=all_labels,
        output_dict=True,
        zero_division=0,
    )

    per_class: Dict[str, Dict[str, float]] = {}
    for label in all_labels:
        entry = report.get(label, {})
        per_class[label] = {
            "precision": round(float(entry.get("precision", 0.0)), 4),
            "recall": round(float(entry.get("recall", 0.0)), 4),
            "f1": round(float(entry.get("f1-score", 0.0)), 4),
            "support": int(entry.get("support", 0)),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "per_class": per_class,
    }


# ── Confusion matrix plot ─────────────────────────────────────────────────────


def plot_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    title: str,
    out_path: Path,
    labels: List[str] = PLAN_LABELS,
) -> None:
    """Generate and save a normalised confusion matrix heatmap.

    Args:
        y_true:    Ground-truth labels.
        y_pred:    Predicted labels.
        title:     Figure title (shown above heatmap).
        out_path:  Where to save the PNG.
        labels:    Label order for rows/columns.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid div-by-zero for unseen classes
    cm_norm /= row_sums

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=[lbl.replace("_", "\n") for lbl in labels],
        yticklabels=[lbl.replace("_", "\n") for lbl in labels],
        ax=ax,
        linewidths=0.5,
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix → %s", out_path)


# ── Markdown classification report table ──────────────────────────────────────


def _metrics_to_markdown(metrics: Dict, system_name: str) -> str:
    lines = [
        f"### {system_name}",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Accuracy       | {metrics['accuracy']:.4f} |",
        f"| Macro F1       | {metrics['macro_f1']:.4f} |",
        f"| Macro Precision | {metrics['macro_precision']:.4f} |",
        f"| Macro Recall   | {metrics['macro_recall']:.4f} |",
        "",
        "| Class | P | R | F1 | Support |",
        "|-------|---|---|----|---------|",
    ]
    for label, v in metrics["per_class"].items():
        lines.append(
            f"| {label} | {v['precision']:.3f} | {v['recall']:.3f} "
            f"| {v['f1']:.3f} | {v['support']} |"
        )
    lines.append("")
    return "\n".join(lines)


# ── Main entry point ──────────────────────────────────────────────────────────


def generate_all_metrics(
    results_csv: str | Path,
    output_dir: str | Path,
) -> Dict:
    """Compute metrics and generate plots for all four systems.

    Args:
        results_csv:  Path to ``evaluation_results.csv``.
        output_dir:   Root output directory; plots go into ``output_dir/plots/``.

    Returns:
        Dict mapping system key → metrics dict.
    """
    results_csv = Path(results_csv)
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_csv)
    y_true = df["true_label"].tolist()
    all_metrics: Dict[str, Dict] = {}

    run_info = _load_run_metadata(results_csv)
    names = dict(_SYSTEM_DISPLAY)
    if run_info:
        names["history_resnet"] += f" ({run_info['history_model']['plies']}-ply)"

    for sys_key, pred_col in _SYSTEMS.items():
        if pred_col not in df.columns:
            logger.warning("Column %s not found in results CSV — skipping.", pred_col)
            continue

        y_pred = df[pred_col].tolist()
        display_name = names[sys_key]
        m = compute_metrics(y_true, y_pred)
        all_metrics[sys_key] = m

        logger.info("[%s] accuracy=%.4f  macro_f1=%.4f", display_name, m["accuracy"], m["macro_f1"])

        plot_confusion_matrix(
            y_true,
            y_pred,
            title=f"Confusion Matrix — {display_name}",
            out_path=plots_dir / f"confusion_matrix_{sys_key}.png",
        )

    # Save JSON summary
    summary_path = output_dir / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(all_metrics, fh, indent=2)
    logger.info("Saved metrics summary → %s", summary_path)

    # Save Markdown table
    md_lines = ["# MindCheck Evaluation Metrics\n"]
    md_lines.append(f"Windows scored: {len(df)}, against adjudicated human labels.\n")
    if run_info:
        md_lines.append(
            f"{run_info['n_excluded']} of {run_info['n_records_in_test_csv']} labelled windows "
            "were excluded because of training-data overlap.\n"
        )
    for sys_key, m in all_metrics.items():
        md_lines.append(_metrics_to_markdown(m, names[sys_key]))
    md_path = output_dir / "metrics_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Saved Markdown report → %s", md_path)

    return all_metrics


# ── CLI ───────────────────────────────────────────────────────────────────────


def _cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="MindCheck metric generator")
    p.add_argument("--results", required=True, help="Path to evaluation_results.csv")
    p.add_argument("--output_dir", default="experiments/", help="Output directory")
    args = p.parse_args()
    generate_all_metrics(args.results, args.output_dir)


if __name__ == "__main__":
    _cli()
