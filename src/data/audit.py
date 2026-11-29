"""Dataset audit — generates dataset_summary.json and class distribution plot.

Reads meta JSON files from every processed split directory and optionally
samples a subset of records CSV to report rating / ply statistics.

Usage::

    python -m src.data.audit

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

PROCESSED_DIR = _ROOT / "data" / "processed"
OUTPUT_JSON   = PROCESSED_DIR / "dataset_summary.json"
PLOTS_DIR     = _ROOT / "experiments" / "plots"

LABEL_ORDER = ["K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", "NO_PLAN"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_meta(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _collect_split(split_dir: Path) -> Dict[str, Any]:
    """Aggregate train/val/test meta dicts found under split_dir."""
    result: Dict[str, Any] = {}
    for name in ("train", "val", "test"):
        for candidate in (
            split_dir / f"meta_{name}.json",
            split_dir / "meta.json",
        ):
            if candidate.is_file():
                meta = _load_meta(candidate)
                if meta.get("split", name) == name or candidate.name == f"meta_{name}.json":
                    result[name] = meta
                    break
    return result


def _sum_class_counts(metas: list[Dict]) -> Dict[str, int]:
    totals: Dict[str, int] = {}
    for meta in metas:
        for label, cnt in meta.get("class_counts", {}).items():
            totals[label] = totals.get(label, 0) + cnt
    return totals


def _rating_ply_stats(records_csv: Path, max_rows: int = 50_000) -> Dict[str, Any]:
    """Sample records CSV for rating and ply statistics."""
    try:
        import csv
        import statistics

        ratings: list[float] = []
        plies:   list[int]   = []
        results: Dict[str, int] = {}
        with records_csv.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for i, row in enumerate(reader):
                if i >= max_rows:
                    break
                for key in ("white_elo", "WhiteElo", "black_elo", "BlackElo"):
                    val = row.get(key, "")
                    try:
                        ratings.append(float(val))
                    except (TypeError, ValueError):
                        pass
                for key in ("ply_index", "ply"):
                    val = row.get(key, "")
                    try:
                        plies.append(int(val))
                    except (TypeError, ValueError):
                        pass
                res = row.get("result", row.get("Result", ""))
                if res:
                    results[res] = results.get(res, 0) + 1
        return {
            "mean_elo":    round(statistics.mean(ratings), 1) if ratings else None,
            "median_elo":  round(statistics.median(ratings), 1) if ratings else None,
            "mean_ply":    round(statistics.mean(plies), 1) if plies else None,
            "median_ply":  round(statistics.median(plies), 1) if plies else None,
            "result_counts_sample": results,
            "sample_rows": min(i + 1, max_rows),
        }
    except Exception as exc:
        return {"error": str(exc)}


# ── Programmatic API (used by tests) ─────────────────────────────────────────

def compute_summary(records: list) -> Dict[str, Any]:
    """Build a summary dict from a list of ``LabeledPositionRecord`` objects.

    Parameters
    ----------
    records:
        Annotated / split records produced by the pipeline.  Each record must
        have ``game_id``, ``split``, ``label_class``, ``white_elo``,
        ``black_elo``, and ``result`` attributes.

    Returns
    -------
    dict with keys: total_games, total_windows, splits, game_overlap,
    mean_white_elo, mean_black_elo, result_breakdown, overall_class_counts.
    """
    from collections import defaultdict, Counter

    game_ids:        set  = set()
    split_games:     Dict[str, set]  = defaultdict(set)
    split_windows:   Dict[str, int]  = defaultdict(int)
    split_classes:   Dict[str, Counter] = defaultdict(Counter)
    white_elos:      list = []
    black_elos:      list = []
    results:         Counter = Counter()
    overall_classes: Counter = Counter()

    for rec in records:
        game_ids.add(rec.game_id)
        sp = rec.split
        split_games[sp].add(rec.game_id)
        split_windows[sp] += 1
        split_classes[sp][rec.label_class] += 1
        overall_classes[rec.label_class] += 1
        if rec.white_elo is not None:
            white_elos.append(rec.white_elo)
        if rec.black_elo is not None:
            black_elos.append(rec.black_elo)
        results[rec.result] += 1

    # Check game-level disjointness
    seen: set = set()
    disjoint = True
    for sp in ("train", "val", "test"):
        overlap = seen & split_games[sp]
        if overlap:
            disjoint = False
            break
        seen |= split_games[sp]

    splits_out: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        splits_out[sp] = {
            "games":   len(split_games[sp]),
            "windows": split_windows[sp],
            "class_counts": dict(split_classes[sp]),
        }

    return {
        "total_games":          len(game_ids),
        "total_windows":        len(records),
        "splits":               splits_out,
        "game_overlap":         {"disjoint": disjoint},
        "mean_white_elo":       round(sum(white_elos) / len(white_elos), 1) if white_elos else None,
        "mean_black_elo":       round(sum(black_elos) / len(black_elos), 1) if black_elos else None,
        "result_breakdown":     dict(results),
        "overall_class_counts": dict(overall_classes),
    }


def write_summary(records: list, path: "str | Path") -> None:
    """Compute summary from ``records`` and write it as JSON to ``path``."""
    import json
    summary = compute_summary(records)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


# ── Main audit ────────────────────────────────────────────────────────────────

def build_summary() -> Dict[str, Any]:
    summary: Dict[str, Any] = {"splits": {}, "annotation_benchmark": {}}

    # Discover all split directories (each has at least one meta*.json)
    split_dirs = sorted(
        d for d in PROCESSED_DIR.iterdir()
        if d.is_dir() and any(d.glob("meta*.json"))
    )

    total_train = total_val = total_test = 0

    for split_dir in split_dirs:
        metas = _collect_split(split_dir)
        entry: Dict[str, Any] = {"path": str(split_dir.relative_to(_ROOT))}

        for name, meta in metas.items():
            windows = meta.get("windows", 0)
            games   = meta.get("games_written", meta.get("games_expected", 0))
            counts  = meta.get("class_counts", {})
            entry[name] = {
                "windows": windows,
                "games":   games,
                "class_counts": {k: counts.get(k, 0) for k in LABEL_ORDER},
            }
            if name == "train":
                total_train += windows
            elif name == "val":
                total_val += windows
            elif name == "test":
                total_test += windows

        # Rating/ply stats from train records if present
        train_csv = split_dir / "train_records.csv"
        if train_csv.is_file():
            entry["train_stats"] = _rating_ply_stats(train_csv)

        summary["splits"][split_dir.name] = entry

    summary["totals"] = {
        "train_windows": total_train,
        "val_windows":   total_val,
        "test_windows":  total_test,
        "all_windows":   total_train + total_val + total_test,
    }

    # Annotation benchmark summary
    ann_dir = _ROOT / "data" / "annotations"
    gt_path = ann_dir / "test_ground_truth.csv"
    if gt_path.is_file():
        try:
            import csv
            from collections import Counter
            with gt_path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            counts = Counter(r["label"] for r in rows)
            summary["annotation_benchmark"] = {
                "n_windows": len(rows),
                "label_distribution": {k: counts.get(k, 0) for k in LABEL_ORDER},
            }
        except Exception as exc:
            summary["annotation_benchmark"] = {"error": str(exc)}

    # Inter-rater reliability
    irr_path = _ROOT / "experiments" / "inter_rater_reliability.json"
    if irr_path.is_file():
        with irr_path.open(encoding="utf-8") as fh:
            summary["inter_rater_reliability"] = json.load(fh)

    return summary


def plot_distributions(summary: Dict[str, Any]) -> None:
    """Generate class distribution bar chart for each split."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available — skipping plots.")
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Collect per-split-name aggregate class counts across all split directories
    agg: Dict[str, Dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    for entry in summary["splits"].values():
        for split_name in ("train", "val", "test"):
            if split_name not in entry:
                continue
            counts = entry[split_name].get("class_counts", {})
            for label, cnt in counts.items():
                agg[split_name][label] = agg[split_name].get(label, 0) + cnt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    colors = ["#e74c3c", "#9b59b6", "#2ecc71", "#3498db", "#e67e22", "#95a5a6"]

    for ax, split_name in zip(axes, ["train", "val", "test"]):
        counts = agg[split_name]
        values = [counts.get(lbl, 0) for lbl in LABEL_ORDER]
        bars = ax.bar(LABEL_ORDER, values, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_title(f"{split_name.capitalize()} split", fontsize=13, fontweight="bold")
        ax.set_ylabel("Window count")
        ax.set_xticks(range(len(LABEL_ORDER)))
        ax.set_xticklabels(LABEL_ORDER, rotation=30, ha="right", fontsize=9)
        total = sum(values)
        for bar, val in zip(bars, values):
            pct = val / total * 100 if total else 0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.005,
                f"{pct:.1f}%",
                ha="center", va="bottom", fontsize=7.5,
            )

    fig.suptitle("MindCheck — Class Distribution by Split", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS_DIR / "dataset_class_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot → {out}")


def main() -> None:
    print("Building dataset summary…")
    summary = build_summary()

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Wrote {OUTPUT_JSON}")

    # Quick totals
    t = summary["totals"]
    print(
        f"  train={t['train_windows']:,}  val={t['val_windows']:,}  "
        f"test={t['test_windows']:,}  total={t['all_windows']:,}"
    )
    if "inter_rater_reliability" in summary:
        irr = summary["inter_rater_reliability"]
        print(
            f"  Inter-rater κ={irr['cohen_kappa']}  "
            f"agreement={irr['observed_agreement']}  "
            f"substantial={irr['substantial_agreement']}"
        )

    plot_distributions(summary)


if __name__ == "__main__":
    main()
