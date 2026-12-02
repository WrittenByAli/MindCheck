"""Tests for Task 2.7 evaluation pipeline components.

Covers:
  - compute_metrics: accuracy, macro-F1, per-class P/R/F1 on synthetic data
  - plot_confusion_matrix: file creation and shape
  - cluster_bootstrap_f1: CI ordering, reproducibility, single-game edge case
  - BenchmarkRunner: record shape, column presence, label validity
  - generate_all_metrics: end-to-end CSV → JSON + plots
  - run_bootstrap: end-to-end CSV → JSON

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.bootstrap import cluster_bootstrap_f1, run_bootstrap  # noqa: E402
from src.models.metrics import (  # noqa: E402
    compute_metrics,
    generate_all_metrics,
    plot_confusion_matrix,
)
from src.tracking.fusion import PLAN_LABELS  # noqa: E402

# ── Helpers ───────────────────────────────────────────────────────────────────


def _perfect_labels(n: int = 30) -> tuple[List[str], List[str]]:
    """Return y_true == y_pred cycling through all 6 classes."""
    labels = [PLAN_LABELS[i % len(PLAN_LABELS)] for i in range(n)]
    return labels, labels[:]


def _random_labels(n: int = 60, seed: int = 0) -> tuple[List[str], List[str]]:
    rng = np.random.default_rng(seed)
    y_true = [PLAN_LABELS[i] for i in rng.integers(0, 6, n)]
    y_pred = [PLAN_LABELS[i] for i in rng.integers(0, 6, n)]
    return y_true, y_pred


def _all_one_class(n: int = 20) -> tuple[List[str], List[str]]:
    """All predictions are NO_PLAN."""
    y_true = [PLAN_LABELS[i % len(PLAN_LABELS)] for i in range(n)]
    y_pred = ["NO_PLAN"] * n
    return y_true, y_pred


def _make_results_csv(tmp_dir: Path, n: int = 60, seed: int = 42) -> Path:
    """Write a minimal evaluation_results.csv with 4 system prediction columns."""
    rng = np.random.default_rng(seed)
    game_pool = [f"game_{i}" for i in range(10)]
    path = tmp_dir / "evaluation_results.csv"

    rows = []
    for i in range(n):
        game_id = game_pool[i % len(game_pool)]
        true_lbl = PLAN_LABELS[rng.integers(0, 6)]
        rows.append(
            {
                "window_id": f"win_{i}",
                "game_id": game_id,
                "ply_index": str(i * 2),
                "turn": "white" if i % 2 == 0 else "black",
                "fen_current": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "true_label": true_lbl,
                "hist_pred": PLAN_LABELS[rng.integers(0, 6)],
                "single_pred": PLAN_LABELS[rng.integers(0, 6)],
                "rule_pred": PLAN_LABELS[rng.integers(0, 6)],
                "hybrid_pred": PLAN_LABELS[rng.integers(0, 6)],
            }
        )

    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return path


# ── compute_metrics ───────────────────────────────────────────────────────────


class TestComputeMetrics(unittest.TestCase):

    def test_perfect_accuracy_and_f1(self):
        y_true, y_pred = _perfect_labels()
        m = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["accuracy"], 1.0, places=4)
        self.assertAlmostEqual(m["macro_f1"], 1.0, places=4)

    def test_returns_required_keys(self):
        y_true, y_pred = _random_labels()
        m = compute_metrics(y_true, y_pred)
        for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "per_class"):
            self.assertIn(key, m)

    def test_per_class_has_all_plan_labels(self):
        y_true, y_pred = _random_labels()
        m = compute_metrics(y_true, y_pred)
        for label in PLAN_LABELS:
            self.assertIn(label, m["per_class"])

    def test_per_class_entry_has_p_r_f1_support(self):
        y_true, y_pred = _random_labels()
        m = compute_metrics(y_true, y_pred)
        entry = m["per_class"][PLAN_LABELS[0]]
        for key in ("precision", "recall", "f1", "support"):
            self.assertIn(key, entry)

    def test_accuracy_in_unit_interval(self):
        y_true, y_pred = _random_labels()
        m = compute_metrics(y_true, y_pred)
        self.assertGreaterEqual(m["accuracy"], 0.0)
        self.assertLessEqual(m["accuracy"], 1.0)

    def test_macro_f1_in_unit_interval(self):
        y_true, y_pred = _random_labels()
        m = compute_metrics(y_true, y_pred)
        self.assertGreaterEqual(m["macro_f1"], 0.0)
        self.assertLessEqual(m["macro_f1"], 1.0)

    def test_all_no_plan_low_f1(self):
        y_true, y_pred = _all_one_class()
        m = compute_metrics(y_true, y_pred)
        # Macro-F1 must be much less than 1 when only one class is ever predicted
        self.assertLess(m["macro_f1"], 0.5)

    def test_values_are_rounded_floats(self):
        y_true, y_pred = _random_labels()
        m = compute_metrics(y_true, y_pred)
        for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall"):
            self.assertIsInstance(m[key], float)

    def test_zero_division_safe_unseen_class(self):
        # Give only 2 classes, rest unseen; zero_division should not raise
        y_true = ["K_STORM"] * 10 + ["NO_PLAN"] * 10
        y_pred = ["K_STORM"] * 10 + ["NO_PLAN"] * 10
        m = compute_metrics(y_true, y_pred)
        self.assertIsNotNone(m)

    def test_support_counts_are_non_negative_ints(self):
        y_true, y_pred = _random_labels(60)
        m = compute_metrics(y_true, y_pred)
        for label in PLAN_LABELS:
            s = m["per_class"][label]["support"]
            self.assertIsInstance(s, int)
            self.assertGreaterEqual(s, 0)


# ── plot_confusion_matrix ─────────────────────────────────────────────────────


class TestPlotConfusionMatrix(unittest.TestCase):

    def test_creates_png_file(self):
        y_true, y_pred = _random_labels()
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "plots" / "cm_test.png"
            plot_confusion_matrix(y_true, y_pred, "Test CM", out_path)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)

    def test_creates_parent_dirs(self):
        y_true, y_pred = _random_labels()
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "deep" / "nested" / "cm.png"
            plot_confusion_matrix(y_true, y_pred, "Title", out_path)
            self.assertTrue(out_path.exists())

    def test_does_not_raise_on_unseen_class(self):
        y_true = ["K_STORM"] * 10 + ["NO_PLAN"] * 10
        y_pred = ["K_STORM"] * 10 + ["NO_PLAN"] * 10
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "cm.png"
            # Should not raise even when most classes have zero rows
            plot_confusion_matrix(y_true, y_pred, "Sparse", out_path)
            self.assertTrue(out_path.exists())


# ── cluster_bootstrap_f1 ──────────────────────────────────────────────────────


class TestClusterBootstrapF1(unittest.TestCase):

    def _make_arrays(self, n: int = 60, seed: int = 7):
        rng = np.random.default_rng(seed)
        game_ids = np.array([f"g{i % 10}" for i in range(n)])
        y_true = np.array([PLAN_LABELS[i] for i in rng.integers(0, 6, n)])
        y_pred = np.array([PLAN_LABELS[i] for i in rng.integers(0, 6, n)])
        return game_ids, y_true, y_pred

    def test_returns_required_keys(self):
        game_ids, y_true, y_pred = self._make_arrays()
        result = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=100)
        for key in ("mean", "ci_lower", "ci_upper", "std", "n_windows", "n_games"):
            self.assertIn(key, result)

    def test_ci_ordering(self):
        game_ids, y_true, y_pred = self._make_arrays()
        result = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=200)
        self.assertLessEqual(result["ci_lower"], result["mean"])
        self.assertLessEqual(result["mean"], result["ci_upper"])

    def test_reproducible_with_same_seed(self):
        game_ids, y_true, y_pred = self._make_arrays()
        r1 = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=100, seed=42)
        r2 = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=100, seed=42)
        self.assertEqual(r1["mean"], r2["mean"])
        self.assertEqual(r1["ci_lower"], r2["ci_lower"])

    def test_different_seed_different_result(self):
        game_ids, y_true, y_pred = self._make_arrays()
        r1 = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=200, seed=1)
        r2 = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=200, seed=99)
        # With enough iterations, different seeds should give different CIs
        self.assertNotEqual(r1["ci_lower"], r2["ci_lower"])

    def test_n_windows_matches_input(self):
        game_ids, y_true, y_pred = self._make_arrays(n=48)
        result = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=50)
        self.assertEqual(result["n_windows"], 48)

    def test_n_games_matches_unique_games(self):
        game_ids, y_true, y_pred = self._make_arrays(n=60)
        result = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=50)
        self.assertEqual(result["n_games"], 10)

    def test_perfect_preds_high_mean(self):
        game_ids = np.array([f"g{i % 5}" for i in range(30)])
        y_true = np.array([PLAN_LABELS[i % 6] for i in range(30)])
        y_pred = y_true.copy()
        result = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=100)
        self.assertGreater(result["mean"], 0.9)

    def test_single_game_edge_case(self):
        game_ids = np.array(["only_game"] * 20)
        y_true = np.array([PLAN_LABELS[i % 6] for i in range(20)])
        y_pred = np.array([PLAN_LABELS[(i + 1) % 6] for i in range(20)])
        # Should not raise; all bootstrap samples land on the same game
        result = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=50)
        self.assertIn("mean", result)

    def test_values_are_floats_in_unit_interval(self):
        game_ids, y_true, y_pred = self._make_arrays()
        result = cluster_bootstrap_f1(game_ids, y_true, y_pred, n_bootstrap=100)
        for key in ("mean", "ci_lower", "ci_upper"):
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)


# ── run_bootstrap (end-to-end) ────────────────────────────────────────────────


class TestRunBootstrap(unittest.TestCase):

    def test_creates_json_file(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            run_bootstrap(csv_path, td_path, n_bootstrap=50, seed=0)
            json_path = td_path / "bootstrap_confidence_intervals.json"
            self.assertTrue(json_path.exists())

    def test_json_has_all_four_systems(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            result = run_bootstrap(csv_path, td_path, n_bootstrap=50, seed=0)
            for key in ("history_resnet", "single_board", "rule_baseline", "hybrid"):
                self.assertIn(key, result)

    def test_json_entries_have_ci_keys(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            result = run_bootstrap(csv_path, td_path, n_bootstrap=50, seed=0)
            for sys_key, ci in result.items():
                for key in ("mean", "ci_lower", "ci_upper"):
                    self.assertIn(key, ci, f"Missing {key} in {sys_key}")

    def test_json_is_valid_and_matches_return(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            returned = run_bootstrap(csv_path, td_path, n_bootstrap=50, seed=0)
            json_path = td_path / "bootstrap_confidence_intervals.json"
            with open(json_path, encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(returned["history_resnet"]["mean"], saved["history_resnet"]["mean"])


# ── generate_all_metrics (end-to-end) ─────────────────────────────────────────


class TestGenerateAllMetrics(unittest.TestCase):

    def test_creates_summary_json(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            generate_all_metrics(csv_path, td_path)
            self.assertTrue((td_path / "metrics_summary.json").exists())

    def test_creates_markdown_report(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            generate_all_metrics(csv_path, td_path)
            self.assertTrue((td_path / "metrics_report.md").exists())

    def test_creates_four_confusion_matrix_plots(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            generate_all_metrics(csv_path, td_path)
            plots_dir = td_path / "plots"
            for key in ("history_resnet", "single_board", "rule_baseline", "hybrid"):
                png = plots_dir / f"confusion_matrix_{key}.png"
                self.assertTrue(png.exists(), f"Missing plot: {png}")

    def test_returns_dict_with_four_systems(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            result = generate_all_metrics(csv_path, td_path)
            for key in ("history_resnet", "single_board", "rule_baseline", "hybrid"):
                self.assertIn(key, result)

    def test_json_summary_has_macro_f1(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            result = generate_all_metrics(csv_path, td_path)
            for sys_key, m in result.items():
                self.assertIn("macro_f1", m, f"Missing macro_f1 in {sys_key}")
                self.assertGreaterEqual(m["macro_f1"], 0.0)
                self.assertLessEqual(m["macro_f1"], 1.0)

    def test_markdown_report_contains_system_names(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            generate_all_metrics(csv_path, td_path)
            md_text = (td_path / "metrics_report.md").read_text(encoding="utf-8")
            self.assertIn("History ResNet", md_text)
            self.assertIn("Single-Board", md_text)
            self.assertIn("Hybrid", md_text)


# ── BenchmarkRunner (mocked model) ────────────────────────────────────────────


class TestBenchmarkRunner(unittest.TestCase):

    def _sample_record(self, label: str = "K_STORM", turn: str = "white") -> dict:
        return {
            "window_id": "test_win_1",
            "game_id": "test_game_1",
            "ply_index": "10",
            "turn": turn,
            "fen_current": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "label": label,
        }

    def test_evaluate_record_returns_dict(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        row = runner.evaluate_record(self._sample_record())
        self.assertIsInstance(row, dict)

    def test_evaluate_record_has_true_label(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        row = runner.evaluate_record(self._sample_record("Q_EXP"))
        self.assertEqual(row["true_label"], "Q_EXP")

    def test_evaluate_record_has_all_pred_columns(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        row = runner.evaluate_record(self._sample_record())
        for col in ("hist_pred", "single_pred", "rule_pred", "hybrid_pred"):
            self.assertIn(col, row)

    def test_evaluate_record_pred_labels_are_valid(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        row = runner.evaluate_record(self._sample_record())
        for col in ("hist_pred", "single_pred", "rule_pred", "hybrid_pred"):
            self.assertIn(row[col], PLAN_LABELS, f"{col} returned invalid label: {row[col]}")

    def test_evaluate_record_has_per_class_probs(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        row = runner.evaluate_record(self._sample_record())
        for label in PLAN_LABELS:
            safe = label.lower()
            self.assertIn(f"hist_p_{safe}", row)
            self.assertIn(f"single_p_{safe}", row)

    def test_evaluate_record_probs_sum_to_one(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        row = runner.evaluate_record(self._sample_record())
        hist_total = sum(row[f"hist_p_{lbl.lower()}"] for lbl in PLAN_LABELS)
        # hist_pred with no model is uniform (1/6 each), sum ≈ 1.0
        self.assertAlmostEqual(hist_total, 1.0, places=3)

    def test_evaluate_record_black_turn(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        row = runner.evaluate_record(self._sample_record(turn="black"))
        self.assertIn(row["hist_pred"], PLAN_LABELS)

    def test_run_saves_csv_to_output_dir(self):
        from src.models.evaluate import BenchmarkRunner

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            # Rename to test_ground_truth.csv to simulate input format
            gt_path = td_path / "test_ground_truth.csv"
            # Read the csv we made and rewrite with "label" column
            import pandas as pd

            df = pd.read_csv(csv_path)
            df = df.rename(columns={"true_label": "label"})
            df.to_csv(gt_path, index=False)

            out_dir = td_path / "out"
            runner = BenchmarkRunner(checkpoint_path=None)
            out_path = runner.run(gt_path, out_dir)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)

    def test_run_output_has_correct_columns(self):
        import pandas as pd

        from src.models.evaluate import BenchmarkRunner

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            csv_path = _make_results_csv(td_path)
            gt_path = td_path / "test_ground_truth.csv"
            df = pd.read_csv(csv_path)
            df = df.rename(columns={"true_label": "label"})
            df.to_csv(gt_path, index=False)

            out_dir = td_path / "out"
            runner = BenchmarkRunner(checkpoint_path=None)
            out_path = runner.run(gt_path, out_dir)
            result_df = pd.read_csv(out_path)
            for col in (
                "window_id",
                "game_id",
                "true_label",
                "hist_pred",
                "single_pred",
                "rule_pred",
                "hybrid_pred",
            ):
                self.assertIn(col, result_df.columns, f"Missing column: {col}")

    def test_model_unavailable_flag_set_without_checkpoint(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path=None)
        self.assertFalse(runner.model_available)

    def test_invalid_checkpoint_path_handled_gracefully(self):
        from src.models.evaluate import BenchmarkRunner

        runner = BenchmarkRunner(checkpoint_path="/nonexistent/path/model.pt")
        self.assertFalse(runner.model_available)


if __name__ == "__main__":
    unittest.main()
