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

import chess
import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.tensor_encoder import ChessTensorEncoder  # noqa: E402
from src.models.bootstrap import (  # noqa: E402
    cluster_bootstrap_f1,
    paired_bootstrap_difference,
    run_bootstrap,
)
from src.models.evaluate import BenchmarkRunner, load_histories  # noqa: E402
from src.models.failure_report import build_report, select_cases  # noqa: E402
from src.models.inference import DeployableModel, save_deployable  # noqa: E402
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
            self.assertIn("History CNN", md_text)
            self.assertIn("Current-Position", md_text)
            self.assertIn("Hybrid", md_text)


# ── Real-history fixtures ────────────────────────────────────────────────────

_MOVES = (
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 " "Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7 c4 c6 Nc3 Bb7"
).split()


def _boards_after(n_plies: int) -> chess.Board:
    board = chess.Board()
    for san in _MOVES[:n_plies]:
        board.push_san(san)
    return board


def _record(ply: int, label: str = "NO_PLAN", window_id: str = "") -> dict:
    board = _boards_after(ply)
    return {
        "window_id": window_id or f"w{ply}",
        "game_id": "Alpha_Beta_2025.11.01_1",
        "ply_index": str(ply),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "fen_current": board.fen(),
        "label": label,
    }


def _write_pgn(directory: Path) -> Path:
    text = " ".join((f"{i // 2 + 1}. " if i % 2 == 0 else "") + san for i, san in enumerate(_MOVES))
    path = directory / "games.pgn"
    path.write_text(
        '[White "Alpha"]\n[Black "Beta"]\n[Date "2025.11.01"]\n[Round "1"]\n\n' + text + " *\n",
        encoding="utf-8",
    )
    return path


def _write_checkpoint(directory: Path, name: str, keep: int) -> Path:
    """A tiny untrained deployable model, for exercising the plumbing only."""
    torch.manual_seed(keep)
    model = DeployableModel(keep=keep, channels=4, num_blocks=1)
    return save_deployable(model, directory / name)


def _write_rows(path: Path, rows: List[dict]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


class _TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.pgn = _write_pgn(self.dir)
        self.history_ckpt = _write_checkpoint(self.dir, "history.pt", keep=56)
        self.baseline_ckpt = _write_checkpoint(self.dir, "baseline.pt", keep=14)

    def tearDown(self):
        self._tmp.cleanup()


# ── History reconstruction ───────────────────────────────────────────────────


class TestLoadHistories(_TempDirCase):
    def test_boards_are_the_real_consecutive_positions(self):
        history = load_histories(self.pgn, [_record(20)])["w20"]
        self.assertEqual(
            [b.fen() for b in history.boards], [_boards_after(p).fen() for p in range(13, 21)]
        )

    def test_moves_are_the_eight_before_the_position(self):
        history = load_histories(self.pgn, [_record(20)])["w20"]
        self.assertEqual(history.moves_san, _MOVES[12:20])

    def test_early_position_has_shorter_history_without_padding(self):
        history = load_histories(self.pgn, [_record(3)])["w3"]
        self.assertEqual(len(history.boards), 4)  # start position plus three moves
        self.assertEqual(history.moves_san, _MOVES[:3])

    def test_unknown_position_raises_instead_of_padding(self):
        record = _record(20)
        record["fen_current"] = chess.Board().fen()
        with self.assertRaisesRegex(ValueError, "not found"):
            load_histories(self.pgn, [record])

    def test_two_ids_for_one_position_both_resolve(self):
        records = [_record(20, window_id="a"), _record(20, window_id="b")]
        self.assertEqual(set(load_histories(self.pgn, records)), {"a", "b"})


# ── BenchmarkRunner ──────────────────────────────────────────────────────────


class TestBenchmarkRunner(_TempDirCase):
    def _runner(self) -> BenchmarkRunner:
        return BenchmarkRunner(self.history_ckpt, self.baseline_ckpt)

    def _captured_input(self, ply: int) -> np.ndarray:
        runner = self._runner()
        seen = []
        handle = runner.history_model.register_forward_pre_hook(
            lambda _module, args: seen.append(args[0].clone())
        )
        history = load_histories(self.pgn, [_record(ply)])[f"w{ply}"]
        runner.evaluate_record(_record(ply), history)
        handle.remove()
        return seen[0][0].numpy()

    def test_model_receives_the_real_history_white_to_move(self):
        expected, _ = ChessTensorEncoder().encode_window(
            [_boards_after(p) for p in range(13, 21)], attacker=chess.WHITE
        )
        np.testing.assert_array_equal(self._captured_input(20), expected)

    def test_attacker_is_the_side_to_move_when_black(self):
        expected, _ = ChessTensorEncoder().encode_window(
            [_boards_after(p) for p in range(12, 20)], attacker=chess.BLACK
        )
        np.testing.assert_array_equal(self._captured_input(19), expected)

    def test_row_has_valid_predictions_and_real_moves(self):
        history = load_histories(self.pgn, [_record(20, "Q_EXP")])["w20"]
        row = self._runner().evaluate_record(_record(20, "Q_EXP"), history)
        self.assertEqual(row["true_label"], "Q_EXP")
        self.assertEqual(row["history_moves_san"], " ".join(_MOVES[12:20]))
        for col in ("hist_pred", "single_pred", "rule_pred", "hybrid_pred"):
            self.assertIn(row[col], PLAN_LABELS)
        for prefix in ("hist_p_", "single_p_", "hybrid_p_"):
            total = sum(row[prefix + lbl.lower()] for lbl in PLAN_LABELS)
            self.assertAlmostEqual(total, 1.0, places=2)

    def test_turn_mismatch_raises(self):
        record = _record(20)
        history = load_histories(self.pgn, [record])["w20"]
        record["turn"] = "black"
        with self.assertRaisesRegex(ValueError, "turn mismatch"):
            self._runner().evaluate_record(record, history)

    def test_missing_checkpoint_raises(self):
        with self.assertRaises(FileNotFoundError):
            BenchmarkRunner(self.dir / "nope.pt", self.baseline_ckpt)

    def test_multi_ply_baseline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 ply"):
            BenchmarkRunner(self.history_ckpt, self.history_ckpt)

    def test_one_ply_history_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "more than 1 ply"):
            BenchmarkRunner(self.baseline_ckpt, self.baseline_ckpt)

    def test_run_applies_exclusions_and_records_them(self):
        test_csv = _write_rows(self.dir / "gt.csv", [_record(18), _record(19), _record(20)])
        excluded = _write_rows(self.dir / "ex.csv", [{"window_id": "w19", "reason": "leak"}])
        out = self._runner().run(test_csv, self.pgn, self.dir / "out", excluded)
        with open(out, newline="", encoding="utf-8") as fh:
            self.assertEqual([r["window_id"] for r in csv.DictReader(fh)], ["w18", "w20"])
        meta = json.loads((out.parent / "evaluation_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["n_excluded"], meta["n_evaluated"]), (1, 2))
        self.assertEqual(meta["history_model"]["plies"], 4)

    def test_run_fails_loudly_on_a_bad_record(self):
        bad = _record(20)
        bad["turn"] = "black"
        test_csv = _write_rows(self.dir / "gt.csv", [_record(18), bad])
        with self.assertRaises(ValueError):
            self._runner().run(test_csv, self.pgn, self.dir / "out")
        self.assertFalse((self.dir / "out" / "evaluation_results.csv").exists())


# ── Paired bootstrap ─────────────────────────────────────────────────────────


class TestPairedBootstrap(unittest.TestCase):
    def setUp(self):
        self.games = np.array([f"g{i % 10}" for i in range(120)])
        self.truth = np.array([PLAN_LABELS[i % 6] for i in range(120)])
        self.wrong = np.roll(self.truth, 1)

    def test_identical_systems_have_zero_difference(self):
        d = paired_bootstrap_difference(
            self.games, self.truth, self.wrong, self.wrong, n_bootstrap=50
        )
        self.assertEqual((d["point_difference"], d["ci_lower"], d["ci_upper"]), (0.0, 0.0, 0.0))

    def test_better_system_has_positive_interval(self):
        d = paired_bootstrap_difference(
            self.games, self.truth, self.truth, self.wrong, n_bootstrap=50
        )
        self.assertEqual(d["point_difference"], 1.0)
        self.assertGreater(d["ci_lower"], 0.9)

    def test_point_estimate_is_the_full_data_score(self):
        ci = cluster_bootstrap_f1(self.games, self.truth, self.truth, n_bootstrap=50)
        self.assertEqual(ci["point_estimate"], 1.0)


# ── Failure report ───────────────────────────────────────────────────────────


def _result_row(window_id: str, truth: str, pred: str, confidence: float) -> dict:
    row = {"window_id": window_id, "true_label": truth, "hist_pred": pred}
    for label in PLAN_LABELS:
        row[f"hist_p_{label.lower()}"] = confidence if label == pred else (1 - confidence) / 5
    return row


class TestSelectCases(unittest.TestCase):
    def test_definitions_and_confidence_order(self):
        results = pd.DataFrame(
            [
                _result_row("fp_low", "NO_PLAN", "Q_EXP", 0.5),
                _result_row("fp_high", "NO_PLAN", "K_STORM", 0.9),
                _result_row("fn", "OUTPOST", "NO_PLAN", 0.8),
                _result_row("wrong_plan", "OUTPOST", "Q_EXP", 0.99),
                _result_row("correct", "NO_PLAN", "NO_PLAN", 0.99),
            ]
        )
        false_pos, false_neg = select_cases(results)
        self.assertEqual(list(false_pos["window_id"]), ["fp_high", "fp_low"])
        self.assertEqual(list(false_neg["window_id"]), ["fn"])


class TestBuildReport(_TempDirCase):
    def test_end_to_end_report_uses_real_history(self):
        records = [_record(p, label) for p, label in ((18, "NO_PLAN"), (20, "OUTPOST"))]
        test_csv = _write_rows(self.dir / "gt.csv", records)
        out_dir = self.dir / "out"
        results = BenchmarkRunner(self.history_ckpt, self.baseline_ckpt).run(
            test_csv, self.pgn, out_dir
        )
        generate_all_metrics(results, out_dir)
        run_bootstrap(results, out_dir, n_bootstrap=20)
        report = build_report(out_dir, self.pgn, self.dir / "report.md")
        text = report.read_text(encoding="utf-8")
        self.assertIn("History CNN: `history.pt`, 4 plies", text)
        self.assertIn("What this analysis does not establish", text)
        frame = pd.read_csv(results)
        false_pos, false_neg = select_cases(frame)
        for window_id in [*false_pos["window_id"], *false_neg["window_id"]]:
            self.assertIn(f"`{window_id}`", text)


if __name__ == "__main__":
    unittest.main()
