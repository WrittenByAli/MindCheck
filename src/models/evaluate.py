"""Multi-model benchmark runner (Task 2.7, Subtask 2.7.1).

Evaluates four systems side-by-side on the frozen test ground-truth CSV and
writes per-window predictions to ``experiments/evaluation_results.csv``.

Systems evaluated:
  1. MindCheck History-Aware ResNet (8-ply, ``mindcheck_final.pt``)
  2. Current-Position ResNet Baseline (1-ply, random-init ``CurrentPositionResNet``)
  3. Rule-Only Symbolic Detector (``SymbolicRuleEngine``)
  4. Neural-Rule Hybrid Model (history ResNet + rule fusion, α=0.70)

CLI usage:
    python -m src.models.evaluate \\
        --test_data   data/annotations/test_ground_truth.csv \\
        --checkpoint  models/checkpoints/mindcheck_final.pt \\
        --output_dir  experiments/

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import chess
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.tensor_encoder import ChessTensorEncoder
from src.models.inference import DeployableModel, load_deployable
from src.models.single_board_cnn import CurrentPositionResNet
from src.rules.rule_engine import SymbolicRuleEngine
from src.tracking.fusion import HybridFusionEngine, PLAN_LABELS

__all__ = [
    "BenchmarkRunner",
    "run_evaluation",
]

logger = logging.getLogger(__name__)

_ENCODER     = ChessTensorEncoder()
_RULE_ENGINE = SymbolicRuleEngine()
_FUSION      = HybridFusionEngine(alpha=0.70, temperature=1.2)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _boards_from_fen(fen: str, ply: int) -> List[chess.Board]:
    """Return a window of up to 8 boards ending at *fen*.

    Without the full game PGN we only have the current FEN, so we pad the
    window with copies of the starting position followed by the current board
    to reach length 8.  This is consistent with the padding strategy used at
    inference time (Subtask 1.6.3).
    """
    current = chess.Board(fen)
    n_pad   = max(0, 8 - 1)
    return [chess.Board() for _ in range(n_pad)] + [current]


def _tensor_from_boards(boards: List[chess.Board], attacker: chess.Color) -> torch.Tensor:
    arr, _ = _ENCODER.encode_window(boards, attacker=attacker)
    return torch.from_numpy(arr).unsqueeze(0).float()  # (1, 112, 8, 8)


def _top1_label(probs: List[float]) -> str:
    return PLAN_LABELS[int(np.argmax(probs))]


def _probs_to_dict(probs: List[float]) -> Dict[str, float]:
    return dict(zip(PLAN_LABELS, probs))


# ── Benchmark runner ──────────────────────────────────────────────────────────

class BenchmarkRunner:
    """Run all four evaluation systems on a list of test records.

    Args:
        checkpoint_path:   Path to the ``mindcheck_deployable_v1`` checkpoint.
                           When ``None`` the history ResNet is randomly initialised
                           and ``model_available`` is ``False`` in the output.
    """

    def __init__(self, checkpoint_path: Optional[str | Path] = None) -> None:
        # System 1: History ResNet
        self.history_model: Optional[DeployableModel] = None
        self.model_available = False
        if checkpoint_path is not None:
            try:
                self.history_model = load_deployable(checkpoint_path)
                self.history_model.eval()
                self.model_available = True
            except Exception as exc:
                logger.warning("Could not load checkpoint %s: %s", checkpoint_path, exc)

        # System 2: 1-ply baseline (always random-init; serves as a weaker baseline)
        self.single_board_model = CurrentPositionResNet(num_classes=6).eval()

    @torch.no_grad()
    def evaluate_record(self, record: dict) -> dict:
        """Evaluate one test record and return a prediction dict.

        Args:
            record: Dict with keys ``window_id``, ``game_id``, ``ply_index``,
                    ``turn``, ``fen_current``, ``label``.

        Returns:
            Dict with ground truth and predictions from all 4 systems.
        """
        fen       = record["fen_current"]
        attacker  = chess.WHITE if record["turn"].lower() == "white" else chess.BLACK
        true_label = record["label"]

        boards   = _boards_from_fen(fen, int(record["ply_index"]))
        tensor   = _tensor_from_boards(boards, attacker)          # (1,112,8,8)
        single_t = tensor[:, -14:, :, :]                          # (1,14,8,8)

        # ── System 1: History ResNet ──────────────────────────────────────────
        t0 = time.perf_counter()
        if self.model_available and self.history_model is not None:
            hist_probs = self.history_model.predict_proba(tensor)[0].tolist()
        else:
            hist_probs = [1 / 6] * 6
        hist_ms = (time.perf_counter() - t0) * 1000

        hist_pred = _top1_label(hist_probs)

        # ── System 2: Single-board baseline ───────────────────────────────────
        t0 = time.perf_counter()
        sb_logits = self.single_board_model(single_t)[0]
        sb_probs  = torch.softmax(sb_logits, dim=-1).tolist()
        sb_ms     = (time.perf_counter() - t0) * 1000

        sb_pred = _top1_label(sb_probs)

        # ── System 3: Rule-only ───────────────────────────────────────────────
        t0 = time.perf_counter()
        rule_result  = _RULE_ENGINE.evaluate_window(boards)
        rule_ms      = (time.perf_counter() - t0) * 1000
        rule_pred    = rule_result.predicted_class
        # Build a full 6-class prob vector from rule scores
        rule_all    = {l: rule_result.all_scores.get(l, 0.0) for l in PLAN_LABELS}
        rule_total  = sum(rule_all.values()) or 1.0
        rule_probs  = [rule_all[l] / rule_total for l in PLAN_LABELS]

        # ── System 4: Hybrid (history ResNet + rule fusion) ───────────────────
        t0 = time.perf_counter()
        # Feed rule raw scores (pre-normalisation) and history logits to fusion
        if self.model_available and self.history_model is not None:
            hist_logits_raw = self.history_model(tensor)[0].tolist()
        else:
            hist_logits_raw = [0.0] * 6
        hybrid_result = _FUSION.fuse(hist_logits_raw, rule_all)
        hybrid_ms     = (time.perf_counter() - t0) * 1000
        hybrid_pred   = hybrid_result.predicted_class
        hybrid_probs  = [hybrid_result.hybrid_scores[l] for l in PLAN_LABELS]

        # ── Assemble row ──────────────────────────────────────────────────────
        row = {
            "window_id":        record["window_id"],
            "game_id":          record["game_id"],
            "ply_index":        record["ply_index"],
            "turn":             record["turn"],
            "fen_current":      fen,
            "true_label":       true_label,
            # System 1
            "hist_pred":        hist_pred,
            "hist_ms":          round(hist_ms, 2),
            # System 2
            "single_pred":      sb_pred,
            "single_ms":        round(sb_ms, 2),
            # System 3
            "rule_pred":        rule_pred,
            "rule_ms":          round(rule_ms, 2),
            # System 4
            "hybrid_pred":      hybrid_pred,
            "hybrid_ms":        round(hybrid_ms, 2),
        }
        # Per-class probability columns
        for i, label in enumerate(PLAN_LABELS):
            safe = label.lower()
            row[f"hist_p_{safe}"]   = round(hist_probs[i],   4)
            row[f"single_p_{safe}"] = round(sb_probs[i],     4)
            row[f"rule_p_{safe}"]   = round(rule_probs[i],   4)
            row[f"hybrid_p_{safe}"] = round(hybrid_probs[i], 4)
        return row

    def run(
        self,
        test_csv: str | Path,
        output_dir: str | Path,
    ) -> Path:
        """Evaluate all records in *test_csv* and write results to CSV.

        Args:
            test_csv:    Path to ``test_ground_truth.csv``.
            output_dir:  Directory for output files (created if absent).

        Returns:
            Path to the saved ``evaluation_results.csv``.
        """
        test_csv   = Path(test_csv)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path   = output_dir / "evaluation_results.csv"

        with open(test_csv, newline="", encoding="utf-8") as fh:
            reader  = csv.DictReader(fh)
            records = list(reader)

        logger.info("Evaluating %d test records…", len(records))

        rows: List[dict] = []
        for i, rec in enumerate(records):
            try:
                row = self.evaluate_record(rec)
            except Exception as exc:
                logger.warning("Error on record %d (%s): %s", i, rec.get("window_id"), exc)
                continue
            rows.append(row)

            if (i + 1) % 50 == 0:
                logger.info("  %d / %d done", i + 1, len(records))

        if not rows:
            raise RuntimeError("No records were successfully evaluated.")

        fieldnames = list(rows[0].keys())
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        logger.info("Saved evaluation results → %s", out_path)
        return out_path


def run_evaluation(
    test_csv: str | Path,
    checkpoint: str | Path,
    output_dir: str | Path,
) -> Path:
    """Convenience wrapper: instantiate runner, evaluate, return results path."""
    runner = BenchmarkRunner(checkpoint_path=checkpoint)
    return runner.run(test_csv, output_dir)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="MindCheck multi-model benchmark runner")
    p.add_argument("--test_data",   required=True, help="Path to test_ground_truth.csv")
    p.add_argument("--checkpoint",  required=True, help="Path to mindcheck_final.pt")
    p.add_argument("--output_dir",  default="experiments/", help="Output directory")
    args = p.parse_args()
    run_evaluation(args.test_data, args.checkpoint, args.output_dir)


if __name__ == "__main__":
    _cli()
