"""Multi-model benchmark runner (Task 2.7, Subtask 2.7.1).

Evaluates four systems on the human-labelled test windows and writes per-window
predictions to ``experiments/evaluation_results.csv``.

Systems evaluated:
  1. History CNN (the deployable checkpoint; it slices its own newest plies)
  2. Current-position CNN baseline (trained 1-ply deployable checkpoint)
  3. Rule-only symbolic detector (``SymbolicRuleEngine``)
  4. Neural-rule hybrid (history CNN + rule fusion, alpha=0.70)

Each window's real history is rebuilt from the source PGN with the extractor the
training pipeline uses, and the side to move is the attacker, as in training.
Nothing is substituted for a missing model or history: the run fails instead.

CLI usage:
    python -m src.models.evaluate \\
        --test_data  data/annotations/test_ground_truth.csv \\
        --pgn        data/raw/lichess_elite_subset.pgn \\
        --checkpoint models/checkpoints/mindcheck_final.pt \\
        --baseline_checkpoint models/checkpoints/baseline_1ply.pt \\
        --exclusions data/annotations/benchmark_exclusions.csv \\
        --output_dir experiments/

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.pgn_parser import StreamingPGNParser  # noqa: E402
from src.data.tensor_encoder import ChessTensorEncoder  # noqa: E402
from src.data.window_extractor import default_game_id, extract_windows  # noqa: E402
from src.models.inference import load_deployable  # noqa: E402
from src.rules.rule_engine import SymbolicRuleEngine  # noqa: E402
from src.tracking.fusion import PLAN_LABELS, HybridFusionEngine  # noqa: E402

__all__ = [
    "WindowHistory",
    "load_histories",
    "BenchmarkRunner",
    "run_evaluation",
]

logger = logging.getLogger(__name__)

HISTORY_LENGTH = 8
_ENCODER = ChessTensorEncoder()
_RULE_ENGINE = SymbolicRuleEngine()


@dataclass
class WindowHistory:
    """Real game context for one test window.

    Attributes:
        boards: Up to 8 positions, oldest first; the last is the current one.
        moves_san: Up to 8 half-moves leading to the current position (what the
            annotators were shown).
    """

    boards: List[chess.Board]
    moves_san: List[str]


# ── History reconstruction ───────────────────────────────────────────────────


def load_histories(pgn_path: str | Path, records: Sequence[dict]) -> Dict[str, WindowHistory]:
    """Rebuild the real history of every record from the source PGN.

    A record matches a game position on ``(game_id, ply_index, fen_current)``.

    Raises:
        ValueError: if a record has no match, or matches positions that were
            reached through different histories.
    """
    wanted: Dict[Tuple[str, int, str], List[str]] = {}
    for rec in records:
        key = (rec["game_id"], int(rec["ply_index"]), rec["fen_current"])
        wanted.setdefault(key, []).append(rec["window_id"])
    game_ids = {key[0] for key in wanted}

    found: Dict[str, WindowHistory] = {}
    for game in StreamingPGNParser().stream_games(pgn_path):
        gid = default_game_id(game)
        if gid not in game_ids:
            continue
        sans: deque = deque(maxlen=HISTORY_LENGTH)
        for window in extract_windows(game, game_id=gid, start_ply=1):
            sans.append(window.last_move_san)
            key = (gid, window.ply_index, window.current_board.fen())
            for window_id in wanted.get(key, []):
                history = WindowHistory(list(window.board_history), list(sans))
                previous = found.get(window_id)
                if previous is not None and previous.moves_san != history.moves_san:
                    raise ValueError(f"ambiguous history for window {window_id!r}.")
                found[window_id] = history

    missing = [r["window_id"] for r in records if r["window_id"] not in found]
    if missing:
        raise ValueError(
            f"{len(missing)} window(s) not found in {pgn_path}, e.g. {missing[:3]}. "
            "Refusing to evaluate without their real history."
        )
    return found


# ── Benchmark runner ──────────────────────────────────────────────────────────


def _top1_label(probs: Sequence[float]) -> str:
    return PLAN_LABELS[max(range(len(probs)), key=probs.__getitem__)]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BenchmarkRunner:
    """Run all four evaluation systems on test windows with real history.

    Args:
        history_checkpoint: ``mindcheck_deployable_v1`` file using 2+ plies.
        baseline_checkpoint: ``mindcheck_deployable_v1`` file using 1 ply.

    Raises:
        FileNotFoundError / ValueError: if either checkpoint cannot be used.
    """

    def __init__(self, history_checkpoint: str | Path, baseline_checkpoint: str | Path) -> None:
        self.history_path = Path(history_checkpoint)
        self.baseline_path = Path(baseline_checkpoint)
        self.history_model = load_deployable(self.history_path)
        self.baseline_model = load_deployable(self.baseline_path)
        if self.baseline_model.keep != 14:
            raise ValueError(
                f"baseline must use 1 ply (14 channels), got {self.baseline_model.keep}."
            )
        if self.history_model.keep <= 14:
            raise ValueError("history model must use more than 1 ply.")
        self.fusion = HybridFusionEngine(alpha=0.70, temperature=1.2)

    @property
    def history_plies(self) -> int:
        return self.history_model.keep // 14

    @torch.no_grad()
    def evaluate_record(self, record: dict, history: WindowHistory) -> dict:
        """Predict one window with all four systems."""
        current = history.boards[-1]
        if current.fen() != record["fen_current"]:
            raise ValueError(f"history does not end at the FEN of {record['window_id']!r}.")
        side = "white" if current.turn == chess.WHITE else "black"
        if record["turn"].lower() != side:
            raise ValueError(f"turn mismatch for {record['window_id']!r}.")

        array, _mask = _ENCODER.encode_window(history.boards, attacker=current.turn)
        tensor = torch.from_numpy(array).unsqueeze(0).float()  # (1, 112, 8, 8)

        hist_logits = self.history_model(tensor)[0]
        hist_probs = torch.softmax(hist_logits, dim=-1).tolist()
        single_probs = self.baseline_model.predict_proba(tensor)[0].tolist()
        rule_result = _RULE_ENGINE.evaluate_window(history.boards)
        rule_scores = {lbl: rule_result.all_scores.get(lbl, 0.0) for lbl in PLAN_LABELS}
        hybrid = self.fusion.fuse(hist_logits.tolist(), rule_scores)

        row = {
            "window_id": record["window_id"],
            "game_id": record["game_id"],
            "ply_index": record["ply_index"],
            "turn": record["turn"],
            "fen_current": record["fen_current"],
            "history_moves_san": " ".join(history.moves_san),
            "true_label": record["label"],
            "hist_pred": _top1_label(hist_probs),
            "single_pred": _top1_label(single_probs),
            "rule_pred": rule_result.predicted_class,
            "hybrid_pred": hybrid.predicted_class,
        }
        for i, label in enumerate(PLAN_LABELS):
            safe = label.lower()
            row[f"hist_p_{safe}"] = round(hist_probs[i], 4)
            row[f"single_p_{safe}"] = round(single_probs[i], 4)
            row[f"rule_score_{safe}"] = round(rule_scores[label], 4)
            row[f"hybrid_p_{safe}"] = round(hybrid.hybrid_scores[label], 4)
        return row

    def run(
        self,
        test_csv: str | Path,
        pgn_path: str | Path,
        output_dir: str | Path,
        exclusions_csv: Optional[str | Path] = None,
    ) -> Path:
        """Evaluate *test_csv* minus the excluded windows and write the results.

        Also writes ``evaluation_metadata.json`` recording exactly what ran.

        Returns:
            Path to the saved ``evaluation_results.csv``.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(test_csv, newline="", encoding="utf-8") as fh:
            records = list(csv.DictReader(fh))
        excluded: set = set()
        if exclusions_csv is not None:
            with open(exclusions_csv, newline="", encoding="utf-8") as fh:
                excluded = {row["window_id"] for row in csv.DictReader(fh)}
        kept = [r for r in records if r["window_id"] not in excluded]
        if not kept:
            raise ValueError("no test records left to evaluate.")

        logger.info("Rebuilding real histories for %d windows…", len(kept))
        histories = load_histories(pgn_path, kept)
        rows = [self.evaluate_record(r, histories[r["window_id"]]) for r in kept]

        out_path = output_dir / "evaluation_results.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        metadata = {
            "n_records_in_test_csv": len(records),
            "n_excluded": len(records) - len(kept),
            "n_evaluated": len(rows),
            "history_model": {
                "file": self.history_path.name,
                "sha256": _sha256(self.history_path),
                "plies": self.history_plies,
            },
            "baseline_model": {
                "file": self.baseline_path.name,
                "sha256": _sha256(self.baseline_path),
                "plies": 1,
            },
            "fusion": {
                "alpha": self.fusion.alpha,
                "temperature": self.fusion.temperature,
                "conf_threshold": self.fusion.conf_threshold,
                "margin_threshold": self.fusion.margin_threshold,
            },
            "attacker": "side to move (same as training)",
        }
        (output_dir / "evaluation_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        logger.info("Saved %d results → %s", len(rows), out_path)
        return out_path


def run_evaluation(
    test_csv: str | Path,
    pgn_path: str | Path,
    history_checkpoint: str | Path,
    baseline_checkpoint: str | Path,
    output_dir: str | Path,
    exclusions_csv: Optional[str | Path] = None,
) -> Path:
    """Convenience wrapper: build the runner, evaluate, return the results path."""
    runner = BenchmarkRunner(history_checkpoint, baseline_checkpoint)
    return runner.run(test_csv, pgn_path, output_dir, exclusions_csv)


# ── CLI ───────────────────────────────────────────────────────────────────────


def _cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="MindCheck multi-model benchmark runner")
    p.add_argument("--test_data", default="data/annotations/test_ground_truth.csv")
    p.add_argument("--pgn", default="data/raw/lichess_elite_subset.pgn")
    p.add_argument("--checkpoint", default="models/checkpoints/mindcheck_final.pt")
    p.add_argument("--baseline_checkpoint", default="models/checkpoints/baseline_1ply.pt")
    p.add_argument("--exclusions", default="data/annotations/benchmark_exclusions.csv")
    p.add_argument("--output_dir", default="experiments/")
    args = p.parse_args()
    run_evaluation(
        args.test_data,
        args.pgn,
        args.checkpoint,
        args.baseline_checkpoint,
        args.output_dir,
        args.exclusions,
    )


if __name__ == "__main__":
    _cli()
