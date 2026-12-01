"""About mode: what the six plans mean, which model files are used and the
model's measured performance, read from the saved metric files only.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from src.analysis.engine import find_engine_binary
from src.ui.inference_runner import MODEL_SPECS, available_models
from src.ui.services import INSTALL_HELP
from src.ui.style import PLAN_NAMES, esc, plan_badge

__all__ = ["render_about", "load_metrics", "PLAN_DESCRIPTIONS"]

_ROOT = Path(__file__).resolve().parents[3]
METRIC_FILES = {
    "final": _ROOT / "models" / "checkpoints" / "mindcheck_final.json",
    "baseline": _ROOT / "models" / "checkpoints" / "baseline_1ply.json",
    "ablation": _ROOT / "experiments" / "ablation_80k_1ply_vs_4ply.json",
}

#: Short definitions condensed from docs/06_CHESS_STRATEGY_TAXONOMY_AND_RUBRIC.md.
PLAN_DESCRIPTIONS: Dict[str, str] = {
    "K_STORM": "Coordinated advance of the f/g/h-pawns against a king castled on the "
    "kingside, to open files and break the pawn shelter. Trigger: g- or h-pawn on the "
    "4th rank (5th for Black) plus recent flank pawn pushes or a heavy piece behind them.",
    "Q_EXP": "Systematic a/b/c-pawn advance to gain queenside space, fix weaknesses or open "
    "flank files (e.g. the minority attack). Trigger: two or more queenside pawn pushes "
    "in the window with pieces supporting them.",
    "OUTPOST": "Occupying a hole on the c-f files in the enemy camp that no enemy pawn can "
    "attack, supported by a friendly pawn — usually with a knight.",
    "ROOK_FILE": "Concentrating rooks (and the queen) on an open or half-open file, doubling "
    "and aiming at the 7th/8th rank.",
    "CHAIN_UNDERMINE": "A pawn lever against the base or head of a locked enemy pawn chain "
    "(e.g. …c5 or …f6 against White's d4-e5 in the French).",
    "NO_PLAN": "Opening development, short tactical skirmishes, quiet manoeuvring, or "
    "conflicting evidence with no dominant plan.",
}


def load_metrics(path: Path) -> Optional[Dict[str, Any]]:
    """Read a metrics JSON file; ``None`` if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pct(value: Any) -> str:
    return f"{100 * float(value):.1f}%" if isinstance(value, (int, float)) else "n/a"


def render_about() -> None:
    """Render the About page."""
    st.markdown(
        "MindCheck answers a question engines do not: **what is each side trying to do?** "
        "Stockfish tells you a move is good or bad; MindCheck also names the *strategic "
        "plan* behind the play — from the last few moves, not just the current position — "
        "and explains moves with facts checked on the board. Review your own games, see "
        "where accuracy dropped, and learn the plans masters use by guessing their moves."
    )

    st.markdown("### The six plans")
    cols = st.columns(2)
    for n, (plan, text) in enumerate(PLAN_DESCRIPTIONS.items()):
        with cols[n % 2]:
            st.markdown(
                f"<div class='mc-card'><div class='mc-plan'>{plan_badge(plan)}"
                f"<b>{esc(PLAN_NAMES[plan])}</b></div>"
                f"<div class='mc-muted' style='margin-top:.35rem'>{esc(text)}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("### How it works")
    st.markdown(
        "1. The last **8 positions** are encoded as a `(112, 8, 8)` tensor (14 piece/side "
        "planes per position) from the point of view of the **side to move** (the board is "
        "flipped for Black).\n"
        "2. A residual CNN predicts one of the six plans. The **History CNN** uses the newest "
        "4 positions; the **1-ply baseline** sees only the current one.\n"
        "3. The **hybrid** mode blends the CNN probabilities (70%) with symbolic rule scores "
        "for the same side (30%). Low-confidence or ambiguous predictions abstain.\n"
        "4. A **temporal tracker** stabilises the plan: 2 consecutive plies to activate or "
        "switch, 3 ambiguous plies to fall back to NO_PLAN.\n"
        "5. Explanations are fixed templates filled only with facts verified on the board."
    )

    st.markdown("### Model files")
    avail = available_models()
    rows = []
    for key, spec in MODEL_SPECS.items():
        rows.append(
            {
                "Model": spec.label,
                "Checkpoint": spec.checkpoint.name,
                "Status": "loaded on demand" if avail[key] else "MISSING",
                "What it is": spec.description,
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    sf = find_engine_binary()
    st.caption(f"Stockfish: {'found at ' + sf if sf else 'not installed'}.")
    if not sf:
        st.markdown(INSTALL_HELP)

    st.markdown("### Measured performance")
    st.warning(
        "All numbers below are measured against **rule-engine weak labels**, not against "
        "human annotations, so they show how well the network reproduces the rule engine "
        "on unseen games — not how often it is strategically right."
    )
    final = load_metrics(METRIC_FILES["final"])
    ablation = load_metrics(METRIC_FILES["ablation"])
    baseline = load_metrics(METRIC_FILES["baseline"])
    if final is None:
        st.error(f"Metrics file missing: {METRIC_FILES['final'].name}")
    else:
        full = final.get("holdout_full_closest_to_live_use", {})
        filt = final.get("holdout_filtered", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Macro-F1, all positions", _pct(full.get("bias_macro_f1")))
        m2.metric("Accuracy, all positions", _pct(full.get("bias_accuracy")))
        m3.metric("Macro-F1, confident windows", _pct(filt.get("bias_macro_f1")))
        m4.metric("Accuracy, confident windows", _pct(filt.get("bias_accuracy")))
        sizes = final.get("holdout_sizes", {}).get("full", {})
        st.caption(
            f"History CNN ({final.get('variant', '?')}, seed {final.get('seed', '?')}) on a "
            f"fresh holdout of {sizes.get('games', '?')} games / {sizes.get('windows', '?')} "
            "positions. 'All positions' is closest to live use; 'confident windows' keeps "
            "only confident, balanced windows selected with look-ahead and is optimistic."
        )
        per_class = full.get("bias_per_class_f1", {})
        if per_class:
            st.markdown("**Per-plan F1 (all positions)**")
            st.dataframe(
                [{"Plan": k, "F1": _pct(v)} for k, v in per_class.items()],
                hide_index=True,
                width="stretch",
            )
    if ablation is not None:
        seed = str(ablation.get("chosen_1ply_seed", 999))
        hf = ablation.get("holdout_full", {})
        one = hf.get("1-ply", {}).get(seed)
        four = hf.get("4-ply", {}).get(seed)
        st.markdown("**Does history help?** (same data, same seeds, macro-F1 on all positions)")
        a1, a2 = st.columns(2)
        a1.metric("1-ply baseline", _pct(one))
        a2.metric(
            "4-ply History CNN",
            _pct(four),
            delta=(
                f"{100 * (four - one):+.1f} pts" if one is not None and four is not None else None
            ),
        )
    elif baseline is None:
        st.caption("No 1-ply baseline metrics found.")

    st.markdown("### Limitations")
    st.markdown(
        "- Trained on rule-engine weak labels; agreement with human strategic judgement is "
        "not established.\n"
        "- `CHAIN_UNDERMINE` is rare in the data and recognised poorly (low F1).\n"
        "- The model reads the plan of the **side to move** only; the opponent's plan is "
        "read on their turn.\n"
        "- Explanations describe verified facts (attacks, pins, files, outposts); they never "
        "claim to know a player's intent.\n"
        "- Accuracy uses the Lichess formula on Stockfish evaluations; shallow depths make "
        "it noisier."
    )
