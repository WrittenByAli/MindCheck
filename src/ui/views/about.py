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
from src.ui.style import PLAN_ICONS, PLAN_NAMES, esc, html_block, label

__all__ = ["render_about", "load_metrics", "PLAN_DESCRIPTIONS"]

_ROOT = Path(__file__).resolve().parents[3]
METRIC_FILES = {
    "final": _ROOT / "models" / "checkpoints" / "mindcheck_v4_ensemble.json",
    "legacy_v1": _ROOT / "models" / "checkpoints" / "mindcheck_final.json",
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

_STEPS = (
    (
        "Neural recognition",
        "The recent positions are encoded as a (112, 8, 8) tensor from the side to move's "
        "point of view. A residual CNN scores the six plans. The History CNN uses the newest "
        "4 positions; the 1-ply baseline uses only the current one.",
    ),
    (
        "Symbolic rule scores",
        "Hand-written rules check the board facts each plan needs. In the hybrid model their "
        "scores for the same side are blended with the CNN (70% CNN, 30% rules). "
        "Low-confidence or close results abstain.",
    ),
    (
        "Temporal tracker",
        "Keeps the plan from flickering: it needs 2 consecutive plies to activate or switch, "
        "and falls back to NO_PLAN after 3 ambiguous plies.",
    ),
)

_LIMITATIONS = (
    "Trained on rule-engine weak labels from Lichess Elite games; agreement with human "
    "strategic judgement is not established.",
    "CHAIN_UNDERMINE is rare in the data and recognised poorly (low F1).",
    "The default model (v4, a 3-seed ensemble) failed a preset check requiring every "
    "training seed to stay within a fixed train/validation gap, and was adopted anyway "
    "because it still generalises closely to brand-new games (see docs/V4_PROTOCOL.md). "
    "A legacy v1 model is kept selectable for comparison.",
    "The model reads the plan of the side to move only; the opponent's plan is read on "
    "their turn. Plans rarely appear in the first few opening moves.",
    "Explanations describe verified facts (attacks, pins, files, outposts); they never "
    "claim to know a player's intent.",
    "Accuracy uses the Lichess formula on Stockfish evaluations; shallow depths make it "
    "noisier.",
)


def load_metrics(path: Path) -> Optional[Dict[str, Any]]:
    """Read a metrics JSON file; ``None`` if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pct(value: Any) -> str:
    return f"{100 * float(value):.1f}%" if isinstance(value, (int, float)) else "n/a"


def _section(title: str) -> None:
    st.markdown(f"<div class='mc-section'>{label(title)}</div>", unsafe_allow_html=True)


def _html(*parts: str) -> None:
    st.markdown(html_block(*parts), unsafe_allow_html=True)


def _render_plans() -> None:
    _section("The six plans")
    cards = []
    for plan, text in PLAN_DESCRIPTIONS.items():
        cards.append(
            f"<div class='mc-card mc-plan-card mc-p-{plan}'><div class='mc-plan-icon'>"
            "<svg width='18' height='18' viewBox='0 0 24 24' aria-hidden='true'>"
            f"{PLAN_ICONS[plan]}</svg></div><div><div class='code'>{plan}</div>"
            f"<div class='name'>{esc(PLAN_NAMES[plan])}</div>"
            f"<div class='mc-muted'>{esc(text)}</div></div></div>"
        )
    _html("<div class='mc-plan-grid'>", *cards, "</div>")


def _render_pipeline() -> None:
    _section("How the model works")
    steps = [
        f"<div class='mc-card'><div class='n'>0{n}</div><div class='h'>{esc(title)}</div>"
        f"<div class='mc-muted'>{esc(text)}</div></div>"
        for n, (title, text) in enumerate(_STEPS, start=1)
    ]
    _html("<div class='mc-steps'>", *steps, "</div>")
    _html(
        "<div class='mc-faint' style='margin-top:.5rem'>Move explanations are fixed templates "
        "filled only with facts verified on the board.</div>"
    )


def _render_files() -> None:
    _section("Model files")
    avail = available_models()
    rows = []
    for key, spec in MODEL_SPECS.items():
        status = (
            "<span class='mc-faint'>present</span>"
            if avail[key]
            else "<span class='missing'>MISSING</span>"
        )
        names = ", ".join(p.name for p in spec.all_checkpoints)
        rows.append(
            f"<div class='row'><span><span class='mc-mono'>{esc(names)}</span> "
            f"· {esc(spec.label)}</span>{status}</div>"
        )
    sf = find_engine_binary()
    engine = f"found at {sf}" if sf else "not installed"
    _html(
        "<div class='mc-card'><div class='mc-files'>",
        *rows,
        f"<div class='row mc-faint'><span>Stockfish engine: {esc(engine)}</span></div>",
        "</div></div>",
    )
    if not sf:
        st.markdown(INSTALL_HELP)


def _render_metrics() -> None:
    _section("Measured performance")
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
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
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
            bars = [
                f"<div class='mc-bar-row mc-p-{plan}'><div class='top'><span>{esc(plan)}</span>"
                f"<span class='mc-mono'>{_pct(value)}</span></div><div class='mc-track'>"
                f"<div class='fill' style='width:{100 * float(value):.1f}%'></div></div></div>"
                for plan, value in per_class.items()
            ]
            _html(
                "<div class='mc-card'>",
                label("Per-plan F1 (all positions)"),
                "<div class='mc-bars'>",
                *bars,
                "</div></div>",
            )
    if ablation is not None:
        seed = str(ablation.get("chosen_1ply_seed", 999))
        hf = ablation.get("holdout_full", {})
        one = hf.get("1-ply", {}).get(seed)
        four = hf.get("4-ply", {}).get(seed)
        _section("Does history help? (same data, same seed, macro-F1 on all positions)")
        st.caption(
            "From the original either-colour-label models, before the side-to-move fix. "
            "History also beat a 1-ply baseline on the corrected labels (docs/V3_PROTOCOL.md, "
            "docs/V4_PROTOCOL.md), by a different margin not directly comparable to this figure."
        )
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


def render_about() -> None:
    """Render the About page."""
    _, body, _ = st.columns([0.35, 4, 0.35])
    with body:
        _html("<div class='mc-title'>How MindCheck reads a position</div>")
        st.markdown(
            "MindCheck answers a question engines do not: **what is each side trying to do?** "
            "Stockfish tells you a move is good or bad; MindCheck also names the *strategic "
            "plan* behind the play and explains moves with facts checked on the board. Plan "
            "labels are the model's hypothesis, shown with a confidence — never a claim about "
            "the player's intent."
        )
        _render_plans()
        _render_pipeline()
        _render_files()
        _render_metrics()
        _section("Limitations")
        _html(
            "<div class='mc-card'><ul class='mc-facts' style='margin:0'>",
            *(f"<li>{esc(item)}</li>" for item in _LIMITATIONS),
            "</ul></div>",
        )
