"""Widgets shared by the Review, Play and Guess modes.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import chess
import streamlit as st

from src.analysis.engine import PositionEval
from src.analysis.move_explainer import THEME_TIPS
from src.analysis.review import MoveReview, PlayerSummary
from src.rules.rule_engine import SymbolicRuleEngine
from src.tracking.state_tracker import PlayerPlanState
from src.ui.charts import probability_bars_html
from src.ui.inference_runner import MODEL_SPECS, PlyAnalysis
from src.ui.services import INSTALL_HELP
from src.ui.style import (
    CLASS_STYLE,
    PLAN_NAMES,
    ambiguous_badge,
    bulb_svg,
    chip,
    class_badge,
    esc,
    html_block,
    label,
    plan_badge,
    rule_column,
    theme_chips,
)

__all__ = [
    "side_name",
    "move_label",
    "fmt_eval",
    "render_engine_notice",
    "render_move_card",
    "render_plan_panel",
    "render_rule_checks",
    "rule_checks_html",
    "render_accuracy_card",
    "render_players_bar",
    "ARROW_PLAYED",
    "ARROW_BEST",
]

ARROW_PLAYED = "#4a90d9cc"  # blue: the move that was played
ARROW_BEST = "#81b64ccc"  # green: the engine's best move
_RULES = SymbolicRuleEngine()
_RULE_THRESHOLD = 0.50  # the rule engine's own activation threshold


def side_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def move_label(ply: int, san: str) -> str:
    """``12. Nf3`` / ``12... Nf6`` for a 1-based ply of a game starting with White."""
    number = (ply + 1) // 2
    return f"{number}{'.' if ply % 2 == 1 else '...'} {san}"


def fmt_eval(ev: Optional[PositionEval]) -> str:
    """Engine score from White's side, or an em dash when there is none."""
    return ev.format() if ev is not None else "—"


def _card(*parts: str, classes: str = "") -> None:
    extra = f" {classes}" if classes else ""
    st.markdown(
        html_block(f"<div class='mc-card{extra}'>", *parts, "</div>"), unsafe_allow_html=True
    )


def _card_head(title: str, right: str = "") -> str:
    return f"<div class='mc-card-head'>{label(title)}{right}</div>"


def render_engine_notice(reason: Optional[str], what: str) -> None:
    """Explicit 'engine not installed' box with install instructions."""
    st.info(f"**Stockfish is not available** — {what}\n\n_{reason or 'engine not found'}_")
    with st.expander("How to install Stockfish"):
        st.markdown(INSTALL_HELP)


# ── Move card ────────────────────────────────────────────────────────────────


def render_move_card(
    mr: Optional[MoveReview],
    *,
    engine_ok: bool,
    title: str = "Move",
    show_best: bool = True,
) -> None:
    """Explanation card for one reviewed move (classification, facts, techniques, tip)."""
    if mr is None:
        _card(
            _card_head(title),
            "<div class='mc-empty'>Starting position — step forward to see the first move "
            "explained.</div>",
        )
        return
    exp = mr.explanation
    san = f"{mr.move_number}{'.' if mr.color == chess.WHITE else '...'} {mr.san}"
    scores = ""
    if engine_ok and mr.eval_before is not None and mr.eval_after is not None:
        scores = (
            "<span class='mc-faint mc-mono' title='Stockfish evaluation, White&#39;s view'>"
            f"{esc(fmt_eval(mr.eval_before))} → {esc(fmt_eval(mr.eval_after))}"
        )
        if mr.win_loss is not None and mr.win_loss > 0.05:
            scores += f" · win chance −{mr.win_loss:.1f}%"
        scores += "</span>"
    parts: List[str] = [
        _card_head(f"{title} · {side_name(mr.color)}", scores),
        f"<div class='mc-move'><span class='san'>{esc(san)}</span>",
        class_badge(mr.classification) if engine_ok else "",
        "</div>",
    ]
    if exp is not None:
        parts.append(f"<p class='mc-headline'>{esc(exp.headline)}</p>")
        facts = [f for f in exp.facts if f != exp.engine_note and f not in exp.headline]
        if facts:
            parts.append(
                "<ul class='mc-facts'>" + "".join(f"<li>{esc(f)}</li>" for f in facts) + "</ul>"
            )
        if exp.themes:
            parts.append(f"<div>{theme_chips(exp.themes, THEME_TIPS)}</div>")
    if show_best and engine_ok and mr.best_move_san and mr.eval_before is not None:
        pv = " ".join(mr.eval_before.pv_san[:8])
        played = " (played)" if mr.best_move_uci == mr.uci else ""
        parts.append(
            f"<div class='mc-engine'>Engine best: <b>{esc(mr.best_move_san)}</b>{played} "
            f"· line: {esc(pv)}</div>"
        )
    if exp is not None and exp.tip:
        parts.append(
            f"<div class='mc-tip'>{bulb_svg()}<div><b>Technique tip:</b> "
            f"{esc(exp.tip)}</div></div>"
        )
    _card(*parts)


# ── Plan panel ───────────────────────────────────────────────────────────────


def _state_line(state: PlayerPlanState) -> str:
    if state.active_plan == "NO_PLAN":
        return "no plan active (a plan needs 2 consecutive plies to activate)"
    since = state.active_since or state.onset_ply
    return f"{state.active_plan} active since ply {since} (evidence from ply {state.onset_ply})"


def render_plan_panel(
    pa: Optional[PlyAnalysis],
    *,
    user_color: Optional[chess.Color] = None,
    compact: bool = False,
) -> None:
    """The model's plan for the side to move, tracker states and probability bars.

    When the checkpoint failed to load nothing is presented as a neural
    prediction; the panel says so and points to the rule checks instead.
    """
    if pa is None:
        _card(
            _card_head("Strategic plan"),
            "<div class='mc-empty'>No dominant plan yet — plan recognition starts after the "
            "first move.</div>",
        )
        return
    spec = MODEL_SPECS.get(pa.model_key)
    model_name = pa.model_label or (spec.label if spec else pa.model_key)
    if not pa.model_available:
        st.error(
            f"**Model not available** ({model_name}): {pa.error or 'checkpoint not loaded'}. "
            "No neural plan prediction is shown — the rule checks below are symbolic only."
        )
        return
    fused = pa.fused
    mover = side_name(pa.color)
    if user_color is None:
        owner = f"{mover}'s plan (to move)"
    elif pa.color == user_color:
        owner = "Your plan"
    else:
        owner = "Opponent's plan"
    state = pa.white_state if pa.color == chess.WHITE else pa.black_state
    if fused.is_abstained:
        badge = ambiguous_badge()
        reason = f"Model abstained: {fused.abstention_reason}."
    else:
        badge = plan_badge(fused.predicted_class, f"{fused.confidence:.0%}")
        reason = PLAN_NAMES.get(fused.predicted_class, "")
    parts = [
        _card_head(owner, f"<span class='mc-faint'>Model hypothesis · {esc(model_name)}</span>"),
        f"<div class='mc-plan'>{badge}<span class='mc-muted'>{esc(reason)}</span></div>",
        f"<div class='mc-faint' style='margin-top:.5rem'>Tracker ({mover}): "
        f"{esc(_state_line(state))}</div>",
    ]
    if not compact:
        other = pa.black_state if pa.color == chess.WHITE else pa.white_state
        parts.append(
            f"<div class='mc-faint'>Tracker ({side_name(not pa.color)}): "
            f"{esc(_state_line(other))}</div>"
        )
        title = (
            "Hybrid scores (70% CNN + 30% rules) for the side to move"
            if spec is not None and spec.fuse_rules
            else "Neural probabilities for the side to move"
        )
        parts.append(
            probability_bars_html(
                fused.hybrid_scores, fused.predicted_class, fused.is_abstained, title=title
            )
        )
    _card(*parts)
    if not compact:
        with st.expander("Why? Verified board facts for this plan"):
            st.markdown(f"**{pa.explanation.summary}**")
            for bullet in pa.explanation.evidence_bullets:
                st.markdown(f"- {bullet}")
            if pa.explanation.onset_note:
                st.caption(pa.explanation.onset_note)
            st.caption(f"Inference {pa.inference_ms:.1f} ms · facts are checked on the board.")


# ── Rule checks (symbolic, kept visually apart from model output) ────────────


def rule_checks_html(
    history: Sequence[chess.Board], colors: Sequence[chess.Color], *, title: str = "Rule checks"
) -> str:
    """Dashed card with each colour's symbolic rule checks."""
    window = list(history)[-8:]
    columns = []
    for color in colors:
        result: Dict[str, tuple] = _RULES.evaluate_for_side(window, color)
        ranked = sorted(result.items(), key=lambda kv: -kv[1][0])
        met = [(p, sc, ev) for p, (sc, ev) in ranked if sc >= _RULE_THRESHOLD]
        closest_plan, (closest_score, _ev) = ranked[0]
        columns.append(rule_column(side_name(color), met, (closest_plan, closest_score)))
    return html_block(
        "<div class='mc-card dashed mc-rules'>",
        _card_head(title, "<span class='mc-faint'>Symbolic rules, not the neural model</span>"),
        "<div class='mc-grid2'>",
        *columns,
        "</div></div>",
    )


def render_rule_checks(
    history: Sequence[chess.Board], colors: Sequence[chess.Color], *, title: str = "Rule checks"
) -> None:
    if list(history):
        st.markdown(rule_checks_html(history, colors, title=title), unsafe_allow_html=True)


# ── Accuracy ─────────────────────────────────────────────────────────────────


def render_accuracy_card(name: str, color: chess.Color, summary: PlayerSummary) -> None:
    """Accuracy %, average centipawn loss and counts per move class for one player."""
    if summary.accuracy is not None:
        number = f"<div class='mc-acc-num'>{summary.accuracy:.1f}<small>%</small></div>"
    else:
        number = "<div class='mc-acc-num off'>unavailable</div>"
    acpl = f"{summary.acpl:.0f}" if summary.acpl is not None else "—"
    badges = "".join(
        class_badge(cls, summary.counts.get(cls, 0)) + " "
        for cls in CLASS_STYLE
        if summary.counts.get(cls, 0)
    )
    dot = "w" if color == chess.WHITE else "b"
    _card(
        f"<div class='mc-card-head'><div class='mc-label'>{side_name(color)} accuracy</div></div>",
        f"<div class='mc-muted'><span class='mc-dot {dot}'></span>{esc(name)}</div>",
        number,
        f"<div class='mc-faint' style='margin-bottom:.5rem'>Avg. centipawn loss: {acpl} · "
        f"{summary.analysed_moves} moves</div>",
        f"<div style='display:flex;flex-wrap:wrap;gap:4px'>{badges}</div>",
    )


def render_players_bar(headers: Dict[str, str]) -> None:
    h = headers
    elo_w = f" ({h['WhiteElo']})" if h.get("WhiteElo") else ""
    elo_b = f" ({h['BlackElo']})" if h.get("BlackElo") else ""

    def known(value: Optional[str]) -> bool:
        return bool(value) and "??" not in str(value) and value != "?"

    event = " · ".join(str(h[k]) for k in ("Event", "Date") if known(h.get(k)))
    opening = " · ".join(str(h[k]) for k in ("Opening", "ECO") if known(h.get(k)))
    st.markdown(
        html_block(
            "<div class='mc-players'>",
            f"<span><span class='mc-dot w'></span><b>{esc(h.get('White', '?'))}</b>"
            f"{esc(elo_w)}</span><span>vs</span>",
            f"<span><span class='mc-dot b'></span><b>{esc(h.get('Black', '?'))}</b>"
            f"{esc(elo_b)}</span>",
            chip(h.get("Result", "*"), kind="accent"),
            f"<span>{esc(event)}</span>" if event else "",
            chip(opening) if opening else "",
            "</div>",
        ),
        unsafe_allow_html=True,
    )
