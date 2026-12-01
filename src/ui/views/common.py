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
from src.ui.charts import render_probability_bars
from src.ui.inference_runner import MODEL_SPECS, PlyAnalysis
from src.ui.services import INSTALL_HELP
from src.ui.style import (
    CLASS_STYLE,
    PLAN_NAMES,
    class_badge,
    esc,
    plan_badge,
    stat,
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
    "render_accuracy_card",
    "render_players_bar",
    "ARROW_PLAYED",
    "ARROW_BEST",
]

ARROW_PLAYED = "#4a90e2cc"  # blue: the move that was played
ARROW_BEST = "#5ec26acc"  # green: the engine's best move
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
        st.markdown(
            f"<div class='mc-card'><h4>{esc(title)}</h4>"
            "<div class='mc-muted'>Starting position — step forward to see the first "
            "move explained.</div></div>",
            unsafe_allow_html=True,
        )
        return
    exp = mr.explanation
    label = f"{mr.move_number}{'.' if mr.color == chess.WHITE else '...'} {mr.san}"
    parts: List[str] = [
        f"<div class='mc-card'><h4>{esc(title)} · {side_name(mr.color)}</h4>",
        f"<div class='mc-move'><span class='san'>{esc(label)}</span>",
        class_badge(mr.classification) if engine_ok else "",
        "</div>",
    ]
    if engine_ok and mr.eval_before is not None and mr.eval_after is not None:
        parts.append(
            "<div class='mc-muted'>Eval <span class='mc-eval'>"
            f"{esc(fmt_eval(mr.eval_before))} → {esc(fmt_eval(mr.eval_after))}</span>"
            " (White's view)"
        )
        if mr.win_loss is not None and mr.win_loss > 0.05:
            parts.append(f" · win chance −{mr.win_loss:.1f}%")
        parts.append("</div>")
    if exp is not None:
        parts.append(f"<div class='mc-headline'>{esc(exp.headline)}</div>")
        facts = [f for f in exp.facts if f != exp.engine_note and f not in exp.headline]
        if facts:
            parts.append(
                "<ul class='mc-facts'>" + "".join(f"<li>{esc(f)}</li>" for f in facts) + "</ul>"
            )
        if exp.themes:
            parts.append(f"<div>{theme_chips(exp.themes, THEME_TIPS)}</div>")
    if show_best and engine_ok and mr.best_move_san and mr.eval_before is not None:
        pv = " ".join(mr.eval_before.pv_san[:8])
        same = mr.best_move_uci == mr.uci
        parts.append(
            "<div class='mc-muted' style='margin-top:.35rem'>"
            f"Engine best: <b style='color:#5ec26a'>{esc(mr.best_move_san)}</b>"
            f"{' (played)' if same else ''} · line: <span class='mc-eval'>{esc(pv)}</span>"
            "</div>"
        )
    if exp is not None and exp.tip:
        parts.append(f"<div class='mc-tip'><b>Technique tip.</b> {esc(exp.tip)}</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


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
        st.markdown(
            "<div class='mc-card'><h4>Strategic plan</h4><div class='mc-muted'>"
            "Plan recognition starts after the first move.</div></div>",
            unsafe_allow_html=True,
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
        badge = plan_badge("NO_PLAN", "abstained")
        reason = f"Model abstained: {fused.abstention_reason}."
    else:
        badge = plan_badge(fused.predicted_class, f"{fused.confidence:.0%}")
        reason = PLAN_NAMES.get(fused.predicted_class, "")
    html = [
        f"<div class='mc-card'><h4>{esc(owner)}</h4>",
        f"<div class='mc-plan'>{badge}<span class='mc-muted'>{esc(reason)}</span></div>",
        f"<div class='mc-muted' style='margin-top:.3rem'>Model: {esc(model_name)}</div>",
        f"<div class='mc-muted' style='margin-top:.4rem'>Tracker ({mover}): "
        f"<b>{esc(_state_line(state))}</b></div>",
    ]
    if not compact:
        other = pa.black_state if pa.color == chess.WHITE else pa.white_state
        html.append(
            f"<div class='mc-muted'>Tracker ({side_name(not pa.color)}): "
            f"{esc(_state_line(other))}</div>"
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)
    if not compact:
        title = (
            "Hybrid scores (70% CNN + 30% rules) for the side to move"
            if spec is not None and spec.fuse_rules
            else f"Neural probabilities ({model_name}) for the side to move"
        )
        render_probability_bars(
            hybrid_scores=fused.hybrid_scores,
            predicted_class=fused.predicted_class,
            is_abstained=fused.is_abstained,
            title=title,
        )
        with st.expander("Why? Verified board facts for this plan"):
            st.markdown(f"**{pa.explanation.summary}**")
            for bullet in pa.explanation.evidence_bullets:
                st.markdown(f"- {bullet}")
            if pa.explanation.onset_note:
                st.caption(pa.explanation.onset_note)
            st.caption(f"Inference {pa.inference_ms:.1f} ms · facts are checked on the board.")


def render_rule_checks(
    history: Sequence[chess.Board], colors: Sequence[chess.Color], *, title: str = ""
) -> None:
    """Symbolic rule checks per colour, clearly labelled as not the neural model."""
    window = list(history)[-8:]
    if not window:
        return
    cols = st.columns(len(colors))
    for col, color in zip(cols, colors):
        result: Dict[str, tuple] = _RULES.evaluate_for_side(window, color)
        ranked = sorted(result.items(), key=lambda kv: -kv[1][0])
        met = [(p, sc, ev) for p, (sc, ev) in ranked if sc >= _RULE_THRESHOLD]
        with col:
            head = title or "Rule checks"
            st.markdown(
                f"<div class='mc-muted'><b>{esc(head)} · {side_name(color)}</b> "
                "(symbolic rules, not the neural model)</div>",
                unsafe_allow_html=True,
            )
            if not met:
                best_plan, (best_sc, _ev) = ranked[0]
                st.caption(f"No plan rule met (closest: {best_plan} {best_sc:.2f} / 0.50).")
            for plan, sc, ev in met:
                st.markdown(plan_badge(plan, f"rule {sc:.2f}"), unsafe_allow_html=True)
                for line in ev[:3]:
                    st.caption(f"• {line}")


# ── Accuracy ─────────────────────────────────────────────────────────────────


def render_accuracy_card(name: str, color: chess.Color, summary: PlayerSummary) -> None:
    """Accuracy %, average centipawn loss and counts per move class for one player."""
    dot = "#f4f4f4" if color == chess.WHITE else "#2b2b2b"
    acc = f"{summary.accuracy:.1f}%" if summary.accuracy is not None else "unavailable"
    acpl = f"{summary.acpl:.0f}" if summary.acpl is not None else "—"
    cells = "".join(
        f"<div><div class='n' style='color:{colour}'>{summary.counts.get(cls, 0)}</div>"
        f"<div class='k'>{esc(sym)} {esc(label)}</div></div>"
        for cls, (sym, colour, label) in CLASS_STYLE.items()
    )
    st.markdown(
        f"<div class='mc-card'><h4><span class='mc-dot' style='background:{dot}'></span>"
        f"{esc(side_name(color))} · {esc(name)}</h4>"
        f"<div class='mc-stats'>{stat(acc, 'accuracy')}{stat(acpl, 'avg cp loss', True)}"
        f"{stat(str(summary.analysed_moves), 'moves', True)}</div>"
        f"<div class='mc-acc'>{cells}</div></div>",
        unsafe_allow_html=True,
    )


def render_players_bar(headers: Dict[str, str]) -> None:
    h = headers
    elo_w = f" ({h['WhiteElo']})" if h.get("WhiteElo") else ""
    elo_b = f" ({h['BlackElo']})" if h.get("BlackElo") else ""
    extra = " · ".join(
        x
        for x in (h.get("Event"), h.get("Date"), h.get("Opening") or h.get("ECO"))
        if x and "??" not in x and x != "?"
    )
    st.markdown(
        "<div class='mc-players'>"
        f"<span><span class='mc-dot' style='background:#f4f4f4'></span>"
        f"<b>{esc(h.get('White', '?'))}</b>{esc(elo_w)}</span><span>vs</span>"
        f"<span><span class='mc-dot' style='background:#2b2b2b'></span>"
        f"<b>{esc(h.get('Black', '?'))}</b>{esc(elo_b)}</span>"
        f"<span class='mc-muted'>{esc(h.get('Result', '*'))}"
        f"{' · ' + esc(extra) if extra else ''}</span></div>",
        unsafe_allow_html=True,
    )
