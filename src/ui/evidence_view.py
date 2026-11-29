"""Expandable evidence accordion for MindCheck (Task 2.5, Subtask 2.5.4).

Renders three collapsible sections that expose the board facts that drove the
current plan prediction:

  1. **Pawn Structures** — chain length, isolanis, passed pawns.
  2. **Piece Positioning** — outpost squares, bishop pair, knight reach.
  3. **File Control** — open/half-open files, rook placement.

All data is sourced directly from :class:`~src.rules.fact_extractor.ExtractedBoardFacts`
and :class:`~src.tracking.explanations.ExplanationCard` to satisfy the
determinism requirement: nothing speculative, no fabricated intent.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import chess
import streamlit as st

if TYPE_CHECKING:
    from src.rules.fact_extractor import ExtractedBoardFacts
    from src.tracking.explanations import ExplanationCard

__all__ = ["render_evidence_accordion"]

_FILE_NAMES = "abcdefgh"


def _fmt_squares(squares: list[chess.Square]) -> str:
    if not squares:
        return "—"
    return ", ".join(chess.square_name(sq) for sq in squares[:6])


def _fmt_files(files: list[int]) -> str:
    if not files:
        return "—"
    return ", ".join(_FILE_NAMES[f] for f in files[:6] if 0 <= f < 8)


def render_evidence_accordion(
    facts: Optional["ExtractedBoardFacts"],
    explanation: Optional["ExplanationCard"],
    attacker: chess.Color,
) -> None:
    """Render the three-section evidence accordion.

    Args:
        facts:       Board facts from :class:`~src.rules.fact_extractor.ExtractedBoardFacts`.
                     When ``None``, a placeholder is shown.
        explanation: Explanation card from :class:`~src.tracking.explanations.ExplanationCard`.
        attacker:    Side whose perspective is used (affects "our" / "their" labels).
    """
    side = "White" if attacker == chess.WHITE else "Black"
    opp = "Black" if attacker == chess.WHITE else "White"

    if facts is None:
        st.info("No board facts available for this position.")
        return

    # ── 1. Explanation card ───────────────────────────────────────────────────
    if explanation is not None:
        with st.expander("🗒️ Plan Explanation", expanded=True):
            st.markdown(f"**{explanation.summary}**")
            if explanation.evidence_bullets:
                for bullet in explanation.evidence_bullets:
                    st.markdown(f"- {bullet}")
            if explanation.onset_note:
                st.caption(explanation.onset_note)

    # ── 2. Pawn structures ────────────────────────────────────────────────────
    with st.expander("♟ Pawn Structures"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**{side} pawns**")
            our_chains = (
                facts.white_pawn_chains if attacker == chess.WHITE else facts.black_pawn_chains
            )
            chain_len = max((len(c) for c in our_chains), default=0)
            st.metric("Longest chain", chain_len)
            st.metric("Chain count", len(our_chains))
        with col2:
            st.markdown(f"**{opp} pawns**")
            opp_chains = (
                facts.black_pawn_chains if attacker == chess.WHITE else facts.white_pawn_chains
            )
            opp_chain_len = max((len(c) for c in opp_chains), default=0)
            st.metric("Longest chain", opp_chain_len)
            st.metric("Chain count", len(opp_chains))

        flank = facts.flank_pawns_advanced
        st.caption(
            f"Kingside adv: {flank.get('white_kingside', 0)} / {flank.get('black_kingside', 0)}  |  "
            f"Queenside adv: {flank.get('white_queenside', 0)} / {flank.get('black_queenside', 0)}"
        )

    # ── 3. Piece positioning ──────────────────────────────────────────────────
    with st.expander("♞ Piece Positioning"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**{side} outposts**")
            our_outposts = (
                facts.white_occupied_outposts
                if attacker == chess.WHITE
                else facts.black_occupied_outposts
            )
            if our_outposts:
                for sq in our_outposts[:4]:
                    st.markdown(f"  · {chess.square_name(sq)}")
            else:
                st.markdown("No occupied outposts.")
        with col2:
            st.markdown(f"**{opp} outposts**")
            opp_outposts = (
                facts.black_occupied_outposts
                if attacker == chess.WHITE
                else facts.white_occupied_outposts
            )
            if opp_outposts:
                for sq in opp_outposts[:4]:
                    st.markdown(f"  · {chess.square_name(sq)}")
            else:
                st.markdown("No occupied outposts.")

        our_mob = facts.white_mobility if attacker == chess.WHITE else facts.black_mobility
        total_mob = sum(our_mob.values())
        st.caption(f"{side} total mobility: {total_mob} squares")

    # ── 4. File control ───────────────────────────────────────────────────────
    with st.expander("🏰 File Control"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Open files:** {_fmt_files(facts.open_files)}")
            our_semi = (
                facts.white_semi_open_files
                if attacker == chess.WHITE
                else facts.black_semi_open_files
            )
            st.markdown(f"**{side} semi-open:** {_fmt_files(our_semi)}")
            our_batteries = (
                facts.white_rook_batteries
                if attacker == chess.WHITE
                else facts.black_rook_batteries
            )
            st.markdown(f"**{side} rook batteries:** {_fmt_files(our_batteries)}")
        with col2:
            opp_semi = (
                facts.black_semi_open_files
                if attacker == chess.WHITE
                else facts.white_semi_open_files
            )
            st.markdown(f"**{opp} semi-open:** {_fmt_files(opp_semi)}")
            opp_batteries = (
                facts.black_rook_batteries
                if attacker == chess.WHITE
                else facts.white_rook_batteries
            )
            st.markdown(f"**{opp} rook batteries:** {_fmt_files(opp_batteries)}")
