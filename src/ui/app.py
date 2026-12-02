"""MindCheck Streamlit interactive application (Task 2.4, Subtask 2.4.1).

Entry point:
    streamlit run src/ui/app.py

Layout:
  - Sidebar: game selector, model info, diagnostics.
  - Left column: SVG board with current position.
  - Right column: plan prediction scores, temporal state, explanation.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import chess  # noqa: E402
import chess.pgn  # noqa: E402
import chess.svg  # noqa: E402
import streamlit as st  # noqa: E402

from src.ui.board_view import build_overlay_data, render_svg_board  # noqa: E402
from src.ui.charts import render_plan_badge, render_probability_bars  # noqa: E402
from src.ui.engine_panel import render_engine_panel  # noqa: E402
from src.ui.evidence_view import render_evidence_accordion  # noqa: E402
from src.ui.game_loader import render_game_loader  # noqa: E402
from src.ui.inference_runner import (  # noqa: E402
    InferenceEngine,
    PlyAnalysis,
    get_inference_engine,
    run_full_game_analysis,
)
from src.ui.navigator import render_move_navigator  # noqa: E402
from src.ui.timeline import render_plan_timeline  # noqa: E402

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MindCheck - Chess Plan AI",
    layout="wide",
    page_icon="♟️",
)

# ── Session state initialisation (Subtask 2.4.1) ─────────────────────────────


def _init_state() -> None:
    defaults = {
        "current_ply": 0,
        "game_moves": [],  # list of chess.Move
        "board_positions": [],  # list of chess.Board (position after each ply)
        "board_fens": (),  # tuple of FEN strings for cache key
        "game_metadata": {},  # headers dict
        "game_id": "",  # cache-invalidation key
        "is_playing": False,
        "analysis_cache": {},  # ply -> PlyAnalysis
        "full_analysis": [],  # pre-computed list[PlyAnalysis]
        "analysis_ready": False,
        "last_game_id": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()

# ── Sidebar ───────────────────────────────────────────────────────────────────

game = render_game_loader()

engine: InferenceEngine = get_inference_engine()

# Model status badge
st.sidebar.markdown("---")
st.sidebar.subheader("Model")
if engine.model_available:
    st.sidebar.success("✅ Neural model loaded")
else:
    st.sidebar.error(f"⚠️ {engine.model_error}")
    st.sidebar.caption(
        "Predictions are **rule-engine only** and will not reflect neural inference. "
        "Ensure `models/checkpoints/mindcheck_final.pt` exists."
    )

# Diagnostic badge placeholder (filled per-ply later)
diag_placeholder = st.sidebar.empty()

# ── Load game into session state ──────────────────────────────────────────────

if game is not None:
    h = game.headers
    gid = f"{h.get('White','?')}_{h.get('Black','?')}_{h.get('Date','?')}"

    if gid != st.session_state["last_game_id"]:
        # New game loaded — rebuild positions list
        boards: list[chess.Board] = [game.board()]
        moves: list[chess.Move] = []
        board = game.board()
        for move in game.mainline_moves():
            board = board.copy()
            board.push(move)
            boards.append(board)
            moves.append(move)

        st.session_state["game_moves"] = moves
        st.session_state["board_positions"] = boards
        st.session_state["board_fens"] = tuple(b.fen() for b in boards)
        st.session_state["game_metadata"] = dict(h)
        st.session_state["game_id"] = gid
        st.session_state["current_ply"] = 0
        st.session_state["is_playing"] = False
        st.session_state["full_analysis"] = []
        st.session_state["analysis_ready"] = False
        st.session_state["last_game_id"] = gid

    # Pre-compute full game analysis (cached by game_id)
    if not st.session_state["analysis_ready"] and len(st.session_state["board_fens"]) > 1:
        try:
            analysis_list = run_full_game_analysis(
                engine,
                st.session_state["game_id"],
                st.session_state["board_fens"],
            )
            st.session_state["full_analysis"] = analysis_list
            st.session_state["analysis_ready"] = True
        except Exception as exc:
            st.warning(f"Analysis pre-computation failed: {exc}")

# ── Main layout ───────────────────────────────────────────────────────────────

st.title("♟️ MindCheck: History-Aware Chess Plan Recognition")

if game is None:
    st.info("Select a game from the sidebar to begin.")
    st.stop()

# Gather state
boards = st.session_state["board_positions"]
moves = st.session_state["game_moves"]
meta = st.session_state["game_metadata"]
current_ply = int(st.session_state["current_ply"])
total_plies = len(moves)

# Build MoveEntry list for the navigator display label
from src.ui.game_loader import MoveEntry  # noqa: E402

move_entries: list[MoveEntry] = []
_b = game.board()
for _m in game.mainline_moves():
    _san = _b.san(_m)
    _b.push(_m)
    move_entries.append(MoveEntry(ply=_b.ply(), san=_san, uci=_m.uci(), fen=_b.fen()))

# ── Game metadata banner ──────────────────────────────────────────────────────

col_white, col_vs, col_black, col_event = st.columns([2, 0.5, 2, 3])
with col_white:
    elo_w = meta.get("WhiteElo", "")
    st.metric(
        "White", meta.get("White", "?"), delta=f"Elo {elo_w}" if elo_w else None, delta_color="off"
    )
with col_vs:
    st.markdown(
        "<div style='text-align:center;font-size:1.4em;padding-top:0.5em'>vs</div>",
        unsafe_allow_html=True,
    )
with col_black:
    elo_b = meta.get("BlackElo", "")
    st.metric(
        "Black", meta.get("Black", "?"), delta=f"Elo {elo_b}" if elo_b else None, delta_color="off"
    )
with col_event:
    st.caption(
        f"**{meta.get('Event', '?')}** · {meta.get('Date', '?')}  \n"
        f"Result: **{meta.get('Result', '*')}** · "
        f"{meta.get('Opening', meta.get('ECO', ''))}"
    )

st.divider()

# ── Navigator ─────────────────────────────────────────────────────────────────

render_move_navigator(total_plies, move_entries)

st.divider()

# ── Main tabs ────────────────────────────────────────────────────────────────

tab_board, tab_analysis, tab_engine = st.tabs(
    [
        "♟ Board & Timeline",
        "📊 Plan Analysis",
        "🔍 Engine Counterplay",
    ]
)

col_board = tab_board
col_analysis = tab_analysis

# Current board
current_board = boards[min(current_ply, len(boards) - 1)]

with col_board:
    st.subheader("Board")

    # Build overlay data when analysis is ready
    _pa_board: PlyAnalysis | None = None
    if st.session_state["analysis_ready"] and current_ply > 0:
        _fa = st.session_state["full_analysis"]
        _idx = current_ply - 1
        if _idx < len(_fa):
            _pa_board = _fa[_idx]

    lastmove = moves[current_ply - 1] if current_ply > 0 else None
    history_moves = [moves[i] for i in range(max(0, current_ply - 4), current_ply)]

    # Board flip toggle
    flipped = st.checkbox("Flip board (Black's perspective)", value=False)

    if _pa_board is not None:
        from src.rules.fact_extractor import ChessFactExtractor

        _extractor = ChessFactExtractor()
        _facts = _extractor.extract_facts(current_board, ply_index=current_ply)
        _arrows, _fills = build_overlay_data(
            current_board,
            history_moves,
            active_plan=_pa_board.fused.predicted_class,
            facts=_facts,
            attacker=_pa_board.color,
        )
        render_svg_board(
            current_board,
            last_move=lastmove,
            history_moves=history_moves,
            highlight_squares=_fills,
            flipped=flipped,
            size=420,
        )
    else:
        render_svg_board(
            current_board,
            last_move=lastmove,
            history_moves=history_moves,
            flipped=flipped,
            size=420,
        )

    # FEN display (collapsed)
    with st.expander("FEN", expanded=False):
        st.code(current_board.fen(), language=None)

    # Timeline (whole-game plan evolution)
    if st.session_state["analysis_ready"] and st.session_state["full_analysis"]:
        st.subheader("Plan Timeline")
        render_plan_timeline(
            st.session_state["full_analysis"],
            current_ply=max(0, current_ply - 1),
        )

# Analysis
with col_analysis:
    st.subheader("Plan Analysis")

    if current_ply == 0:
        st.info("Navigate to any move to see plan analysis.")
    elif not st.session_state["analysis_ready"]:
        st.info("Computing analysis…")
    else:
        full_analysis: list[PlyAnalysis] = st.session_state["full_analysis"]
        idx = current_ply - 1  # analysis list is 0-indexed, ply 1 → index 0

        if idx < len(full_analysis):
            pa: PlyAnalysis = full_analysis[idx]

            # Update diagnostic badge
            if pa.model_available:
                diag_placeholder.caption(f"⚡ {pa.inference_ms:.1f} ms/ply · Neural")
            else:
                diag_placeholder.caption(f"⚡ {pa.inference_ms:.1f} ms/ply · Rules only")

            if pa.error:
                st.warning(f"Inference error: {pa.error}")

            # ── Prediction badge (rich) ───────────────────────────────────
            side_name = "White" if pa.color == chess.WHITE else "Black"
            st.caption(f"Side to move: **{side_name}**")

            # Detect hysteresis / transitioning state
            active_state = pa.white_state if pa.color == chess.WHITE else pa.black_state
            is_transitioning = (
                active_state.consecutive_plies_active is not None
                and active_state.consecutive_plies_active < 2
                and pa.fused.predicted_class != "NO_PLAN"
                and not pa.fused.is_abstained
            )

            render_plan_badge(
                pa.fused.predicted_class,
                is_abstained=pa.fused.is_abstained,
                is_transitioning=is_transitioning,
            )
            st.markdown("")

            # ── Probability bar chart ─────────────────────────────────────
            render_probability_bars(
                hybrid_scores=pa.fused.hybrid_scores,
                predicted_class=pa.fused.predicted_class,
                is_abstained=pa.fused.is_abstained,
            )

            # ── Evidence accordion ────────────────────────────────────────
            st.divider()
            from src.rules.fact_extractor import ChessFactExtractor as _FE2

            _facts2 = _FE2().extract_facts(current_board, ply_index=current_ply)
            render_evidence_accordion(
                facts=_facts2,
                explanation=pa.explanation,
                attacker=pa.color,
            )

            # ── Temporal state ────────────────────────────────────────────
            st.divider()
            st.caption("**Temporal Plan State**")
            tc1, tc2 = st.columns(2)
            with tc1:
                ws = pa.white_state
                st.markdown(f"**White:** {ws.active_plan}")
                if ws.active_plan != "NO_PLAN":
                    st.caption(
                        f"Since ply {ws.onset_ply} · {ws.consecutive_plies_active} consecutive"
                    )
            with tc2:
                bs = pa.black_state
                st.markdown(f"**Black:** {bs.active_plan}")
                if bs.active_plan != "NO_PLAN":
                    st.caption(
                        f"Since ply {bs.onset_ply} · {bs.consecutive_plies_active} consecutive"
                    )

        else:
            st.info(f"No analysis for ply {current_ply}.")

# ── Tab 3: Engine Counterplay ─────────────────────────────────────────────────

with tab_engine:
    if current_ply == 0:
        st.info("Navigate to any move to see engine counterplay suggestions.")
    else:
        current_board_engine = boards[min(current_ply, len(boards) - 1)]

        # Determine attacker from analysis if available
        if st.session_state["analysis_ready"] and st.session_state["full_analysis"]:
            _fa_eng = st.session_state["full_analysis"]
            _idx_eng = current_ply - 1
            if _idx_eng < len(_fa_eng):
                _pa_eng = _fa_eng[_idx_eng]
                _detected_plan = _pa_eng.fused.predicted_class
                _attacker_color = _pa_eng.color
            else:
                _detected_plan = "NO_PLAN"
                _attacker_color = chess.WHITE
        else:
            _detected_plan = "NO_PLAN"
            _attacker_color = chess.WHITE

        render_engine_panel(
            board=current_board_engine,
            detected_plan=_detected_plan,
            attacker_color=_attacker_color,
        )
