"""MindCheck Annotation Renderer — Streamlit app (Muhammad Ali).

Annotation tool for Member 2. Select a window, pick the plan technique,
and the CSV is saved automatically on every change.

Run:
    streamlit run src/ui/renderer.py
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

# Project root on sys.path so `src.*` imports work when Streamlit runs directly.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import chess
import chess.svg
import pandas as pd
import streamlit as st

from src.ui.game_loader import GameIndex, MoveEntry

# ── Constants ──────────────────────────────────────────────────────────────
ROOT = _ROOT
PGN_PATH       = ROOT / "data" / "raw" / "lichess_elite_subset.pgn"
ANNOTATION_CSV = ROOT / "data" / "annotations" / "raw_annotations_member2.csv"

PLAN_LABELS = ["K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", "NO_PLAN"]
UNLABELLED  = ""

PLAN_COLORS = {
    "K_STORM":         "#e74c3c",
    "Q_EXP":           "#9b59b6",
    "OUTPOST":         "#2ecc71",
    "ROOK_FILE":       "#3498db",
    "CHAIN_UNDERMINE": "#e67e22",
    "NO_PLAN":         "#95a5a6",
    "":                "#555555",
}

CONFIDENCE_OPTIONS = ["", "high", "medium", "low"]

# ── Helpers ────────────────────────────────────────────────────────────────

def svg_to_data_url(svg: str) -> str:
    b64 = base64.b64encode(svg.encode()).decode()
    return f"data:image/svg+xml;base64,{b64}"


def render_board_svg(board: chess.Board,
                     last_move: chess.Move | None = None,
                     size: int = 420) -> str:
    arrows = (
        [chess.svg.Arrow(last_move.from_square, last_move.to_square, color="#f39c12cc")]
        if last_move else []
    )
    return chess.svg.board(
        board,
        arrows=arrows,
        size=size,
        coordinates=True,
        flipped=False,
    )


def label_badge(label: str, size: str = "0.85em") -> str:
    color = PLAN_COLORS.get(label, PLAN_COLORS[""])
    text  = label if label else "unlabelled"
    return (
        f'<span style="background:{color};color:#fff;padding:3px 10px;'
        f'border-radius:4px;font-size:{size};font-weight:bold">{text}</span>'
    )


# ── Data I/O (not cached — file is mutated by this app) ───────────────────

def read_csv() -> pd.DataFrame:
    df = pd.read_csv(ANNOTATION_CSV, dtype=str).fillna("")
    df["ply_index"] = pd.to_numeric(df["ply_index"], errors="coerce").fillna(0).astype(int)
    return df


def save_csv(df: pd.DataFrame) -> None:
    df.to_csv(ANNOTATION_CSV, index=False)


def save_field(df: pd.DataFrame, window_id: str,
               field: str, value: str) -> pd.DataFrame:
    """Update one field for a window_id and persist to disk."""
    df.loc[df["window_id"] == window_id, field] = value
    save_csv(df)
    return df


# ── PGN index (cached for the session lifetime) ───────────────────────────

@st.cache_resource(show_spinner="Indexing PGN — first load only…")
def load_index() -> GameIndex:
    idx = GameIndex(PGN_PATH)
    idx.load()
    return idx


# ── App ───────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="MindCheck Renderer",
        page_icon="♟",
        layout="wide",
    )

    # Keep the DataFrame in session_state so saves survive widget re-runs
    # without re-reading the file on every interaction.
    if "df" not in st.session_state:
        st.session_state.df = read_csv()

    df: pd.DataFrame = st.session_state.df
    idx = load_index()

    # ── Progress banner ────────────────────────────────────────────────
    total      = len(df)
    labelled   = (df["primary_label"] != "").sum()
    pct        = labelled / total if total else 0

    st.title("♟ MindCheck — Annotation Tool (Member 2)")
    prog_col, stat_col = st.columns([4, 1])
    with prog_col:
        st.progress(pct, text=f"Progress: {labelled} / {total} windows labelled")
    with stat_col:
        st.caption(f"{total - labelled} remaining")

    # ── Sidebar: navigation filters ───────────────────────────────────
    with st.sidebar:
        st.header("Navigation")

        show_filter = st.radio(
            "Show",
            ["All", "Unlabelled only", "Labelled only"],
            index=0,
        )
        turn_filter = st.radio("Turn", ["Both", "White", "Black"], horizontal=True)

        st.markdown("---")
        jump_unlabelled = st.button("⏩ Jump to next unlabelled")

    # ── Apply filters ──────────────────────────────────────────────────
    view = df.copy()
    if show_filter == "Unlabelled only":
        view = view[view["primary_label"] == ""]
    elif show_filter == "Labelled only":
        view = view[view["primary_label"] != ""]
    if turn_filter != "Both":
        view = view[view["turn"].str.lower() == turn_filter.lower()]

    if view.empty:
        st.warning("No windows match the current filter.")
        return

    # Jump to next unlabelled: find first unlabelled row in the filtered view
    if jump_unlabelled:
        unlabelled_rows = view[view["primary_label"] == ""]
        if not unlabelled_rows.empty:
            first_wid = unlabelled_rows.iloc[0]["window_id"]
            st.session_state["selected_window"] = first_wid

    # ── Window selector ────────────────────────────────────────────────
    window_ids = view["window_id"].tolist()

    # Restore selection across reruns; fall back to first row
    default_wid = st.session_state.get("selected_window", window_ids[0])
    if default_wid not in window_ids:
        default_wid = window_ids[0]
    default_pos = window_ids.index(default_wid)

    def _fmt(i: int) -> str:
        wid = window_ids[i]
        lbl = view.loc[view["window_id"] == wid, "primary_label"].values[0]
        marker = "✓" if lbl else "·"
        return f"{marker} {wid}  [{lbl or '—'}]"

    # Build a list of positions that are the first window of each unique game
    seen_games: set[str] = set()
    game_first_positions: list[int] = []
    for i, wid in enumerate(window_ids):
        gid = view.loc[view["window_id"] == wid, "game_id"].values[0]
        if gid not in seen_games:
            seen_games.add(gid)
            game_first_positions.append(i)

    # Find which game-slot the current position belongs to
    current_game_slot = 0
    for slot, pos in enumerate(game_first_positions):
        if pos <= default_pos:
            current_game_slot = slot

    nav_col, sel_col = st.columns([1, 5])
    with nav_col:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        if st.button("Next game ➡", use_container_width=True):
            next_slot = (current_game_slot + 1) % len(game_first_positions)
            next_pos  = game_first_positions[next_slot]
            st.session_state["selected_window"] = window_ids[next_pos]
            st.session_state["window_selectbox"] = next_pos
            st.rerun()

    with sel_col:
        chosen_pos = st.selectbox(
            "Window",
            range(len(window_ids)),
            index=default_pos,
            format_func=_fmt,
            key="window_selectbox",
        )

    # Selectbox interaction updates the selection; button already handled via rerun above
    chosen_wid = window_ids[chosen_pos]
    if st.session_state.get("selected_window") != chosen_wid:
        st.session_state["selected_window"] = chosen_wid

    # Always read the row fresh from session_state df (not view, which is a copy)
    row = df[df["window_id"] == chosen_wid].iloc[0]

    game = idx.get_game(row["game_id"])
    if game is None:
        st.error(f"Game not found in PGN: `{row['game_id']}`")
        return

    meta    = idx.game_meta(game)
    moves   = idx.move_list(game)
    ann_ply = int(row["ply_index"])

    if ann_ply > len(moves):
        st.warning(
            f"Annotated ply {ann_ply} exceeds game length ({len(moves)} moves). "
            "The PGN game may not match this annotation — board position will be incorrect."
        )

    # ── Game info bar ──────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns([2, 0.4, 2, 1, 3])
    with c1:
        st.metric("White", meta.white,
                  delta=str(meta.white_elo) if meta.white_elo else None)
    with c2:
        st.markdown(
            "<div style='text-align:center;font-size:1.4em;padding-top:1em'>vs</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.metric("Black", meta.black,
                  delta=str(meta.black_elo) if meta.black_elo else None)
    with c4:
        st.metric("Result", meta.result)
    with c5:
        st.metric("Opening", meta.opening or "—")
        if meta.lichess_url:
            st.markdown(f"[Open on Lichess ↗]({meta.lichess_url})")

    st.markdown("---")

    # ── Board + annotation panel ───────────────────────────────────────
    board_col, ann_col = st.columns([1, 1], gap="large")

    with board_col:
        history_len = len(row["history_moves_san"].split()) if row["history_moves_san"].strip() else 0
        default_ply = max(0, min(ann_ply - history_len, len(moves)))

        ply = st.slider(
            "Ply",
            min_value=0,
            max_value=len(moves),
            value=default_ply,
            key=f"ply_{chosen_wid}",
            help="Starts at the first move of the history window. ★ marks the annotated ply.",
        )
        last_move: chess.Move | None = (
            moves[ply - 1].to_chess_move() if 0 < ply <= len(moves) else None
        )
        board = idx.board_at_ply(game, ply)
        svg   = render_board_svg(board, last_move=last_move)
        st.markdown(
            f'<img src="{svg_to_data_url(svg)}" width="420"/>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Ply **{ply}** / {len(moves)} · "
            f"{'White' if board.turn == chess.WHITE else 'Black'} to move"
        )
        if row["history_moves_san"]:
            st.caption(f"History window: `{row['history_moves_san']}`")

    with ann_col:
        st.subheader("Label this window")

        # ── Primary technique (auto-saves on change) ───────────────
        current_label = row["primary_label"]
        label_options = [""] + PLAN_LABELS   # "" = not yet labelled

        def _on_label_change() -> None:
            new_val = st.session_state[f"label_{chosen_wid}"]
            st.session_state.df = save_field(
                st.session_state.df, chosen_wid, "primary_label", new_val
            )

        st.selectbox(
            "Technique (primary label)",
            options=label_options,
            index=label_options.index(current_label) if current_label in label_options else 0,
            format_func=lambda x: x if x else "— select —",
            key=f"label_{chosen_wid}",
            on_change=_on_label_change,
        )

        # Visual badge for current saved value
        saved_label = df.loc[df["window_id"] == chosen_wid, "primary_label"].values[0]
        st.markdown(
            f"Saved: {label_badge(saved_label)}",
            unsafe_allow_html=True,
        )

        st.markdown("&nbsp;", unsafe_allow_html=True)

        # ── Secondary technique (auto-saves on change) ─────────────
        current_secondary = row["secondary_label"]
        secondary_options = [""] + PLAN_LABELS

        def _on_secondary_change() -> None:
            new_val = st.session_state[f"secondary_{chosen_wid}"]
            st.session_state.df = save_field(
                st.session_state.df, chosen_wid, "secondary_label", new_val
            )

        st.selectbox(
            "Secondary label",
            options=secondary_options,
            index=secondary_options.index(current_secondary)
                  if current_secondary in secondary_options else 0,
            format_func=lambda x: x if x else "— none —",
            key=f"secondary_{chosen_wid}",
            on_change=_on_secondary_change,
        )

        saved_secondary = df.loc[df["window_id"] == chosen_wid, "secondary_label"].values[0]
        if saved_secondary:
            st.markdown(
                f"Saved secondary: {label_badge(saved_secondary)}",
                unsafe_allow_html=True,
            )

        st.markdown("&nbsp;", unsafe_allow_html=True)

        # ── Confidence (auto-saves on change) ──────────────────────
        current_conf = row["confidence"]

        def _on_conf_change() -> None:
            new_val = st.session_state[f"conf_{chosen_wid}"]
            st.session_state.df = save_field(
                st.session_state.df, chosen_wid, "confidence", new_val
            )

        st.selectbox(
            "Confidence",
            options=CONFIDENCE_OPTIONS,
            index=CONFIDENCE_OPTIONS.index(current_conf)
                  if current_conf in CONFIDENCE_OPTIONS else 0,
            format_func=lambda x: x if x else "— select —",
            key=f"conf_{chosen_wid}",
            on_change=_on_conf_change,
        )

        # ── Notes (saves on blur via button) ───────────────────────
        st.markdown("&nbsp;", unsafe_allow_html=True)
        notes_val = st.text_area(
            "Notes",
            value=row["notes"],
            height=80,
            key=f"notes_{chosen_wid}",
            placeholder="Optional free-text notes…",
        )
        if st.button("Save notes", key=f"save_notes_{chosen_wid}"):
            st.session_state.df = save_field(
                st.session_state.df, chosen_wid, "notes", notes_val
            )
            st.success("Notes saved.")

        st.markdown("---")
        st.subheader("Move list")
        _render_move_table(moves, ann_ply, ply)


def _render_move_table(moves: list[MoveEntry], ann_ply: int, cur_ply: int) -> None:
    rows_html = []
    for m in moves:
        move_num = (m.ply + 1) // 2
        side     = "W" if m.ply % 2 == 1 else "B"
        ann_mark = " ★" if m.ply == ann_ply else ""
        cur_mark = " ◀" if m.ply == cur_ply else ""
        bg = "#2a4a2a" if m.ply == cur_ply else ("#1a3a4a" if m.ply == ann_ply else "")
        style = f'style="background:{bg}"' if bg else ""
        rows_html.append(
            f"<tr {style}>"
            f"<td style='color:#888;padding:2px 6px'>{move_num}{side}</td>"
            f"<td style='padding:2px 8px;font-family:monospace'>"
            f"{m.san}{ann_mark}{cur_mark}</td>"
            f"<td style='color:#666;padding:2px 6px;font-size:0.8em'>{m.uci}</td>"
            f"</tr>"
        )
    table = (
        "<div style='max-height:380px;overflow-y:auto'>"
        "<table style='width:100%;border-collapse:collapse'>"
        "<thead><tr>"
        "<th style='text-align:left;padding:4px 6px;border-bottom:1px solid #444'>#</th>"
        "<th style='text-align:left;padding:4px 8px;border-bottom:1px solid #444'>Move</th>"
        "<th style='text-align:left;padding:4px 6px;border-bottom:1px solid #444'>UCI</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )
    st.markdown(table, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
