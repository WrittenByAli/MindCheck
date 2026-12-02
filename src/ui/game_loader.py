"""Annotation-aware game loader for the MindCheck renderer (Muhammad Ali).

Provides three things:
  1. ``GameIndex`` – build once at startup, maps every ``game_id`` that appears
     in an annotation CSV to its full ``chess.pgn.Game`` object.
  2. ``render_game_loader`` – Streamlit sidebar widget: curated library
     dropdown **or** custom PGN file uploader (Subtask 2.4.2).
  3. ``SAMPLE_GAMES`` – ordered dict of display-name -> Path for the five
     bundled classic games in ``data/samples/``.
  2. Helper functions to replay a game to any ply and return the metadata a
     board renderer needs (move list, headers, board at ply).

Usage
-----
    from src.ui.game_loader import GameIndex

    idx = GameIndex("data/raw/lichess_elite_subset.pgn")
    idx.load()                            # streams PGN once; ~1–2 s for 3 000 games

    game   = idx.get_game("damithk_Viti77_2025.11.01_-")
    board  = idx.board_at_ply(game, ply=21)
    moves  = idx.move_list(game)          # list of (ply, san, uci) triples
    meta   = idx.game_meta(game)          # headers dict for display
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import chess
import chess.pgn

from src.data.window_extractor import default_game_id

__all__ = [
    "GameIndex",
    "MoveEntry",
    "GameMeta",
    "SAMPLE_GAMES",
    "render_game_loader",
    "load_pgn_text",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MoveEntry:
    """One move in a game's mainline.

    Attributes:
        ply:  Half-move number *after* this move is played (1-indexed).
        san:  Standard Algebraic Notation, e.g. ``"Nf3"``.
        uci:  UCI string, e.g. ``"g1f3"``.
        fen:  FEN of the board *after* this move.
    """

    ply: int
    san: str
    uci: str
    fen: str

    def to_chess_move(self) -> chess.Move:
        """Return a ``chess.Move`` parsed from the stored UCI string."""
        return chess.Move.from_uci(self.uci)


@dataclass(frozen=True)
class GameMeta:
    """Display-ready metadata extracted from PGN headers."""

    game_id: str
    white: str
    black: str
    white_elo: Optional[int]
    black_elo: Optional[int]
    date: str
    event: str
    result: str
    opening: str
    lichess_url: str


class GameIndex:
    """Index all games in a PGN file by their derived ``game_id``.

    The index is built lazily on the first call to :meth:`load` (or
    :meth:`get_game`) and is kept in memory for the lifetime of the object.
    Subsequent look-ups are O(1) dict accesses.

    Args:
        pgn_path: Path to the ``.pgn`` file (plain or compressed: ``.gz``,
            ``.bz2``, ``.zst`` are forwarded to
            :class:`~src.data.pgn_parser.StreamingPGNParser`'s opener).
    """

    def __init__(self, pgn_path: str | Path) -> None:
        self._pgn_path = Path(pgn_path)
        self._index: dict[str, chess.pgn.Game] = {}
        self._loaded = False

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        """Stream the PGN file and build the in-memory index.

        Safe to call multiple times; subsequent calls are no-ops.
        """
        if self._loaded:
            return
        logger.info("Building game index from %s …", self._pgn_path)
        count = 0
        for game in self._iter_pgn():
            gid = default_game_id(game)
            if gid in self._index:
                logger.debug("Duplicate game_id %s — keeping first occurrence.", gid)
            else:
                self._index[gid] = game
                count += 1
        self._loaded = True
        logger.info("Game index ready: %d unique games.", count)

    def get_game(self, game_id: str) -> Optional[chess.pgn.Game]:
        """Return the ``chess.pgn.Game`` for *game_id*, or ``None`` if not found.

        Triggers :meth:`load` automatically on the first call.
        """
        if not self._loaded:
            self.load()
        return self._index.get(game_id)

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, game_id: str) -> bool:
        if not self._loaded:
            self.load()
        return game_id in self._index

    # ------------------------------------------------------------------ #
    # Renderer helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def board_at_ply(game: chess.pgn.Game, ply: int) -> chess.Board:
        """Return a *copy* of the board after *ply* half-moves have been played.

        ``ply=0`` returns the starting position.  Requesting a ply beyond the
        end of the game returns the final position.
        """
        board = game.board()
        for i, move in enumerate(game.mainline_moves()):
            if i >= ply:
                break
            board.push(move)
        return board

    @staticmethod
    def move_list(game: chess.pgn.Game) -> List[MoveEntry]:
        """Return every mainline move as a list of :class:`MoveEntry` objects.

        The list is 0-indexed; ``moves[i].ply == i + 1``.
        """
        entries: List[MoveEntry] = []
        board = game.board()
        for move in game.mainline_moves():
            san = board.san(move)
            board.push(move)
            entries.append(
                MoveEntry(
                    ply=board.ply(),
                    san=san,
                    uci=move.uci(),
                    fen=board.fen(),
                )
            )
        return entries

    @staticmethod
    def game_meta(game: chess.pgn.Game) -> GameMeta:
        """Extract display-ready metadata from a game's PGN headers."""
        h = game.headers

        def elo(key: str) -> Optional[int]:
            raw = h.get(key)
            if raw is None:
                return None
            try:
                return int(raw)
            except (TypeError, ValueError):
                return None

        return GameMeta(
            game_id=default_game_id(game),
            white=h.get("White", "?"),
            black=h.get("Black", "?"),
            white_elo=elo("WhiteElo"),
            black_elo=elo("BlackElo"),
            date=h.get("Date", "?"),
            event=h.get("Event", "?"),
            result=h.get("Result", "*"),
            opening=h.get("Opening", ""),
            lichess_url=h.get("LichessURL", ""),
        )

    # ------------------------------------------------------------------ #
    # Annotation CSV helpers                                               #
    # ------------------------------------------------------------------ #

    def games_for_annotations(
        self, annotation_csv: str | Path
    ) -> Iterator[tuple[dict, chess.pgn.Game]]:
        """Yield ``(row_dict, game)`` pairs for every annotated row whose game
        is present in the index.

        Rows whose ``game_id`` is missing from the PGN are logged and skipped.

        Args:
            annotation_csv: Path to an annotation CSV that has at least a
                ``game_id`` column (the format produced by the labelling tool).
        """
        import csv

        if not self._loaded:
            self.load()

        with open(annotation_csv, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                gid = row.get("game_id", "")
                game = self._index.get(gid)
                if game is None:
                    logger.warning("game_id not found in PGN index: %s", gid)
                    continue
                yield row, game

    # ------------------------------------------------------------------ #
    # Internal                                                             #
    # ------------------------------------------------------------------ #

    def _iter_pgn(self) -> Iterator[chess.pgn.Game]:
        """Stream raw (unfiltered) games from the PGN file."""
        path = self._pgn_path
        if not path.is_file():
            raise FileNotFoundError(f"PGN not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".zst":
            import io

            import zstandard

            raw = path.open("rb")
            reader = zstandard.ZstdDecompressor().stream_reader(raw)
            handle = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            try:
                yield from self._read_handle(handle)
            finally:
                handle.close()
                reader.close()
                raw.close()
        elif suffix == ".bz2":
            import bz2

            with bz2.open(path, "rt", encoding="utf-8", errors="replace") as h:
                yield from self._read_handle(h)
        elif suffix == ".gz":
            import gzip

            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as h:
                yield from self._read_handle(h)
        else:
            with path.open("rt", encoding="utf-8", errors="replace") as h:
                yield from self._read_handle(h)

    @staticmethod
    def _read_handle(handle) -> Iterator[chess.pgn.Game]:
        while True:
            try:
                game = chess.pgn.read_game(handle)
            except (ValueError, RuntimeError) as exc:
                logger.warning("PGN read error — stopping stream: %s", exc)
                break
            if game is None:
                break
            yield game


# ── Streamlit sidebar helpers (Subtask 2.4.2) ────────────────────────────────

_SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"

SAMPLE_GAMES: Dict[str, Path] = {
    "Fischer vs Larsen (1958) — K_STORM": _SAMPLES_DIR / "1_fischer_larsen_1958_k_storm.pgn",
    "Petrosian vs Spassky (1966) — Q_EXP": _SAMPLES_DIR / "2_petrosian_spassky_1966_q_exp.pgn",
    "Kasparov vs Karpov (1985 G16) — OUTPOST": _SAMPLES_DIR / "3_kasparov_karpov_1985_outpost.pgn",
    "Morphy vs Duke of Brunswick (1858) — ROOK_FILE": _SAMPLES_DIR
    / "4_morphy_duke_1858_rook_file.pgn",
    "Botvinnik vs Capablanca (1938) — CHAIN_UNDERMINE": _SAMPLES_DIR
    / "5_botvinnik_capablanca_1938_chain.pgn",
}


def load_pgn_text(pgn_text: str) -> Optional[chess.pgn.Game]:
    """Parse a PGN string and return the first game, or ``None`` on parse error."""
    handle = io.StringIO(pgn_text)
    try:
        game = chess.pgn.read_game(handle)
    except Exception as exc:
        logger.warning("PGN parse error: %s", exc)
        return None
    if game is None:
        return None
    if game.errors:
        logger.warning(
            "PGN game has %d parse error(s); some moves may be missing.", len(game.errors)
        )
    return game


def render_game_loader() -> Optional[chess.pgn.Game]:
    """Render the sidebar game-selection widget and return the active game.

    Two modes:
    - **Curated Master Match Library** – dropdown over :data:`SAMPLE_GAMES`.
    - **Upload Custom PGN** – ``st.file_uploader`` accepting ``.pgn`` files.

    Returns ``None`` when no game is selected or the upload could not be parsed.
    Shows an inline error/warning via ``st.sidebar.error`` on parse failure.
    """
    import streamlit as st  # local import so the module is importable without streamlit

    st.sidebar.header("♟️ Game Selection")
    mode = st.sidebar.radio(
        "Source",
        ["Curated Master Match Library", "Upload Custom PGN"],
        index=0,
        label_visibility="collapsed",
    )

    if mode == "Curated Master Match Library":
        label = st.sidebar.selectbox(
            "Select a game",
            list(SAMPLE_GAMES.keys()),
            index=0,
        )
        path = SAMPLE_GAMES[label]
        if not path.is_file():
            st.sidebar.error(f"Sample file not found: {path.name}")
            return None
        with open(path, "r", encoding="utf-8") as fh:
            pgn_text = fh.read()
        game = load_pgn_text(pgn_text)
        if game is None:
            st.sidebar.error("Could not parse the selected sample game.")
            return None
        return game

    # Upload mode
    uploaded = st.sidebar.file_uploader(
        "Upload PGN file (≤ 10 MB)",
        type=["pgn"],
        accept_multiple_files=False,
    )
    if uploaded is None:
        st.sidebar.info("Upload a `.pgn` file to begin.")
        return None

    if uploaded.size > 10 * 1024 * 1024:
        st.sidebar.error("File is too large (> 10 MB). Please upload a smaller PGN.")
        return None

    pgn_text = uploaded.read().decode("utf-8", errors="replace")
    if not pgn_text.strip():
        st.sidebar.error("Uploaded file is empty.")
        return None

    game = load_pgn_text(pgn_text)
    if game is None:
        st.sidebar.error("Could not parse the uploaded PGN. Check that it is a valid PGN file.")
        return None

    if game.errors:
        st.sidebar.warning(
            f"PGN parsed with {len(game.errors)} error(s); "
            "some moves near the error may be missing."
        )

    return game
