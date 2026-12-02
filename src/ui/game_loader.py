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
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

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
    "Anderssen vs Kieseritzky (1851, Immortal Game) — K_STORM": _SAMPLES_DIR
    / "1_anderssen_kieseritzky_1851_k_storm.pgn",
    "Petrosian vs Spassky (1966) — Q_EXP": _SAMPLES_DIR / "2_petrosian_spassky_1966_q_exp.pgn",
    "Karpov vs Kasparov (1985 G16) — OUTPOST": _SAMPLES_DIR / "3_karpov_kasparov_1985_outpost.pgn",
    "Morphy vs Duke of Brunswick (1858) — ROOK_FILE": _SAMPLES_DIR
    / "4_morphy_duke_1858_rook_file.pgn",
    "Botvinnik vs Capablanca (1938) — CHAIN_UNDERMINE": _SAMPLES_DIR
    / "5_botvinnik_capablanca_1938_chain.pgn",
    "Fischer vs Spassky (1972, G6) — K_STORM": _SAMPLES_DIR
    / "6_fischer_spassky_1972_g6_k_storm.pgn",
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


MAX_IMPORTED_GAMES = 200


def parse_user_pgn(pgn_text: str) -> tuple[List[chess.pgn.Game], Optional[str]]:
    """Parse user-supplied PGN text into complete, standard-chess games.

    Returns ``(games, error)``. ``error`` is a user-facing message when nothing
    usable was found; games with an illegal or unreadable move are rejected
    rather than reviewed with moves missing.
    """
    if not pgn_text.strip():
        return [], "The PGN is empty."
    handle = io.StringIO(pgn_text)
    games: List[chess.pgn.Game] = []
    problems: List[str] = []
    for number in range(1, MAX_IMPORTED_GAMES + 1):
        try:
            game = chess.pgn.read_game(handle)
        except Exception as exc:  # malformed input should never crash the app
            problems.append(f"game {number}: {exc}")
            break
        if game is None:
            break
        variant = game.headers.get("Variant", "Standard").strip().lower()
        if variant not in ("", "standard", "chess", "from position"):
            problems.append(f"game {number}: variant '{variant}' is not supported")
        elif game.errors:
            problems.append(f"game {number}: {game.errors[0]}")
        elif game.next() is None:
            problems.append(f"game {number}: no moves found")
        else:
            games.append(game)
    if games:
        return games, None
    detail = problems[0] if problems else "no moves found"
    return [], f"Could not read a complete game ({detail}). Check that this is a valid PGN."


def _game_label(game: chess.pgn.Game, index: int) -> str:
    h = game.headers
    return (
        f"{index + 1}. {h.get('White', '?')} vs {h.get('Black', '?')} "
        f"({h.get('Date', '?')}, {h.get('Result', '*')})"
    )


SOURCE_SAMPLES = "Curated Master Match Library"
SOURCE_UPLOAD = "Upload Custom PGN"
SOURCE_PASTE = "Paste PGN"
SOURCE_PLAYED = "Game you just played"

#: Widget keys owned by the loader (kept alive across app modes by ``app.py``).
LOADER_STATE_KEYS = ("src_mode", "sample_choice", "paste_text", "multi_game_choice")
#: Session key holding the PGN of a game played in the app (enables SOURCE_PLAYED).
PLAYED_PGN_KEY = "played_pgn"


def _load_sample(area: Any) -> Optional[chess.pgn.Game]:
    import streamlit as st

    game_keys = list(SAMPLE_GAMES.keys())
    # Pick a random game on each fresh session; stays stable while the user browses.
    if "sample_choice" not in st.session_state:
        st.session_state["sample_choice"] = random.choice(game_keys)

    label = area.selectbox(
        "Select a game",
        game_keys,
        index=game_keys.index(st.session_state["sample_choice"]),
        key="sample_choice",
    )
    path = SAMPLE_GAMES[label]
    if not path.is_file():
        area.error(f"Sample file not found: {path.name}")
        return None
    with open(path, "r", encoding="utf-8") as fh:
        game = load_pgn_text(fh.read())
    if game is None:
        area.error("Could not parse the selected sample game.")
    return game


def _read_user_text(area: Any, mode: str) -> Optional[str]:
    """PGN text from the upload widget or the paste box (``None`` = nothing yet)."""
    if mode == SOURCE_UPLOAD:
        uploaded = area.file_uploader(
            "Upload PGN file (≤ 10 MB)",
            type=["pgn"],
            accept_multiple_files=False,
            key="upload_file",
        )
        if uploaded is None:
            area.info(
                "Upload a `.pgn` file. On Lichess or Chess.com, open a game and use "
                "Share/Export → Download PGN."
            )
            return None
        if uploaded.size > 10 * 1024 * 1024:
            area.error("File is too large (> 10 MB). Please upload a smaller PGN.")
            return None
        return uploaded.getvalue().decode("utf-8", errors="replace")
    text = area.text_area(
        "Paste PGN text",
        height=180,
        key="paste_text",
        placeholder='[White "You"]\n[Black "Opponent"]\n\n1. e4 e5 2. Nf3 Nc6 ...',
    )
    if not text.strip():
        area.info("Paste a game in PGN format, then press Ctrl+Enter.")
        return None
    return text


def render_game_loader(area: Optional[object] = None) -> Optional[chess.pgn.Game]:
    """Render the sidebar game-selection widget and return the active game.

    Sources: the curated sample library, an uploaded ``.pgn`` file, pasted PGN
    text, and (once one exists) the game just played in the app's Play mode.

    Returns ``None`` when no game is selected or the input could not be parsed;
    parse failures are shown with ``error`` in ``area`` (default: the sidebar).
    """
    import streamlit as st  # local import so the module is importable without streamlit

    area = area if area is not None else st.sidebar

    area.markdown("<div class='mc-label'>Game source</div>", unsafe_allow_html=True)
    sources = [SOURCE_SAMPLES, SOURCE_UPLOAD, SOURCE_PASTE]
    played = st.session_state.get(PLAYED_PGN_KEY)
    if played:
        sources.append(SOURCE_PLAYED)
    if st.session_state.get("src_mode") not in sources:
        st.session_state.pop("src_mode", None)
    mode = area.radio(
        "Source",
        sources,
        index=0,
        key="src_mode",
        label_visibility="collapsed",
    )

    if mode == SOURCE_SAMPLES:
        return _load_sample(area)
    pgn_text = str(played) if mode == SOURCE_PLAYED else _read_user_text(area, mode)
    if pgn_text is None:
        return None

    games, error = parse_user_pgn(pgn_text)
    if error:
        area.error(error)
        return None
    if len(games) == 1:
        return games[0]
    if len(games) == MAX_IMPORTED_GAMES:
        area.caption(f"Showing the first {MAX_IMPORTED_GAMES} games in the file.")
    labels = [_game_label(g, i) for i, g in enumerate(games)]
    if st.session_state.get("multi_game_choice") not in labels:
        st.session_state.pop("multi_game_choice", None)
    choice = area.selectbox(f"{len(games)} games found", labels, key="multi_game_choice")
    return games[labels.index(choice)]
