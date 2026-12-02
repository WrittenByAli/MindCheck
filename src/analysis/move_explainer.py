"""Deterministic, template-based explanation of a single chess move.

Every sentence is produced from a fact that is verified on the board with
python-chess bitboards (CLAUDE.md): squares, pieces, files and engine numbers.
The module never claims to know why a player chose a move — it says "the knight
on c7 attacks the rook on a8", never "White wants to win the rook".

Vocabulary used in the facts
----------------------------
* **attacks** — the square is in the piece's attack set (``board.attacks``);
  this is *not* the same as having a legal move there (a pinned piece still
  "attacks" squares it may not legally move to).  Forks and threats are not
  reported for a moved piece that is itself absolutely pinned.
* **can be captured** — the opponent has a *legal* capture of that piece on
  the next move (``generate_legal_captures``).
* **defended** — at least one friendly piece attacks the square (the king only
  counts when it is the sole attacker of a square attacked once).

Themes (technique tags): ``fork``, ``pin``, ``discovered_attack``, ``check``,
``checkmate``, ``stalemate``, ``threat``, ``hanging_piece``, ``sacrifice``,
``capture``, ``castling``, ``king_safety``, ``promotion``, ``en_passant``,
``open_file``, ``outpost``, ``passed_pawn``, ``pawn_structure``,
``development``, ``center_control``.

Not detected (by design, to avoid unverifiable claims): skewers, relative pins
(to a non-king piece), overloading/deflection/decoys, zwischenzug, full static
exchange evaluation, and any strategic "plan" attribution.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

import chess

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.engine import PositionEval  # noqa: E402
from src.rules.fact_extractor import ChessFactExtractor, ExtractedBoardFacts  # noqa: E402

__all__ = ["MoveExplanation", "explain_move", "PIECE_VALUES", "THEME_TIPS"]

# Conventional piece values in pawns; the king is "infinite" for comparisons.
PIECE_VALUES: Dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
OPENING_FULLMOVES = 12  # "development" is only reported up to this move number
CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
_CENTER_MASK = chess.SquareSet(CENTER_SQUARES).mask
_SIDE = {chess.WHITE: "White", chess.BLACK: "Black"}
_COLOR_ADJ = {chess.WHITE: "white", chess.BLACK: "black"}
_FILES = "abcdefgh"
_BAD_CLASSES = ("mistake", "blunder")

# Headline priority: the first theme in this list that has a fact wins.
_HEADLINE_PRIORITY = (
    "checkmate",
    "missed_mate",
    "stalemate",
    "fork",
    "pin",
    "discovered_attack",
    "sacrifice",
    "hanging_piece",
    "promotion",
    "check",
    "castling",
    "threat",
    "outpost",
    "passed_pawn",
    "open_file",
    "capture",
)

CLASS_PHRASE: Dict[str, str] = {
    "best": "the best move",
    "excellent": "an excellent move",
    "good": "a good move",
    "inaccuracy": "an inaccuracy",
    "mistake": "a mistake",
    "blunder": "a blunder",
}

# General chess principles (not claims about the player).
CLASS_TIPS: Dict[str, str] = {
    "missed_mate": "When the enemy king is exposed, check every forcing move (checks first) "
    "before anything else: a forced mate ends the game.",
    "blunder": "Before each move, list your opponent's checks, captures and threats in "
    "reply; most blunders allow one of them.",
    "mistake": "In sharp positions compare two or three candidate moves before committing "
    "instead of playing the first plausible one.",
    "inaccuracy": "Small inaccuracies add up; look for the move that improves your "
    "least active piece or removes a weakness.",
    "good": "Solid moves keep the balance; the strongest moves usually create a threat "
    "or improve a piece at the same time.",
    "excellent": "Moves that keep the evaluation stable usually combine piece activity "
    "with king safety.",
    "best": "Matching the engine's first choice often comes from checking forcing moves "
    "and then the most active piece improvements.",
}
THEME_TIPS: Dict[str, str] = {
    "fork": "A fork attacks two targets at once; the opponent can usually save only one.",
    "pin": "A piece pinned to its king cannot legally move off the line; adding attackers "
    "on a pinned piece often wins it.",
    "discovered_attack": "Moving a piece off a line can unmask an attack by the piece "
    "behind it: two threats from one move.",
    "sacrifice": "Material offered must be paid back by tempo, attack or structure; check "
    "the concrete follow-up.",
    "hanging_piece": "Undefended pieces are tactical targets; keep pieces protected or "
    "out of reach of cheaper attackers.",
    "promotion": "A pawn reaching the last rank usually becomes a queen; passed pawns "
    "grow stronger as pieces come off.",
    "checkmate": "Checkmate ends the game regardless of material.",
    "stalemate": "When far ahead, make sure the opponent always has a legal move.",
    "check": "Checks are forcing; they limit the opponent's replies.",
    "castling": "Castling tucks the king behind pawns and connects the rooks.",
    "threat": "Attacking an undefended or more valuable piece forces a reaction and " "gains time.",
    "outpost": "A knight on an outpost (defended by a pawn, unattackable by enemy pawns) "
    "is often as strong as a rook.",
    "passed_pawn": "Passed pawns must be pushed; rooks belong behind them.",
    "open_file": "Rooks are strongest on open and half-open files.",
    "pawn_structure": "Doubled and isolated pawns are long-term weaknesses that pieces can "
    "target.",
    "development": "In the opening, develop knights and bishops before moving the same "
    "piece twice.",
    "center_control": "Pieces and pawns that control the centre restrict the opponent and "
    "can switch flanks quickly.",
    "king_safety": "Every pawn move in front of your own king creates squares the opponent "
    "can use.",
}
_GENERIC_TIP = "Before each move, check what your opponent's last move changed: new attacks, "
_GENERIC_TIP += "open lines and undefended pieces."


# ── Output ───────────────────────────────────────────────────────────────────


@dataclass
class MoveExplanation:
    """Grounded explanation of one move.

    Attributes:
        headline: One sentence summarising the most important verified fact.
        facts: Short grounded sentences (squares, pieces, files, engine numbers).
        themes: Technique tags in detection order (deduplicated).
        tip: A general chess principle keyed to the classification/theme.
        classification: Move-quality label when supplied by the review.
        engine_note: The engine-comparison sentence, if evaluations were given.
    """

    headline: str
    facts: List[str] = field(default_factory=list)
    themes: List[str] = field(default_factory=list)
    tip: str = ""
    classification: Optional[str] = None
    engine_note: Optional[str] = None


class _Risk(NamedTuple):
    attacker_sq: int
    loss: int
    defended: bool


@dataclass
class _Ctx:
    before: chess.Board
    after: chess.Board
    move: chess.Move
    san: str
    mover: chess.Color
    piece: chess.Piece
    landed: chess.Piece
    captured: Optional[chess.Piece]
    captured_sq: Optional[int]
    is_castle: bool
    entries: List[Tuple[str, Tuple[str, ...]]] = field(default_factory=list)

    @property
    def opp(self) -> chess.Color:
        return not self.mover

    def add(self, fact: str, *themes: str) -> None:
        self.entries.append((fact, themes))

    def has(self, theme: str) -> bool:
        return any(theme in th for _, th in self.entries)


# ── Naming helpers ───────────────────────────────────────────────────────────


def _pname(piece_type: int) -> str:
    return chess.piece_name(piece_type)


def _desc(board: chess.Board, sq: int) -> str:
    """'the black knight on c6' for the piece on ``sq``."""
    p = board.piece_at(sq)
    if p is None:
        return f"the square {chess.square_name(sq)}"
    return f"the {_COLOR_ADJ[p.color]} {_pname(p.piece_type)} on {chess.square_name(sq)}"


def _short(board: chess.Board, sq: int) -> str:
    """'the knight on c6' (colour omitted)."""
    p = board.piece_at(sq)
    name = _pname(p.piece_type) if p else "piece"
    return f"the {name} on {chess.square_name(sq)}"


def _join(items: List[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _val(piece: Optional[chess.Piece]) -> int:
    return PIECE_VALUES[piece.piece_type] if piece else 0


def _file_list(files: List[int]) -> str:
    return _join([f"{_FILES[f]}-" for f in files[:-1]] + [f"{_FILES[files[-1]]}-file"])


# ── Board predicates ─────────────────────────────────────────────────────────


def _defended(board: chess.Board, sq: int, color: chess.Color) -> bool:
    """True if ``color`` has a piece attacking ``sq`` that could recapture."""
    defenders = board.attackers_mask(color, sq)
    if not defenders:
        return False
    king = board.king(color)
    only_king = king is not None and defenders == chess.BB_SQUARES[king]
    if only_king:
        # A king may only recapture when no other enemy piece covers the square.
        return chess.popcount(board.attackers_mask(not color, sq)) <= 1
    return True


def _capture_risk(board: chess.Board, sq: int) -> Optional[_Risk]:
    """Material the side *not* to move stands to lose on ``sq`` next move.

    ``board.turn`` must be the capturing side.  Uses legal captures only and
    a one-step exchange (piece value minus cheapest capturer if defended).
    """
    piece = board.piece_at(sq)
    if piece is None or piece.piece_type == chess.KING or piece.color == board.turn:
        return None
    capturers = {
        m.from_square for m in board.generate_legal_captures(chess.BB_ALL, chess.BB_SQUARES[sq])
    }
    if not capturers:
        return None
    cheapest = min(capturers, key=lambda s: _val(board.piece_at(s)))
    defended = _defended(board, sq, piece.color)
    loss = _val(piece) - (_val(board.piece_at(cheapest)) if defended else 0)
    if loss <= 0:
        return None
    return _Risk(cheapest, loss, defended)


def _pinner(board: chess.Board, pinned_sq: int) -> Optional[int]:
    """Square of the enemy slider pinning ``pinned_sq`` to its king, if any."""
    color = board.color_at(pinned_sq)
    if color is None:
        return None
    king = board.king(color)
    if king is None:
        return None
    ray = chess.BB_RAYS[king][pinned_sq]
    for s in chess.scan_forward(ray & board.occupied_co[not color]):
        pt = board.piece_type_at(s)
        straight = chess.square_file(s) == chess.square_file(king) or chess.square_rank(
            s
        ) == chess.square_rank(king)
        fits = pt == chess.QUEEN or (pt == chess.ROOK if straight else pt == chess.BISHOP)
        if fits and chess.between(s, king) & board.occupied == chess.BB_SQUARES[pinned_sq]:
            return s
    return None


def _passed_pawns(board: chess.Board, color: chess.Color) -> Set[int]:
    enemy = board.pieces_mask(chess.PAWN, not color)
    out: Set[int] = set()
    for sq in chess.scan_forward(board.pieces_mask(chess.PAWN, color)):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        ahead = range(r + 1, 8) if color == chess.WHITE else range(0, r)
        mask = 0
        for ff in (f - 1, f, f + 1):
            if 0 <= ff <= 7:
                for rr in ahead:
                    mask |= chess.BB_SQUARES[chess.square(ff, rr)]
        if not enemy & mask:
            out.add(sq)
    return out


def _doubled_files(board: chess.Board, color: chess.Color) -> Set[int]:
    pawns = board.pieces_mask(chess.PAWN, color)
    return {f for f in range(8) if chess.popcount(pawns & chess.BB_FILES[f]) >= 2}


def _isolated_pawns(board: chess.Board, color: chess.Color) -> Set[int]:
    pawns = board.pieces_mask(chess.PAWN, color)
    out: Set[int] = set()
    for sq in chess.scan_forward(pawns):
        f = chess.square_file(sq)
        neighbours = 0
        for ff in (f - 1, f + 1):
            if 0 <= ff <= 7:
                neighbours |= pawns & chess.BB_FILES[ff]
        if not neighbours:
            out.add(sq)
    return out


# ── Detectors: move basics ───────────────────────────────────────────────────


def _castle_fact(ctx: _Ctx) -> None:
    side = "kingside" if chess.square_file(ctx.move.to_square) == 6 else "queenside"
    rank = 0 if ctx.mover == chess.WHITE else 7
    rook_from = chess.square(7 if side == "kingside" else 0, rank)
    rook_to = chess.square(5 if side == "kingside" else 3, rank)
    ctx.add(
        f"{_SIDE[ctx.mover]} castles {side}: king {chess.square_name(ctx.move.from_square)}"
        f"-{chess.square_name(ctx.move.to_square)}, rook {chess.square_name(rook_from)}"
        f"-{chess.square_name(rook_to)}.",
        "castling",
        "king_safety",
    )


def _basic_facts(ctx: _Ctx) -> None:
    """What moved, captures, castling, promotion and en passant."""
    if ctx.is_castle:
        _castle_fact(ctx)
        return
    frm = chess.square_name(ctx.move.from_square)
    to = chess.square_name(ctx.move.to_square)
    who = f"{_SIDE[ctx.mover]}'s {_pname(ctx.piece.piece_type)}"
    if ctx.captured is not None and ctx.captured_sq is not None:
        victim = f"the {_COLOR_ADJ[ctx.opp]} {_pname(ctx.captured.piece_type)}"
        if ctx.before.is_en_passant(ctx.move):
            ctx.add(
                f"{who} on {frm} captures {victim} on {chess.square_name(ctx.captured_sq)} "
                f"en passant, landing on {to}.",
                "capture",
                "en_passant",
            )
        else:
            ctx.add(f"{who} on {frm} captures {victim} on {to}.", "capture")
    else:
        ctx.add(f"{who} moves from {frm} to {to}.")
    if ctx.move.promotion:
        extra = "" if ctx.move.promotion == chess.QUEEN else " (an under-promotion)"
        ctx.add(f"The pawn promotes to a {_pname(ctx.move.promotion)} on {to}{extra}.", "promotion")


def _moved_squares(ctx: _Ctx) -> int:
    mask = chess.BB_SQUARES[ctx.move.to_square]
    if ctx.is_castle:
        rank = chess.square_rank(ctx.move.to_square)
        rook_file = 5 if chess.square_file(ctx.move.to_square) == 6 else 3
        mask |= chess.BB_SQUARES[chess.square(rook_file, rank)]
    return mask


def _check_facts(ctx: _Ctx) -> None:
    after = ctx.after
    if after.is_checkmate():
        ctx.add(f"This is checkmate: {_SIDE[ctx.opp]} is in check with no legal move.", "checkmate")
    elif after.is_stalemate():
        ctx.add(
            f"The position is stalemate: {_SIDE[ctx.opp]} has no legal move and is not in check.",
            "stalemate",
        )
    if not after.is_check():
        return
    checkers = list(after.checkers())
    names = [_short(after, s) for s in checkers]
    discovered = [s for s in checkers if not chess.BB_SQUARES[s] & _moved_squares(ctx)]
    if len(checkers) >= 2:
        ctx.add(f"Double check from {_join(names)}: only a king move is legal.", "check")
    elif discovered:
        ctx.add(
            f"Discovered check: moving off {chess.square_name(ctx.move.from_square)} uncovers "
            f"{names[0]}, which now gives check.",
            "check",
            "discovered_attack",
        )
    elif not after.is_checkmate():
        ctx.add(f"{names[0].capitalize()} gives check.", "check")


# ── Detectors: tactics ───────────────────────────────────────────────────────


def _is_target(
    board: chess.Board, target: int, attacker_value: int, allow_pawns: bool = True
) -> bool:
    """King, a more valuable piece, or an undefended piece (pawns optional)."""
    piece = board.piece_at(target)
    if piece is None:
        return False
    if piece.piece_type == chess.KING or _val(piece) > attacker_value:
        return True
    if piece.piece_type == chess.PAWN and not allow_pawns:
        return False
    return not _defended(board, target, piece.color)


def _fork_facts(ctx: _Ctx) -> List[int]:
    """Fork by the moved piece; returns the forked squares (possibly empty)."""
    if ctx.is_castle:
        return []
    sq = ctx.move.to_square
    after = ctx.after
    if after.is_pinned(ctx.mover, sq) or after.is_checkmate():
        return []
    attacked = after.attacks_mask(sq) & after.occupied_co[ctx.opp]
    value = _val(ctx.landed)
    targets = [t for t in chess.scan_forward(attacked) if _is_target(after, t, value, False)]
    if len(targets) < 2:
        return []
    targets.sort(key=lambda t: -_val(after.piece_at(t)))
    ctx.add(
        f"{_short(after, sq).capitalize()} forks {_join([_desc(after, t) for t in targets])}.",
        "fork",
    )
    return targets


def _threat_facts(ctx: _Ctx, already: List[int]) -> None:
    """New attack by the moved piece on an undefended or more valuable piece."""
    if ctx.is_castle or already:
        return
    sq = ctx.move.to_square
    after = ctx.after
    if after.is_pinned(ctx.mover, sq) or after.is_checkmate():
        return
    old = ctx.before.attacks_mask(ctx.move.from_square)
    new = after.attacks_mask(sq) & after.occupied_co[ctx.opp] & ~old
    targets = [
        t
        for t in chess.scan_forward(new)
        if after.piece_type_at(t) != chess.KING and _is_target(after, t, _val(ctx.landed))
    ]
    if not targets:
        return
    t = max(targets, key=lambda s: _val(after.piece_at(s)))
    why = (
        f"which is worth more than the {_pname(ctx.landed.piece_type)}"
        if _val(after.piece_at(t)) > _val(ctx.landed)
        else "which is undefended"
    )
    ctx.add(f"{_short(after, sq).capitalize()} now attacks {_desc(after, t)}, {why}.", "threat")


def _pin_facts(ctx: _Ctx) -> None:
    after = ctx.after
    to = ctx.move.to_square
    for sq in chess.scan_forward(after.occupied_co[ctx.opp]):
        if after.piece_type_at(sq) == chess.KING or not after.is_pinned(ctx.opp, sq):
            continue
        if _pinner(after, sq) != to or ctx.before.is_pinned(ctx.opp, sq):
            continue
        king = after.king(ctx.opp)
        assert king is not None
        ctx.add(
            f"{_short(after, to).capitalize()} pins {_desc(after, sq)} to the "
            f"{_COLOR_ADJ[ctx.opp]} king on {chess.square_name(king)}.",
            "pin",
        )


def _discovered_facts(ctx: _Ctx) -> None:
    """A friendly slider behind the moved piece now attacks a worthwhile target."""
    if ctx.is_castle:
        return
    after, before = ctx.after, ctx.before
    frm = chess.BB_SQUARES[ctx.move.from_square]
    sliders = after.occupied_co[ctx.mover] & (after.bishops | after.rooks | after.queens)
    sliders &= ~chess.BB_SQUARES[ctx.move.to_square]
    for s in chess.scan_forward(sliders):
        new = after.attacks_mask(s) & after.occupied_co[ctx.opp] & ~before.attacks_mask(s)
        for t in chess.scan_forward(new):
            if not chess.between(s, t) & frm or after.piece_type_at(t) == chess.KING:
                continue
            if _is_target(after, t, _val(after.piece_at(s))):
                ctx.add(
                    f"Moving off {chess.square_name(ctx.move.from_square)} uncovers an attack "
                    f"by {_short(after, s)} on {_desc(after, t)}.",
                    "discovered_attack",
                )


def _material_facts(ctx: _Ctx, classification: Optional[str]) -> None:
    """Moved piece or other pieces left capturable (hanging / sacrifice)."""
    after = ctx.after
    if after.is_checkmate() or after.is_stalemate():
        return
    risk = _capture_risk(after, ctx.move.to_square)
    if risk is not None and risk.loss > _val(ctx.captured) and not ctx.is_castle:
        by = _short(after, risk.attacker_sq)
        state = "defended, but the capturer is worth less" if risk.defended else "undefended"
        if classification is not None and classification not in _BAD_CLASSES:
            ctx.add(
                f"{_short(after, ctx.move.to_square).capitalize()} can be captured by {by} "
                f"({state}); Stockfish still rates the move as "
                f"{CLASS_PHRASE.get(classification, classification)}, so the material "
                f"offered is not simply lost.",
                "sacrifice",
            )
        else:
            ctx.add(
                f"{_short(after, ctx.move.to_square).capitalize()} can be captured by {by} "
                f"({state}).",
                "hanging_piece",
            )
    _newly_hanging(ctx)


def _newly_hanging(ctx: _Ctx) -> None:
    flipped = ctx.before.copy(stack=False)
    flipped.turn = ctx.opp
    flipped.ep_square = None
    others = ctx.after.occupied_co[ctx.mover] & ~chess.BB_SQUARES[ctx.move.to_square]
    reported = 0
    for sq in chess.scan_forward(others):
        risk = _capture_risk(ctx.after, sq)
        if risk is None or _capture_risk(flipped, sq) is not None or reported >= 2:
            continue
        state = "has no defender" if not risk.defended else "is attacked by a cheaper piece"
        ctx.add(
            f"After this move {_desc(ctx.after, sq)} can be captured by "
            f"{_short(ctx.after, risk.attacker_sq)} and {state}.",
            "hanging_piece",
        )
        reported += 1


# ── Detectors: positional (fact extractor before vs after) ───────────────────


def _castling_rights_facts(ctx: _Ctx) -> None:
    if ctx.is_castle:
        return
    for side, has in (
        ("kingside", chess.Board.has_kingside_castling_rights),
        ("queenside", chess.Board.has_queenside_castling_rights),
    ):
        if has(ctx.before, ctx.mover) and not has(ctx.after, ctx.mover):
            ctx.add(f"{_SIDE[ctx.mover]} can no longer castle {side}.", "king_safety")


def _semi_open(facts: ExtractedBoardFacts, color: chess.Color) -> List[int]:
    return facts.white_semi_open_files if color == chess.WHITE else facts.black_semi_open_files


def _file_facts(ctx: _Ctx, fb: ExtractedBoardFacts, fa: ExtractedBoardFacts) -> None:
    to_file = chess.square_file(ctx.move.to_square)
    heavy = ctx.landed.piece_type in (chess.ROOK, chess.QUEEN)
    arrives = chess.square_file(ctx.move.from_square) != to_file
    if heavy and arrives and not ctx.is_castle:
        name = _pname(ctx.landed.piece_type).capitalize()
        if to_file in fa.open_files:
            ctx.add(f"The {name.lower()} moves onto the open {_FILES[to_file]}-file.", "open_file")
        elif to_file in _semi_open(fa, ctx.mover):
            ctx.add(
                f"The {name.lower()} moves onto the half-open {_FILES[to_file]}-file "
                f"(no {_COLOR_ADJ[ctx.mover]} pawn on it).",
                "open_file",
            )
    opened = (set(fa.open_files) - set(fb.open_files)) | (
        set(_semi_open(fa, ctx.mover)) - set(_semi_open(fb, ctx.mover)) - set(fb.open_files)
    )
    mover_heavy = ctx.after.occupied_co[ctx.mover] & (ctx.after.rooks | ctx.after.queens)
    for f in sorted(opened):
        on_file = list(chess.scan_forward(mover_heavy & chess.BB_FILES[f]))
        if on_file and not (heavy and arrives and f == to_file):
            pieces = _join([_short(ctx.after, s) for s in on_file])
            ctx.add(f"This opens the {_FILES[f]}-file for {pieces}.", "open_file")


def _outpost_facts(ctx: _Ctx, fa: ExtractedBoardFacts) -> None:
    if ctx.landed.piece_type not in (chess.KNIGHT, chess.BISHOP):
        return
    occ = fa.white_occupied_outposts if ctx.mover == chess.WHITE else fa.black_occupied_outposts
    if ctx.move.to_square in occ:
        ctx.add(
            f"The {_pname(ctx.landed.piece_type)} lands on {chess.square_name(ctx.move.to_square)},"
            f" an outpost: a {_COLOR_ADJ[ctx.mover]} pawn defends it and no "
            f"{_COLOR_ADJ[ctx.opp]} pawn can attack it.",
            "outpost",
        )


def _passed_pawn_facts(ctx: _Ctx) -> None:
    before_passed = _passed_pawns(ctx.before, ctx.mover)
    new = _passed_pawns(ctx.after, ctx.mover) - before_passed
    if ctx.piece.piece_type == chess.PAWN and ctx.move.from_square in before_passed:
        new.discard(ctx.move.to_square)  # an already-passed pawn simply advanced
    for sq in sorted(new):
        f = chess.square_file(sq)
        files = [ff for ff in (f - 1, f, f + 1) if 0 <= ff <= 7]
        ctx.add(
            f"The {_COLOR_ADJ[ctx.mover]} pawn on {chess.square_name(sq)} is now a passed pawn: "
            f"no {_COLOR_ADJ[ctx.opp]} pawn stands in front of it on the {_file_list(files)}.",
            "passed_pawn",
        )


def _structure_facts(ctx: _Ctx) -> None:
    for color in (ctx.mover, ctx.opp):
        for f in sorted(_doubled_files(ctx.after, color) - _doubled_files(ctx.before, color)):
            ctx.add(
                f"{_SIDE[color]} now has doubled pawns on the {_FILES[f]}-file.", "pawn_structure"
            )
        before_iso = {chess.square_file(s) for s in _isolated_pawns(ctx.before, color)}
        for sq in sorted(_isolated_pawns(ctx.after, color)):
            if chess.square_file(sq) in before_iso:
                continue
            ctx.add(
                f"The {_COLOR_ADJ[color]} pawn on {chess.square_name(sq)} is now isolated "
                f"(no {_COLOR_ADJ[color]} pawn on an adjacent file).",
                "pawn_structure",
            )


def _king_shield_facts(ctx: _Ctx, fb: ExtractedBoardFacts, fa: ExtractedBoardFacts) -> None:
    if ctx.piece.piece_type != chess.PAWN:
        return
    king = ctx.before.king(ctx.mover)
    if king is None or chess.square_file(king) in (3, 4):
        return  # only meaningful for a king that has left the d/e centre files
    key = "white" if ctx.mover == chess.WHITE else "black"
    was, now = fb.king_shield[key], fa.king_shield[key]
    if now < was:
        ctx.add(
            f"This pawn move leaves {now} {_COLOR_ADJ[ctx.mover]} pawn(s) on the two ranks "
            f"directly in front of the king (was {was}).",
            "king_safety",
        )


def _development_facts(ctx: _Ctx) -> None:
    if ctx.before.fullmove_number > OPENING_FULLMOVES:
        return
    if ctx.piece.piece_type not in (chess.KNIGHT, chess.BISHOP):
        return
    back_rank = 0 if ctx.mover == chess.WHITE else 7
    if chess.square_rank(ctx.move.from_square) == back_rank:
        ctx.add(
            f"Develops the {_pname(ctx.piece.piece_type)} from the back rank "
            f"({chess.square_name(ctx.move.from_square)} to "
            f"{chess.square_name(ctx.move.to_square)}).",
            "development",
        )


def _center_facts(ctx: _Ctx) -> None:
    if ctx.piece.piece_type not in (chess.PAWN, chess.KNIGHT, chess.BISHOP) or ctx.move.promotion:
        return
    to = ctx.move.to_square
    if to in CENTER_SQUARES:
        ctx.add(
            f"The {_pname(ctx.piece.piece_type)} occupies the centre square "
            f"{chess.square_name(to)}.",
            "center_control",
        )
        return
    new = ctx.after.attacks_mask(to) & _CENTER_MASK & ~ctx.before.attacks_mask(ctx.move.from_square)
    if new:
        names = _join([chess.square_name(s) for s in chess.scan_forward(new)])
        ctx.add(
            f"The {_pname(ctx.piece.piece_type)} now attacks the central square(s) {names}.",
            "center_control",
        )


# ── Engine comparison ────────────────────────────────────────────────────────


def _engine_note(
    ctx: _Ctx,
    eval_before: Optional[PositionEval],
    eval_after: Optional[PositionEval],
    classification: Optional[str],
    win_loss: Optional[float],
) -> Optional[str]:
    if eval_before is None or eval_before.best_move_uci is None:
        return None
    after_txt = f" ({eval_after.format()})" if eval_after is not None else ""
    if ctx.move.uci() == eval_before.best_move_uci:
        note = f"This is Stockfish's top choice{after_txt}."
    else:
        note = f"Stockfish preferred {eval_before.best_move_san} ({eval_before.format()})"
        note += (
            f"; after {ctx.san} the evaluation is {eval_after.format()}."
            if eval_after is not None
            else "."
        )
    note += " Evaluations are from White's side."
    if classification is not None:
        loss = (
            f" ({_SIDE[ctx.mover]}'s winning chances drop by {win_loss:.1f}%)"
            if win_loss and win_loss > 0
            else ""
        )
        note += f" Classified as {CLASS_PHRASE.get(classification, classification)}{loss}."
    return note


# ── Public API ───────────────────────────────────────────────────────────────


def _make_ctx(board: chess.Board, move: chess.Move) -> _Ctx:
    if not board.is_legal(move):
        raise ValueError(f"Illegal move {move.uci()} in position {board.fen()}")
    piece = board.piece_at(move.from_square)
    assert piece is not None
    after = board.copy(stack=False)
    after.push(move)
    captured_sq: Optional[int] = None
    captured: Optional[chess.Piece] = None
    if board.is_en_passant(move):
        captured_sq = move.to_square + (-8 if piece.color == chess.WHITE else 8)
    elif board.is_capture(move):
        captured_sq = move.to_square
    if captured_sq is not None:
        captured = board.piece_at(captured_sq)
    landed = after.piece_at(move.to_square)
    assert landed is not None
    return _Ctx(
        before=board.copy(stack=False),
        after=after,
        move=move,
        san=board.san(move),
        mover=piece.color,
        piece=piece,
        landed=landed,
        captured=captured,
        captured_sq=captured_sq,
        is_castle=board.is_castling(move),
    )


def _pick_tip(themes: List[str], classification: Optional[str], missed_mate: bool) -> str:
    if missed_mate:
        return CLASS_TIPS["missed_mate"]
    if classification in ("blunder", "mistake", "inaccuracy"):
        return CLASS_TIPS[classification]
    ordered = [t for t in _HEADLINE_PRIORITY if t in themes]
    ordered += [t for t in themes if t not in ordered]
    for theme in ordered:
        if theme in THEME_TIPS:
            return THEME_TIPS[theme]
    if classification in CLASS_TIPS:
        return CLASS_TIPS[classification]
    return _GENERIC_TIP


def _headline(ctx: _Ctx, classification: Optional[str]) -> str:
    fact = ctx.entries[0][0]
    for theme in _HEADLINE_PRIORITY:
        hit = next((f for f, th in ctx.entries if theme in th), None)
        if hit is not None:
            fact = hit
            break
    label = f" ({classification})" if classification else ""
    return f"{ctx.san}{label}: {fact}"


def explain_move(
    board: chess.Board,
    move: chess.Move,
    eval_before: Optional[PositionEval] = None,
    eval_after: Optional[PositionEval] = None,
    classification: Optional[str] = None,
    win_loss: Optional[float] = None,
    missed_mate: bool = False,
) -> MoveExplanation:
    """Explain ``move`` played in ``board`` using only verified facts.

    Args:
        board: Position *before* the move (not modified).
        move: A legal move in ``board``.
        eval_before / eval_after: Optional engine evaluations of the positions
            before and after the move (White's point of view).
        classification: Optional quality label from :mod:`src.analysis.review`.
            It also decides whether material left capturable is described as a
            ``sacrifice`` (engine says the move is fine) or a ``hanging_piece``.
        win_loss: Mover's win% loss, used in the engine sentence.
        missed_mate: The review found a forced mate that this move gave up.

    Raises:
        ValueError: If ``move`` is illegal in ``board``.
    """
    ctx = _make_ctx(board, move)
    extractor = ChessFactExtractor()
    fb = extractor.extract_facts(ctx.before)
    fa = extractor.extract_facts(ctx.after)

    _basic_facts(ctx)
    _check_facts(ctx)
    forked = _fork_facts(ctx)
    _pin_facts(ctx)
    _discovered_facts(ctx)
    _threat_facts(ctx, forked)
    _material_facts(ctx, classification)
    _castling_rights_facts(ctx)
    _file_facts(ctx, fb, fa)
    _outpost_facts(ctx, fa)
    _passed_pawn_facts(ctx)
    _structure_facts(ctx)
    _king_shield_facts(ctx, fb, fa)
    _development_facts(ctx)
    _center_facts(ctx)
    if missed_mate and eval_before is not None and eval_before.mate is not None:
        ctx.add(
            f"A forced mate was available ({eval_before.format()} with "
            f"{eval_before.best_move_san}); after this move it is gone.",
            "missed_mate",
        )

    themes: List[str] = []
    for _, th in ctx.entries:
        themes.extend(t for t in th if t not in themes)
    note = _engine_note(ctx, eval_before, eval_after, classification, win_loss)
    facts = [f for f, _ in ctx.entries] + ([note] if note else [])
    return MoveExplanation(
        headline=_headline(ctx, classification),
        facts=facts,
        themes=themes,
        tip=_pick_tip(themes, classification, missed_mate),
        classification=classification,
        engine_note=note,
    )
