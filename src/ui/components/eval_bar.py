"""Engine evaluation bar and evaluation graph (pure HTML/SVG, no network).

All scores are from **White's point of view**: ``cp`` in centipawns, ``mate`` in
moves (positive = White mates, negative = Black mates). ``None`` for both means
"no engine evaluation available" and is rendered as an explicit neutral state,
never as a fabricated number.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import html
import math
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "win_percent",
    "eval_bar_state",
    "eval_to_pawns",
    "eval_graph_points",
    "eval_bar_html",
    "eval_graph_html",
    "render_eval_bar",
    "render_eval_graph",
    "GRAPH_CLAMP",
]

#: Lichess win-probability coefficient (lila ``WinPercent.scala``).
_LICHESS_K = 0.00368208
#: Graph clamp in pawns; mates are drawn at the ends.
GRAPH_CLAMP = 10.0

EvalLike = Union[None, Tuple[Optional[int], Optional[int]], Mapping[str, Any]]


# ── Pure maths ────────────────────────────────────────────────────────────────


def win_percent(cp: float) -> float:
    """White's winning chance in percent for a centipawn score (Lichess curve)."""
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-_LICHESS_K * cp)) - 1.0)


def eval_bar_state(cp: Optional[int], mate: Optional[int]) -> Tuple[Optional[float], str]:
    """Return ``(white_share_percent, label)`` for the bar.

    * ``mate`` takes precedence over ``cp``: ``M4`` (White mates) -> 100 %,
      ``-M2`` (Black mates) -> 0 %.
    * ``mate == 0`` (side to move is already mated, side unknown here) -> ``(None, "#")``.
    * ``cp`` -> Lichess win %; label ``+1.3`` / ``-0.4`` / ``0.0``.
    * Both ``None`` -> ``(None, "–")``: no engine data.
    """
    if mate is not None:
        mate = int(mate)
        if mate == 0:
            return None, "#"
        return (100.0, f"M{mate}") if mate > 0 else (0.0, f"-M{-mate}")
    if cp is None:
        return None, "–"
    pawns = int(cp) / 100.0
    label = "0.0" if abs(pawns) < 0.05 else f"{pawns:+.1f}"
    return round(win_percent(int(cp)), 2), label


def _unpack(ev: EvalLike) -> Tuple[Optional[int], Optional[int]]:
    if ev is None:
        return None, None
    if isinstance(ev, Mapping):
        return ev.get("cp"), ev.get("mate")
    cp, mate = ev
    return cp, mate


def eval_to_pawns(ev: EvalLike, clamp: float = GRAPH_CLAMP) -> Optional[float]:
    """Convert one evaluation to a clamped pawn value for the graph (None = no data)."""
    cp, mate = _unpack(ev)
    if mate is not None:
        if int(mate) == 0:
            return None
        return clamp if int(mate) > 0 else -clamp
    if cp is None:
        return None
    return max(-clamp, min(clamp, int(cp) / 100.0))


def eval_graph_points(
    evals: Sequence[EvalLike], clamp: float = GRAPH_CLAMP
) -> List[Optional[float]]:
    """Map a per-ply evaluation list to clamped pawn values (``None`` keeps gaps)."""
    return [eval_to_pawns(ev, clamp) for ev in evals]


# ── HTML builders ─────────────────────────────────────────────────────────────

_BAR_CSS = """
<style>
.mc-evalbar{position:relative;width:28px;border-radius:5px;overflow:hidden;
  background:#403d39;box-shadow:0 2px 8px rgba(0,0,0,.25);font-family:"Segoe UI",Roboto,
  Helvetica,Arial,sans-serif;}
.mc-evalbar .mc-white{position:absolute;left:0;right:0;background:#f4f4f4;
  transition:height .45s ease-in-out;}
.mc-evalbar .mc-mid{position:absolute;left:0;right:0;top:50%;height:2px;margin-top:-1px;
  background:rgba(214,79,0,.55);}
.mc-evalbar .mc-label{position:absolute;left:0;right:0;text-align:center;font-size:10.5px;
  font-weight:700;letter-spacing:-.2px;}
.mc-evalbar.mc-none{background:repeating-linear-gradient(45deg,#8a8a8a 0 6px,#9a9a9a 6px 12px);}
.mc-evalbar.mc-none .mc-label{top:50%;transform:translateY(-50%);color:#fff;
  writing-mode:vertical-rl;font-size:10px;font-weight:600;}
</style>
"""


def eval_bar_html(
    cp: Optional[int], mate: Optional[int], *, orientation: str = "white", height: int = 480
) -> str:
    """Return a self-contained HTML snippet for the evaluation bar."""
    if orientation not in ("white", "black"):
        raise ValueError(f"orientation must be 'white' or 'black', got {orientation!r}")
    share, label = eval_bar_state(cp, mate)
    height = int(height)
    if share is None:
        text = "game over" if label == "#" else "no engine"
        return (
            f"{_BAR_CSS}<div class='mc-evalbar mc-none' style='height:{height}px' "
            f"title='No engine evaluation'><div class='mc-label'>{text}</div></div>"
        )
    # White's segment sits on White's side: bottom when White is at the bottom.
    white_at_bottom = orientation == "white"
    anchor = "bottom" if white_at_bottom else "top"
    white_ahead = share >= 50.0
    # Label sits at the end of the leading side, coloured against its background.
    if white_ahead == white_at_bottom:
        label_pos = "bottom:4px"
    else:
        label_pos = "top:4px"
    label_color = "#403d39" if white_ahead else "#f4f4f4"
    title = html.escape(f"Evaluation {label} (White {share:.0f}%)")
    return (
        f"{_BAR_CSS}<div class='mc-evalbar' style='height:{height}px' title='{title}'>"
        f"<div class='mc-white' style='{anchor}:0;height:{share:.2f}%'></div>"
        f"<div class='mc-mid'></div>"
        f"<div class='mc-label' style='{label_pos};color:{label_color}'>"
        f"{html.escape(label)}</div></div>"
    )


def _segments(
    points: Sequence[Optional[float]],
    x_of: Callable[[int], float],
    y_of: Callable[[float], float],
) -> List[List[Tuple[float, float]]]:
    """Split graph points into contiguous (x, y) runs, breaking at missing evaluations."""
    segments: List[List[Tuple[float, float]]] = []
    current: List[Tuple[float, float]] = []
    for i, v in enumerate(points):
        if v is None:
            if current:
                segments.append(current)
            current = []
        else:
            current.append((x_of(i), y_of(v)))
    if current:
        segments.append(current)
    return segments


def eval_graph_html(
    evals: Sequence[EvalLike],
    current_ply: Optional[int] = None,
    *,
    width: int = 600,
    height: int = 110,
    clamp: float = GRAPH_CLAMP,
) -> str:
    """Return an inline-SVG area chart of evaluation across the game.

    ``evals[i]`` is the evaluation after ply ``i`` (index 0 may be the start
    position). White's advantage fills up from the midline, Black's down.
    """
    points = eval_graph_points(evals, clamp)
    w, h = int(width), int(height)
    mid = h / 2.0
    n = len(points)
    if n == 0:
        return (
            "<div style='font:12px sans-serif;color:#888;padding:6px 0'>No evaluations yet.</div>"
        )

    def x_of(i: int) -> float:
        return 0.0 if n == 1 else i * (w / (n - 1))

    def y_of(v: float) -> float:
        return mid - (v / clamp) * (mid - 2)

    segments = _segments(points, x_of, y_of)
    parts: List[str] = []
    for seg in segments:
        if len(seg) == 1:
            seg = [(seg[0][0] - 1.5, seg[0][1]), (seg[0][0] + 1.5, seg[0][1])]
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
        area = f"{seg[0][0]:.1f},{mid:.1f} {line} {seg[-1][0]:.1f},{mid:.1f}"
        parts.append(f"<polygon points='{area}' fill='url(#mcfill)'/>")
        parts.append(f"<polyline points='{line}' fill='none' stroke='#6b6b6b' stroke-width='1.2'/>")

    hover: List[str] = []
    step = w / max(n - 1, 1)
    for i, v in enumerate(points):
        tip = "no eval" if v is None else eval_bar_state(*_unpack(evals[i]))[1]
        hover.append(
            f"<rect class='mc-hit' x='{x_of(i) - step / 2:.1f}' y='0' width='{step:.1f}' "
            f"height='{h}'><title>Ply {i}: {html.escape(tip)}</title></rect>"
        )

    marker = ""
    if current_ply is not None and 0 <= int(current_ply) < n:
        cx = x_of(int(current_ply))
        v = points[int(current_ply)]
        marker = (
            f"<line x1='{cx:.1f}' y1='0' x2='{cx:.1f}' y2='{h}' stroke='#d64f00' "
            f"stroke-width='1.5'/>"
        )
        if v is not None:
            marker += (
                f"<circle cx='{cx:.1f}' cy='{y_of(v):.1f}' r='3.5' fill='#d64f00' "
                f"stroke='#fff' stroke-width='1'/>"
            )

    return (
        "<style>.mc-evalgraph{width:100%;max-width:" + str(w) + "px;border-radius:6px;"
        "background:#3a3936;display:block;cursor:pointer}"
        ".mc-evalgraph .mc-hit{fill:transparent}"
        ".mc-evalgraph .mc-hit:hover{fill:rgba(255,255,255,.10)}</style>"
        f"<svg class='mc-evalgraph' viewBox='0 0 {w} {h}' preserveAspectRatio='none' "
        f"height='{h}' role='img' aria-label='Evaluation graph'>"
        "<defs><linearGradient id='mcfill' x1='0' y1='0' x2='0' y2='1'>"
        "<stop offset='0' stop-color='#f4f4f4'/><stop offset='0.5' stop-color='#f4f4f4'/>"
        "<stop offset='0.5' stop-color='#1d1c1a'/><stop offset='1' stop-color='#1d1c1a'/>"
        "</linearGradient></defs>"
        f"<rect x='0' y='0' width='{w}' height='{h}' fill='#8b8987'/>"
        + "".join(parts)
        + f"<line x1='0' y1='{mid}' x2='{w}' y2='{mid}' stroke='#d64f00' stroke-opacity='.5' "
        "stroke-width='1'/>" + marker + "".join(hover) + "</svg>"
    )


# ── Streamlit renderers ──────────────────────────────────────────────────────


def _render_html(body: str, height: int, *, needs_svg: bool = False) -> None:
    """Render static HTML. ``st.html`` sanitises away inline SVG, so SVG content
    goes through ``components.html`` (a sandboxed iframe, still fully offline)."""
    import streamlit as st

    if hasattr(st, "html") and not needs_svg:
        st.html(body)
    else:
        import streamlit.components.v1 as components

        # color-scheme/darkreader-lock stop browser auto-dark from inverting the chart.
        page = (
            "<html style='color-scheme:dark'><head><meta name='color-scheme' content='dark'>"
            "<meta name='darkreader-lock'></head>"
            "<body style='margin:0;background:transparent;overflow:hidden'>"
            f"{body}</body></html>"
        )
        components.html(page, height=height + 4)


def render_eval_bar(
    cp: Optional[int], mate: Optional[int], *, orientation: str = "white", height: int = 480
) -> None:
    """Render the vertical evaluation bar (scores from White's point of view)."""
    _render_html(eval_bar_html(cp, mate, orientation=orientation, height=height), height)


def render_eval_graph(
    evals: Sequence[EvalLike], current_ply: Optional[int] = None, *, height: int = 110
) -> None:
    """Render a compact read-only evaluation graph with a marker at ``current_ply``.

    ``evals`` items may be ``None``, ``(cp, mate)`` tuples or ``{"cp", "mate"}`` dicts.
    """
    _render_html(eval_graph_html(evals, current_ply, height=height), height, needs_svg=True)
