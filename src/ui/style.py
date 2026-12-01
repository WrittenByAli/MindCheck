"""Shared look and feel for the MindCheck app: CSS, badges, chips and cards.

Everything here returns small HTML strings (escaped) or injects one stylesheet,
so views stay free of inline styling. Colours for plans come from
:data:`src.ui.charts.PLAN_COLOURS`; move-quality colours follow the usual
Lichess / Chess.com conventions.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import html
from typing import Dict, Iterable, Optional, Tuple

from src.ui.charts import PLAN_COLOURS

__all__ = [
    "CLASS_STYLE",
    "PLAN_NAMES",
    "PLAN_SHORT",
    "THEME_LABELS",
    "inject_css",
    "class_badge",
    "class_symbol",
    "plan_badge",
    "chip",
    "theme_chips",
    "stat",
    "esc",
]

#: classification -> (symbol, colour, label)
CLASS_STYLE: Dict[str, Tuple[str, str, str]] = {
    "best": ("★", "#5ec26a", "Best"),
    "excellent": ("!", "#4fb3e8", "Excellent"),
    "good": ("✓", "#97b86c", "Good"),
    "inaccuracy": ("?!", "#f2c14e", "Inaccuracy"),
    "mistake": ("?", "#f0883e", "Mistake"),
    "blunder": ("??", "#e5534b", "Blunder"),
}

PLAN_NAMES: Dict[str, str] = {
    "K_STORM": "Kingside pawn storm",
    "Q_EXP": "Queenside expansion",
    "OUTPOST": "Outpost occupation",
    "ROOK_FILE": "Rook-file buildup",
    "CHAIN_UNDERMINE": "Pawn-chain undermining",
    "NO_PLAN": "No dominant plan",
}

PLAN_SHORT: Dict[str, str] = {
    "K_STORM": "K-storm",
    "Q_EXP": "Q-side exp.",
    "OUTPOST": "Outpost",
    "ROOK_FILE": "Rook file",
    "CHAIN_UNDERMINE": "Chain lever",
    "NO_PLAN": "No plan",
}

THEME_LABELS: Dict[str, str] = {
    "fork": "Fork",
    "pin": "Pin",
    "discovered_attack": "Discovered attack",
    "check": "Check",
    "checkmate": "Checkmate",
    "stalemate": "Stalemate",
    "threat": "Threat",
    "hanging_piece": "Hanging piece",
    "sacrifice": "Sacrifice",
    "capture": "Capture",
    "castling": "Castling",
    "king_safety": "King safety",
    "promotion": "Promotion",
    "en_passant": "En passant",
    "open_file": "Open file",
    "outpost": "Outpost",
    "passed_pawn": "Passed pawn",
    "pawn_structure": "Pawn structure",
    "development": "Development",
    "center_control": "Centre control",
    "missed_mate": "Missed mate",
}

_CSS = """
<style>
.block-container{padding-top:3.4rem;padding-bottom:2rem;max-width:1500px;}
section[data-testid="stSidebar"] .block-container{padding-top:1rem;}
h1,h2,h3{letter-spacing:-.01em;}
.mc-hero{display:flex;align-items:baseline;gap:.8rem;margin:0 0 .2rem 0;flex-wrap:wrap;}
.mc-hero .t{font-size:1.65rem;font-weight:800;color:#f2f0ec;}
.mc-hero .s{color:#9aa0a6;font-size:.92rem;}
.mc-card{background:#23262d;border:1px solid #30343c;border-radius:10px;
  padding:.8rem 1rem;margin-bottom:.7rem;}
.mc-card h4{margin:0 0 .35rem 0;font-size:.78rem;text-transform:uppercase;
  letter-spacing:.08em;color:#9aa0a6;font-weight:700;}
.mc-move{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;margin-bottom:.35rem;}
.mc-move .san{font-size:1.45rem;font-weight:800;color:#f2f0ec;}
.mc-badge{display:inline-flex;align-items:center;gap:.35rem;border-radius:999px;
  padding:.12rem .65rem;font-size:.8rem;font-weight:700;color:#14161a;white-space:nowrap;}
.mc-sym{display:inline-block;min-width:1.25em;text-align:center;font-weight:900;}
.mc-headline{font-size:1rem;color:#e8e6e3;margin:.15rem 0 .45rem 0;}
.mc-facts{margin:.2rem 0 .4rem 1.1rem;padding:0;color:#cfcac2;font-size:.9rem;}
.mc-facts li{margin:.12rem 0;}
.mc-chip{display:inline-block;border-radius:6px;padding:.1rem .5rem;margin:0 .3rem .3rem 0;
  font-size:.76rem;font-weight:600;border:1px solid #3a3f48;color:#d8d4cc;background:#2b2f37;}
.mc-tip{border-left:3px solid #81b64c;background:#1f2a1a;border-radius:6px;
  padding:.45rem .7rem;font-size:.87rem;color:#d7e6c8;margin-top:.3rem;}
.mc-muted{color:#9aa0a6;font-size:.84rem;}
.mc-eval{font-family:ui-monospace,Consolas,monospace;font-weight:700;}
.mc-plan{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;}
.mc-plan .name{font-size:1.25rem;font-weight:800;}
.mc-stats{display:flex;gap:1.1rem;align-items:flex-end;flex-wrap:wrap;}
.mc-stat{display:inline-block;margin-right:1.1rem;}
.mc-stats .mc-stat{margin-right:0;}
.mc-stat.sm .v{font-size:1.05rem;}
.mc-stat .v{font-size:1.5rem;font-weight:800;color:#f2f0ec;line-height:1.1;}
.mc-stat .l{font-size:.72rem;color:#9aa0a6;text-transform:uppercase;letter-spacing:.06em;}
.mc-acc{display:grid;grid-template-columns:repeat(3,1fr);gap:.3rem;margin-top:.5rem;}
.mc-acc div{text-align:center;background:#1c1f25;border-radius:6px;padding:.25rem 0;}
.mc-acc .n{font-weight:800;font-size:1rem;}
.mc-acc .k{font-size:.66rem;color:#9aa0a6;}
.mc-players{display:flex;align-items:center;gap:.7rem;flex-wrap:wrap;font-size:.95rem;
  color:#cfcac2;margin-bottom:.4rem;}
.mc-players b{color:#f2f0ec;}
.mc-dot{display:inline-block;width:.75rem;height:.75rem;border-radius:50%;
  border:1px solid #777;vertical-align:-1px;margin-right:.3rem;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:10px;}
div.stButton > button{border-radius:7px;}
div[data-testid="stHorizontalBlock"]{gap:.6rem;}
</style>
"""


def esc(text: object) -> str:
    """HTML-escape any value."""
    return html.escape(str(text), quote=True)


def inject_css() -> None:
    """Inject the app stylesheet (call once per run, before other output)."""
    import streamlit as st

    st.markdown(_CSS, unsafe_allow_html=True)


def class_symbol(classification: Optional[str]) -> str:
    """Short move-quality symbol (``""`` when unclassified)."""
    if not classification or classification not in CLASS_STYLE:
        return ""
    return CLASS_STYLE[classification][0]


def class_badge(classification: Optional[str]) -> str:
    """Coloured pill with symbol + label, or a neutral 'not classified' pill."""
    if not classification or classification not in CLASS_STYLE:
        return (
            "<span class='mc-badge' style='background:#4a4f58;color:#e8e6e3'>"
            "not classified</span>"
        )
    sym, colour, label = CLASS_STYLE[classification]
    return (
        f"<span class='mc-badge' style='background:{colour}'>"
        f"<span class='mc-sym'>{esc(sym)}</span>{esc(label)}</span>"
    )


def plan_badge(plan: str, note: str = "") -> str:
    """Plan pill in the plan's colour, with an optional trailing note."""
    colour = PLAN_COLOURS.get(plan, "#7f8c8d")
    text_colour = "#14161a" if plan in ("OUTPOST", "CHAIN_UNDERMINE", "NO_PLAN") else "#ffffff"
    extra = f" <span style='opacity:.8;font-weight:600'>· {esc(note)}</span>" if note else ""
    return (
        f"<span class='mc-badge' style='background:{colour};color:{text_colour}'>"
        f"{esc(plan)}{extra}</span>"
    )


def chip(text: str, title: str = "") -> str:
    """Small neutral tag; ``title`` becomes a hover tooltip."""
    tip = f" title='{esc(title)}'" if title else ""
    return f"<span class='mc-chip'{tip}>{esc(text)}</span>"


def theme_chips(themes: Iterable[str], tips: Optional[Dict[str, str]] = None) -> str:
    """Technique chips for a list of explainer theme tags."""
    tips = tips or {}
    return "".join(chip(THEME_LABELS.get(t, t.replace("_", " ")), tips.get(t, "")) for t in themes)


def stat(value: str, label: str, small: bool = False) -> str:
    """Big number with a small caption."""
    return (
        f"<span class='mc-stat{' sm' if small else ''}'><div class='v'>{esc(value)}</div>"
        f"<div class='l'>{esc(label)}</div></span>"
    )
