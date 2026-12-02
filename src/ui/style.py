"""Shared look and feel for the MindCheck app: design tokens, CSS and HTML pieces.

Implements the "MindCheck — Chess Plan Coach" design (Claude Design). Colours are
CSS variables written with ``light-dark()``: Streamlit sets ``color-scheme`` on
``.stApp`` to the active theme, so one stylesheet serves both themes. Text shades
differ slightly from the mock-up where it fell below WCAG AA (4.5:1).

Everything here returns small escaped HTML strings or injects the stylesheet, so
views stay free of inline styling.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import html
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.ui.charts import PLAN_COLOURS

__all__ = [
    "CLASS_STYLE",
    "PLAN_NAMES",
    "PLAN_SHORT",
    "PLAN_ICONS",
    "THEME_LABELS",
    "inject_css",
    "header_html",
    "label",
    "class_badge",
    "class_symbol",
    "plan_badge",
    "ambiguous_badge",
    "chip",
    "theme_chips",
    "stat",
    "rule_column",
    "bulb_svg",
    "html_block",
    "esc",
]

#: classification -> (symbol, base colour, label)
CLASS_STYLE: Dict[str, Tuple[str, str, str]] = {
    "best": ("★", "#81b64c", "Best"),
    "excellent": ("!", "#3aa893", "Excellent"),
    "good": ("✓", "#5b9bd5", "Good"),
    "inaccuracy": ("?!", "#d9a441", "Inaccuracy"),
    "mistake": ("?", "#e2793f", "Mistake"),
    "blunder": ("??", "#e05252", "Blunder"),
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

#: Inline SVG path per plan (24x24 viewBox, stroked in the plan colour).
PLAN_ICONS: Dict[str, str] = {
    "K_STORM": "<path d='M4 18 9 9l3 5 3-7 5 11'/>",
    "Q_EXP": "<path d='M12 4v16M8 8l-4 4 4 4M16 8l4 4-4 4'/>",
    "OUTPOST": "<path d='M12 3l9 9-9 9-9-9z'/>",
    "ROOK_FILE": "<path d='M12 3v18M7 3v4M17 3v4M7 17v4M17 17v4'/>",
    "CHAIN_UNDERMINE": (
        "<path d='M4 18c3-2 3-4 0-6s-3-4 0-6M12 18c3-2 3-4 0-6s-3-4 0-6" "M20 18c-3-2-3-4 0-6'/>"
    ),
    "NO_PLAN": "<circle cx='12' cy='12' r='8'/><line x1='7' y1='7' x2='17' y2='17'/>",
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

#: Plan text colours (light theme, dark theme); dots and bars use the base colour.
_PLAN_TEXT: Dict[str, Tuple[str, str]] = {
    "K_STORM": ("#a93226", "#ff8577"),
    "Q_EXP": ("#185a92", "#6cbcf5"),
    "OUTPOST": ("#6f5707", "#f1c40f"),
    "ROOK_FILE": ("#74378d", "#cc98e4"),
    "CHAIN_UNDERMINE": ("#964414", "#f59f52"),
    "NO_PLAN": ("#54585e", "#b4bebf"),
}
_QUALITY_TEXT: Dict[str, Tuple[str, str]] = {
    "best": ("#3f6422", "#94c95f"),
    "excellent": ("#176254", "#52c4ad"),
    "good": ("#235a8f", "#7cb8ea"),
    "inaccuracy": ("#7a560c", "#e4b252"),
    "mistake": ("#8c3c18", "#f2955e"),
    "blunder": ("#9e2c2c", "#ff8080"),
}

# token -> (light, dark)
_TOKENS: Dict[str, Tuple[str, str]] = {
    "bg": ("#f7f6f2", "#181a1f"),
    "bg-deep": ("#ffffff", "#131519"),
    "surface": ("#ffffff", "#23262d"),
    "surface-2": ("#eef0ea", "#2b2f38"),
    "surface-3": ("#e3e6dd", "#323743"),
    "border": ("#dcded6", "#363b44"),
    "border-soft": ("#e8e9e3", "#2a2e36"),
    "text": ("#1c1e22", "#e8e6e3"),
    "dim": ("#51555c", "#a9aeb6"),
    "faint": ("#5f636a", "#9298a2"),
    "accent": ("#4f7a2c", "#81b64c"),
    "accent-ink": ("#3f6422", "#94c95f"),
    "accent-text": ("#ffffff", "#17270d"),
    "accent-dim": ("rgba(79,122,44,.10)", "rgba(129,182,76,.16)"),
    "blue": ("#185a92", "#6cbcf5"),
    "blue-dim": ("rgba(31,111,178,.08)", "rgba(74,144,217,.15)"),
    "danger": ("#9e2c2c", "#ff8f8f"),
    "danger-dim": ("rgba(224,82,82,.10)", "rgba(224,82,82,.14)"),
    "gold": ("#6f5707", "#f1c40f"),
    "gold-dim": ("rgba(241,196,15,.18)", "rgba(241,196,15,.14)"),
}

_FONTS = (
    "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
    "&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500;600"
    "&display=swap');"
)


def _token_css() -> str:
    pairs = [f"--mc-{k}:light-dark({lt},{dk});" for k, (lt, dk) in _TOKENS.items()]
    rules = [".stApp{" + "".join(pairs) + "}"]
    for plan, (light, dark) in _PLAN_TEXT.items():
        base = PLAN_COLOURS.get(plan, "#7f8c8d")
        rules.append(f".mc-p-{plan}{{--pc:{base};--pt:light-dark({light},{dark});}}")
    for cls, (light, dark) in _QUALITY_TEXT.items():
        base = CLASS_STYLE[cls][1]
        rules.append(f".mc-q-{cls}{{--pc:{base};--pt:light-dark({light},{dark});}}")
    return "".join(rules)


# No blank lines or indented lines: st.markdown would turn them into code blocks.
_RULES = """
.stApp{font-family:Inter,'Segoe UI',system-ui,sans-serif;}
.stMainBlockContainer{padding:3.2rem 2rem 2.5rem 2rem;max-width:1560px;}
section[data-testid="stSidebar"]{border-right:1px solid var(--mc-border-soft);}
h1,h2,h3,h4,h5,.mc-disp{font-family:'Space Grotesk','Segoe UI',system-ui,sans-serif;letter-spacing:-.01em;}
.mc-mono,.mc-eval{font-family:'JetBrains Mono',Consolas,ui-monospace,monospace;}
.mc-eval{font-weight:600;}
.mc-muted{color:var(--mc-dim);font-size:.83rem;line-height:1.5;}
.mc-faint{color:var(--mc-faint);font-size:.74rem;}
.mc-header{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap;background:var(--mc-bg-deep);border:1px solid var(--mc-border-soft);border-radius:12px;padding:.75rem 1.1rem;margin-bottom:.35rem;}
.mc-brand{display:flex;align-items:center;gap:.75rem;}
.mc-logo{width:36px;height:36px;border-radius:9px;background:var(--mc-accent-dim);color:var(--mc-accent-ink);display:flex;align-items:center;justify-content:center;font-size:20px;}
.mc-brand .t{font-family:'Space Grotesk','Segoe UI',sans-serif;font-size:1.12rem;font-weight:700;color:var(--mc-text);line-height:1.2;}
.mc-brand .s{font-size:.75rem;color:var(--mc-faint);}
.mc-dot-status{width:7px;height:7px;border-radius:999px;background:var(--mc-faint);display:inline-block;}
.mc-dot-status.on{background:var(--mc-accent);}
.mc-card{background:var(--mc-surface);border:1px solid var(--mc-border-soft);border-radius:10px;padding:1.05rem 1.15rem;margin-bottom:.8rem;color:var(--mc-text);}
.mc-card.dashed{border-style:dashed;border-color:var(--mc-border);}
.mc-card-head{display:flex;align-items:center;justify-content:space-between;gap:.6rem;flex-wrap:wrap;margin-bottom:.65rem;}
.mc-label{font-size:.69rem;letter-spacing:.07em;text-transform:uppercase;color:var(--mc-faint);font-weight:600;}
.mc-chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;font-size:.74rem;font-weight:500;border:1px solid var(--mc-border);color:var(--mc-dim);background:var(--mc-surface-2);margin:0 .3rem .3rem 0;white-space:nowrap;}
.mc-chip.accent{background:var(--mc-accent-dim);color:var(--mc-accent-ink);border-color:transparent;font-weight:700;}
.mc-chip.gold{background:var(--mc-gold-dim);color:var(--mc-gold);border-color:transparent;font-weight:700;}
.mc-chip b{color:var(--mc-text);}
.mc-badge{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:3px 11px;font-size:.76rem;font-weight:700;white-space:nowrap;color:var(--pt,var(--mc-dim));background:light-dark(color-mix(in srgb,var(--pc,#7f8c8d) 10%,transparent),color-mix(in srgb,var(--pc,#7f8c8d) 17%,transparent));}
.mc-badge .dot{width:8px;height:8px;border-radius:999px;background:var(--pc,#7f8c8d);display:inline-block;}
.mc-badge.plain{background:var(--mc-surface-2);border:1px solid var(--mc-border);color:var(--mc-dim);}
.mc-sym{display:inline-block;min-width:1.1em;text-align:center;font-weight:900;}
.mc-move{display:flex;align-items:center;gap:.65rem;flex-wrap:wrap;margin-bottom:.55rem;}
.mc-move .san{font-family:'JetBrains Mono',Consolas,monospace;font-size:1.25rem;font-weight:700;color:var(--mc-text);}
.mc-card p.mc-headline{font-size:.86rem;line-height:1.5;color:var(--mc-text);margin:0 0 .6rem 0;}
.mc-card ul.mc-facts{margin:0 0 .75rem 0;padding:0 0 0 1.1rem;color:var(--mc-dim);font-size:.8rem;line-height:1.65;}
.mc-card ul.mc-facts li{margin:0;font-size:.8rem;}
.mc-engine{font-family:'JetBrains Mono',Consolas,monospace;font-size:.74rem;color:var(--mc-faint);margin:.25rem 0 .7rem 0;line-height:1.6;}
.mc-engine b{color:var(--mc-accent-ink);}
.mc-tip{display:flex;gap:.6rem;padding:.7rem .8rem;background:var(--mc-blue-dim);border:1px solid color-mix(in srgb,#4a90d9 28%,transparent);border-radius:8px;font-size:.8rem;line-height:1.5;color:var(--mc-text);}
.mc-tip svg{flex:none;color:var(--mc-blue);margin-top:2px;}
.mc-plan{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;}
.mc-plan .mc-badge{font-size:.84rem;padding:5px 13px;}
.mc-bars{display:flex;flex-direction:column;gap:.5rem;margin-top:.8rem;}
.mc-bar-row .top{display:flex;justify-content:space-between;font-size:.73rem;color:var(--mc-dim);margin-bottom:3px;}
.mc-bar-row.win .top{color:var(--mc-text);font-weight:700;}
.mc-track{height:6px;border-radius:999px;background:var(--mc-surface-3);position:relative;}
.mc-track .fill{position:absolute;left:0;top:0;bottom:0;border-radius:999px;background:var(--pc);transition:width .3s ease;}
.mc-track .gate{position:absolute;top:-2px;bottom:-2px;width:1px;background:var(--mc-faint);}
.mc-grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.75rem;}
.mc-rules .who{font-size:.66rem;letter-spacing:.07em;text-transform:uppercase;color:var(--mc-faint);font-weight:700;margin-bottom:.3rem;}
.mc-rules .met{margin-bottom:.45rem;font-size:.78rem;color:var(--mc-dim);line-height:1.5;}
.mc-rules .none{font-size:.76rem;color:var(--mc-faint);line-height:1.5;}
.mc-players{display:flex;align-items:center;gap:.5rem .85rem;flex-wrap:wrap;margin:.35rem 0 .5rem 0;font-size:.82rem;color:var(--mc-faint);}
.mc-players b{font-family:'Space Grotesk','Segoe UI',sans-serif;font-weight:600;font-size:.95rem;color:var(--mc-text);}
.mc-players .mc-chip{margin:0;}
.mc-dot{display:inline-block;width:9px;height:9px;border-radius:999px;border:1px solid var(--mc-faint);margin-right:.4rem;}
.mc-dot.w{background:#f3f1ec;}
.mc-dot.b{background:#15161a;}
.mc-acc-num{font-family:'Space Grotesk','Segoe UI',sans-serif;font-size:1.9rem;font-weight:700;color:var(--mc-text);line-height:1.1;margin-bottom:.35rem;}
.mc-acc-num small{font-size:.95rem;color:var(--mc-faint);}
.mc-acc-num.off{font-size:1.1rem;color:var(--mc-faint);}
.mc-stats{display:flex;gap:1.4rem;flex-wrap:wrap;align-items:flex-end;}
.mc-stat .v{font-family:'Space Grotesk','Segoe UI',sans-serif;font-size:1.35rem;font-weight:700;color:var(--mc-text);line-height:1.15;}
.mc-stat .l{font-size:.69rem;color:var(--mc-faint);}
.mc-legend{display:flex;gap:.9rem;flex-wrap:wrap;margin-top:.55rem;font-size:.71rem;color:var(--mc-faint);}
.mc-legend span{display:inline-flex;align-items:center;gap:5px;}
.mc-legend i{width:8px;height:8px;border-radius:2px;background:var(--pc);display:inline-block;}
.mc-seg-row{display:flex;align-items:center;gap:.65rem;margin-bottom:.5rem;}
.mc-seg-row .who{width:40px;font-size:.72rem;color:var(--mc-faint);}
.mc-seg-bar{flex:1;display:flex;height:20px;border-radius:4px;overflow:hidden;position:relative;background:var(--mc-surface-3);}
.mc-seg{background:light-dark(color-mix(in srgb,var(--pc) 24%,#ffffff),color-mix(in srgb,var(--pc) 38%,#23262d));border-bottom:4px solid var(--pc);color:var(--mc-text);font-size:.62rem;font-weight:700;line-height:16px;text-align:center;overflow:hidden;white-space:nowrap;}
.mc-seg-now{position:absolute;top:0;bottom:0;width:2px;background:var(--mc-text);}
.mc-banner{display:flex;align-items:center;gap:.75rem;padding:.75rem .9rem;background:var(--mc-accent-dim);border-radius:8px;margin-bottom:.6rem;}
.mc-banner .ic{font-size:1.3rem;color:var(--mc-accent-ink);}
.mc-banner .t{font-weight:700;font-size:.86rem;color:var(--mc-accent-ink);}
.mc-banner .s{font-size:.76rem;color:var(--mc-dim);}
.mc-status-row{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;min-height:1.8rem;}
.mc-pulse{animation:mcpulse 1.4s ease-in-out infinite;}
@keyframes mcpulse{0%,100%{opacity:1}50%{opacity:.4}}
@media (prefers-reduced-motion:reduce){.mc-pulse{animation:none;}.mc-track .fill{transition:none;}}
.mc-empty{padding:.65rem .8rem;border:1px dashed var(--mc-border);border-radius:8px;font-size:.8rem;color:var(--mc-faint);}
.mc-plan-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:.8rem;}
.mc-plan-card{display:flex;gap:.75rem;align-items:flex-start;margin:0;}
.mc-plan-icon{width:34px;height:34px;border-radius:9px;flex:none;display:flex;align-items:center;justify-content:center;background:color-mix(in srgb,var(--pc) 15%,transparent);}
.mc-plan-icon svg{fill:none;stroke:var(--pc);stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}
.mc-plan-card .code{font-family:'JetBrains Mono',Consolas,monospace;font-weight:700;font-size:.82rem;color:var(--pt);}
.mc-plan-card .name{font-size:.78rem;font-weight:600;color:var(--mc-text);margin:.1rem 0 .2rem 0;}
.mc-steps{display:flex;gap:.8rem;flex-wrap:wrap;align-items:stretch;}
.mc-steps .mc-card{flex:1 1 220px;margin:0;}
.mc-steps .n{font-family:'JetBrains Mono',Consolas,monospace;font-size:.7rem;color:var(--mc-faint);margin-bottom:.45rem;}
.mc-steps .h{font-weight:700;font-size:.88rem;margin-bottom:.35rem;}
.mc-files{display:flex;flex-direction:column;gap:.6rem;font-size:.76rem;}
.mc-files .row{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;}
.mc-files .missing{color:var(--mc-danger);}
.mc-section{margin:1.3rem 0 .6rem 0;}
.mc-title{font-family:'Space Grotesk','Segoe UI',sans-serif;font-size:1.5rem;font-weight:700;color:var(--mc-text);margin:.4rem 0 .35rem 0;}
.st-key-mode [data-testid="stButtonGroup"] [role="radiogroup"]{gap:4px;border-bottom:1px solid var(--mc-border-soft);width:100%;background:transparent;}
.st-key-mode button[data-variant="segmented_control"]{border:none!important;border-radius:8px 8px 0 0!important;background:transparent!important;color:var(--mc-dim)!important;padding:.6rem 1.15rem!important;font-weight:600!important;box-shadow:none!important;}
.st-key-mode button[data-variant="segmented_control"][aria-checked="true"]{background:var(--mc-surface-2)!important;color:var(--mc-text)!important;box-shadow:inset 0 -2px 0 var(--mc-accent)!important;}
.st-key-mode button[data-variant="segmented_control"] p{font-weight:600;font-size:.88rem;}
button[data-testid="stBaseButton-primary"]:not(:disabled){color:var(--mc-accent-text)!important;font-weight:700!important;}
button[data-testid="stBaseButton-primary"] p{font-weight:700;}
button[data-testid="stBaseButton-primary"]:disabled{background:var(--mc-surface-2)!important;border:1px solid var(--mc-border)!important;color:var(--mc-faint)!important;}
[data-testid="stMetric"]{background:var(--mc-surface);border:1px solid var(--mc-border-soft);border-radius:10px;padding:.8rem .95rem;}
[data-testid="stExpander"] details{border-color:var(--mc-border);border-radius:8px;background:var(--mc-surface);}
.st-key-mc_graph,.st-key-mc_movelist,.st-key-mc_timeline{background:var(--mc-surface);border-color:var(--mc-border-soft)!important;border-radius:10px;}
.st-key-mc_movelist button{min-height:1.65rem!important;height:1.65rem;padding:0 .5rem!important;justify-content:flex-start!important;}
.st-key-mc_movelist button > div,.st-key-mc_movelist button span{justify-content:flex-start;width:100%;text-align:left;}
.st-key-mc_movelist [data-testid="stMarkdownContainer"] p{margin:0;}
.st-key-mc_movelist button p{font-family:'JetBrains Mono',Consolas,monospace;font-size:.78rem;}
.st-key-mc_movelist button[data-testid="stBaseButton-primary"]{background:var(--mc-accent-dim)!important;border:1px solid var(--mc-accent)!important;color:var(--mc-text)!important;}
.st-key-mc_movelist [data-testid="stHorizontalBlock"]{gap:.35rem;flex-wrap:nowrap;}
.st-key-mc_movelist [data-testid="stColumn"]{min-width:0!important;}
.st-key-mc_movelist [data-testid="stVerticalBlock"]{gap:.15rem;}
.mc-evalgraph{background:var(--mc-surface-2);border-radius:6px;}
.st-key-play_resign button p{color:var(--mc-danger);}
div[data-testid="stHorizontalBlock"]{gap:.7rem;}
"""  # noqa: E501


def esc(text: object) -> str:
    """HTML-escape any value."""
    return html.escape(str(text), quote=True)


def html_block(*parts: str) -> str:
    """Join HTML fragments onto one line so Markdown never treats them as code."""
    return "".join(parts).replace("\n", " ")


def inject_css() -> None:
    """Inject the app stylesheet (call once per run, before other output)."""
    import streamlit as st

    css = _FONTS + _token_css() + "".join(_RULES.split("\n"))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def header_html(engine_name: Optional[str]) -> str:
    """App header with the engine status chip (``None`` = engine not installed)."""
    if engine_name:
        status = f"<span class='mc-dot-status on'></span>{esc(engine_name)} · ready"
    else:
        status = "<span class='mc-dot-status'></span>Engine not installed"
    return html_block(
        "<div class='mc-header'><div class='mc-brand'>",
        "<div class='mc-logo' aria-hidden='true'>&#9822;</div><div>",
        "<div class='t'>MindCheck</div>",
        "<div class='s'>Chess plan coach — see the plan behind every move</div>",
        f"</div></div><span class='mc-chip' style='margin:0'>{status}</span></div>",
    )


def label(text: str) -> str:
    """Small uppercase section label."""
    return f"<div class='mc-label'>{esc(text)}</div>"


def bulb_svg() -> str:
    return (
        "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' aria-hidden='true'>"
        "<path d='M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.45 1 1.15 1 1.9V16h5v-.2c0-.75"
        ".4-1.45 1-1.9A6 6 0 0 0 12 3Z' stroke='currentColor' stroke-width='1.8' "
        "stroke-linecap='round' stroke-linejoin='round'/></svg>"
    )


def class_symbol(classification: Optional[str]) -> str:
    """Short move-quality symbol (``""`` when unclassified)."""
    if not classification or classification not in CLASS_STYLE:
        return ""
    return CLASS_STYLE[classification][0]


def class_badge(classification: Optional[str], count: Optional[int] = None) -> str:
    """Tinted pill with symbol + word (colour is never the only cue)."""
    if not classification or classification not in CLASS_STYLE:
        return "<span class='mc-badge plain'>not classified</span>"
    sym, _colour, word = CLASS_STYLE[classification]
    number = "" if count is None else f"{int(count)} "
    return (
        f"<span class='mc-badge mc-q-{classification}'>"
        f"<span class='mc-sym'>{esc(sym)}</span>{number}{esc(word)}</span>"
    )


def plan_badge(plan: str, note: str = "") -> str:
    """Plan pill with a dot in the plan's colour and an optional trailing note."""
    key = plan if plan in PLAN_COLOURS else "NO_PLAN"
    extra = f" · {esc(note)}" if note else ""
    return (
        f"<span class='mc-badge mc-p-{key}'><span class='dot'></span>" f"{esc(plan)}{extra}</span>"
    )


def ambiguous_badge() -> str:
    """Shown when the model abstains instead of forcing a label."""
    return "<span class='mc-badge plain'>Strategically ambiguous</span>"


def chip(text: str, title: str = "", kind: str = "") -> str:
    """Small tag; ``title`` becomes a hover tooltip; ``kind`` is ``accent``/``gold``."""
    tip = f" title='{esc(title)}'" if title else ""
    extra = f" {kind}" if kind else ""
    return f"<span class='mc-chip{extra}'{tip}>{esc(text)}</span>"


def theme_chips(themes: Iterable[str], tips: Optional[Dict[str, str]] = None) -> str:
    """Technique chips for a list of explainer theme tags."""
    tips = tips or {}
    return "".join(chip(THEME_LABELS.get(t, t.replace("_", " ")), tips.get(t, "")) for t in themes)


def stat(value: str, caption: str) -> str:
    """Big number with a small caption."""
    return (
        f"<div class='mc-stat'><div class='v'>{esc(value)}</div>"
        f"<div class='l'>{esc(caption)}</div></div>"
    )


def rule_column(
    side: str, met: Sequence[Tuple[str, float, List[str]]], closest: Tuple[str, float]
) -> str:
    """One colour's symbolic rule checks: met plans with evidence, or the closest miss."""
    parts = [f"<div><div class='who'>{esc(side)}</div>"]
    if not met:
        plan, score = closest
        parts.append(
            f"<div class='none'>– No plan rule met (closest: {esc(plan)} {score:.2f} / 0.50).</div>"
        )
    for plan, score, evidence in met:
        lines = "".join(f"<br>✓ {esc(line)}" for line in evidence[:3])
        parts.append(f"<div class='met'>{plan_badge(plan, f'rule {score:.2f}')}{lines}</div>")
    parts.append("</div>")
    return "".join(parts)
