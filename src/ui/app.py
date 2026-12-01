"""MindCheck Streamlit application.

Entry point::

    streamlit run src/ui/app.py

Modes (switcher at the top of the page):

* **Review** — step through a sample or imported game: engine review, move
  explanations and techniques, accuracy for both players, and the model's
  strategic plan at every ply.
* **Play** — play Stockfish (or a friend) with a live evaluation bar, a review
  of your last move and the model's reading of your plan.
* **Guess the move** — predict a master's moves and compare.
* **About** — the six plans, the models and their measured performance.

Owner: Muhammad Ali (24I-3158).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from src.ui.game_loader import LOADER_STATE_KEYS  # noqa: E402
from src.ui.inference_runner import DEFAULT_MODEL_KEY, MODEL_SPECS, available_models  # noqa: E402
from src.ui.services import STRENGTHS, get_chess_engine  # noqa: E402
from src.ui.style import inject_css  # noqa: E402

MODES = ["Review", "Play", "Guess the move", "About"]
_MODE_ICONS = {"Review": "🔍", "Play": "♟", "Guess the move": "🎯", "About": "ℹ"}

#: Widget keys whose values must survive switching to a mode that does not draw them.
_PERSISTENT_KEYS = LOADER_STATE_KEYS + (
    "model_key",
    "analysis_strength",
    "play_opp",
    "play_color",
    "play_skill",
    "play_hint",
    "guess_side",
    "guess_start",
    "guess_hint",
    "review_flip",
    "review_plan_squares",
)
_DEFAULTS = {
    "mode": "Review",
    "current_ply": 0,
    "is_playing": False,
    "analysis_strength": "Fast",
    "play_skill": 5,
    "play_color": "White",
    "guess_side": "White",
    "guess_start": 1,
    "guess_hint": True,
}

st.set_page_config(
    page_title="MindCheck · Chess Plan Coach",
    layout="wide",
    page_icon="♟️",
    initial_sidebar_state="expanded",
)
inject_css()

for _k in _PERSISTENT_KEYS:
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
for _k, _v in _DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

# ── Header + mode switcher ───────────────────────────────────────────────────

st.markdown(
    "<div class='mc-hero'><span class='t'>♟ MindCheck</span>"
    "<span class='s'>Chess plan coach — see the strategic plan behind every move, "
    "find your mistakes, learn from the masters.</span></div>",
    unsafe_allow_html=True,
)
mode = st.segmented_control(
    "Mode",
    MODES,
    key="mode",
    required=True,
    format_func=lambda m: f"{_MODE_ICONS[m]}  {m}",
    label_visibility="collapsed",
)
mode = mode or "Review"

# ── Sidebar: analysis settings ───────────────────────────────────────────────

# The game picker goes first in the sidebar; views fill this slot.
game_area = st.sidebar.container() if mode in ("Review", "Guess the move") else None

avail = available_models()
usable = [k for k in MODEL_SPECS if avail[k]]
model_key = DEFAULT_MODEL_KEY
if mode != "About":
    st.sidebar.markdown("#### Plan model")
    if usable:
        if st.session_state.get("model_key") not in usable:
            st.session_state["model_key"] = (
                DEFAULT_MODEL_KEY if DEFAULT_MODEL_KEY in usable else usable[0]
            )
        model_key = st.sidebar.selectbox(
            "Plan model",
            usable,
            key="model_key",
            format_func=lambda k: MODEL_SPECS[k].label,
            label_visibility="collapsed",
        )
        st.sidebar.caption(MODEL_SPECS[model_key].description)
    else:
        st.sidebar.error("No model checkpoint found — plan recognition is unavailable.")
    for k in MODEL_SPECS:
        if not avail[k]:
            st.sidebar.caption(
                f"⚠ {MODEL_SPECS[k].label} unavailable: "
                f"`{MODEL_SPECS[k].checkpoint.name}` not found."
            )

engine = get_chess_engine()
if mode in ("Review",):
    st.sidebar.markdown("#### Engine review")
    st.sidebar.select_slider(
        "Analysis strength",
        options=list(STRENGTHS),
        key="analysis_strength",
        help="Stockfish depth per position: Fast 10 · Normal 14 · Deep 18.",
        disabled=not engine.available,
    )
depth = STRENGTHS.get(str(st.session_state.get("analysis_strength")), STRENGTHS["Fast"])

with st.sidebar:
    if mode != "About":
        st.markdown("---")
    if engine.available:
        st.caption(f"🟢 Engine: {engine.engine_name or 'Stockfish'}")
    else:
        st.caption("⚪ Engine: not installed (see About for setup)")

# ── Dispatch ─────────────────────────────────────────────────────────────────

if mode == "Review":
    from src.ui.views.review import render_review

    render_review(model_key, depth, game_area)
elif mode == "Play":
    from src.ui.views.play import render_play

    render_play(model_key)
elif mode == "Guess the move":
    from src.ui.views.guess import render_guess

    render_guess(model_key, game_area)
else:
    from src.ui.views.about import render_about

    render_about()
