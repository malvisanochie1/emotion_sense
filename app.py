import html as _html
import os
from datetime import datetime
from textwrap import dedent

import altair as alt
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from track_utils import (
    IST,
    add_page_visited_details,
    add_prediction_details,
    create_emotionclf_table,
    create_page_visited_table,
    view_all_page_visited_details,
    view_all_prediction_details,
)

_FAVICON = "./images/favicon.jpg"
st.set_page_config(
    page_title="EmotionSense — AI Emotion Analyzer",
    page_icon=_FAVICON if os.path.exists(_FAVICON) else "🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load Model
pipe_lr = joblib.load(open("./models/emotion_classifier_pipe_lr.pkl", "rb"))


# Function
def predict_emotions(docx):
    results = pipe_lr.predict([docx])
    return results[0]


def get_prediction_proba(docx):
    results = pipe_lr.predict_proba([docx])
    return results


emotions_emoji_dict = {
    "anger": "😠",
    "disgust": "🤮",
    "fear": "😨",
    "happy": "🤗",
    "joy": "😂",
    "neutral": "😐",
    "sad": "😔",
    "sadness": "😔",
    "shame": "😳",
    "surprise": "😮",
}


# Module-level CSS — starts at column 0 so Markdown does not treat it as a code block.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --es-accent2: #0056B3;
    --es-muted: #666666;
    --es-border: rgba(0, 0, 0, 0.08);
    --es-shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.03);
    --es-shadow-md: 0 10px 30px rgba(15, 23, 42, 0.06), 0 4px 12px rgba(15, 23, 42, 0.04);
    --es-radius-sm: 10px;
    --es-radius-md: 14px;
    --es-radius-lg: 20px;
}
@media (prefers-color-scheme: dark) {
    :root {
        --es-accent2: #1E90FF;
        --es-muted: #A0AEC0;
        --es-border: rgba(255, 255, 255, 0.08);
        --es-shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.5);
        --es-shadow-md: 0 10px 30px rgba(0, 0, 0, 0.45);
    }
}

html, body, [class*="css"], .stApp, button, input, textarea, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
}

.main .block-container {
    padding-top: 2.5rem;
    padding-bottom: 5rem;
    max-width: 1180px;
}

/* -------- HERO -------- */
.es-hero { margin-bottom: 2.25rem; }
.es-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--primary-color);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.4rem 0.85rem;
    background: color-mix(in srgb, var(--primary-color) 10%, transparent);
    border: 1px solid color-mix(in srgb, var(--primary-color) 20%, transparent);
    border-radius: 100px;
    margin-bottom: 1rem;
}
.es-eyebrow::before {
    content: "";
    width: 6px; height: 6px;
    background: var(--primary-color);
    border-radius: 50%;
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--primary-color) 25%, transparent);
}
.es-title {
    font-size: clamp(1.9rem, 4vw, 2.85rem);
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.08;
    margin: 0.4rem 0 0.75rem;
    color: var(--text-color);
}
.es-gradient {
    background: linear-gradient(135deg, var(--primary-color) 0%, var(--es-accent2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.es-subtitle {
    color: var(--es-muted);
    font-size: 1.05rem;
    line-height: 1.65;
    max-width: 680px;
    margin: 0;
}

/* -------- CARDS -------- */
.es-card {
    background: var(--secondary-background-color);
    border: 1px solid var(--es-border);
    border-radius: var(--es-radius-lg);
    padding: 1.85rem;
    box-shadow: var(--es-shadow-sm);
    margin-bottom: 1.25rem;
    transition: box-shadow 0.25s ease, transform 0.2s ease;
}
.es-card:hover { box-shadow: var(--es-shadow-md); }

.es-card-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--es-muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.es-card-title {
    font-size: 1.15rem;
    font-weight: 700;
    margin-bottom: 0.55rem;
    letter-spacing: -0.015em;
    color: var(--text-color);
}
.es-card-text {
    color: var(--es-muted);
    font-size: 0.97rem;
    line-height: 1.7;
    margin: 0;
}

.es-section-heading {
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 2.25rem 0 1rem;
    color: var(--text-color);
}

/* -------- SIDEBAR -------- */
[data-testid="stSidebar"],
section[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div,
[data-testid="stSidebar"] > div > div {
    background: var(--secondary-background-color) !important;
}
[data-testid="stSidebar"] {
    border-right: 1px solid var(--es-border);
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.5rem 0.9rem !important;
}

/* Brand block */
.es-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0 0.4rem 1.25rem;
    margin-bottom: 1.1rem;
    border-bottom: 1px solid var(--es-border);
}
.es-brand-logo {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, var(--primary-color), var(--es-accent2));
    display: flex;
    align-items: center;
    justify-content: center;
    color: #fff;
    font-weight: 800;
    font-size: 1.05rem;
    box-shadow: 0 4px 12px color-mix(in srgb, var(--primary-color) 28%, transparent);
    flex-shrink: 0;
}
.es-brand-text {
    font-weight: 700;
    font-size: 0.98rem;
    letter-spacing: -0.015em;
    color: var(--text-color);
    line-height: 1.15;
}
.es-brand-sub {
    font-size: 0.66rem;
    color: var(--es-muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 3px;
}

/* Nav section heading */
.es-nav-label {
    font-size: 0.65rem;
    font-weight: 700;
    color: var(--es-muted);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    padding: 0 0.75rem;
    margin-bottom: 0.55rem;
}

/* Nav items (radio styled as links) */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 0.2rem !important;
    padding: 0 !important;
    flex-direction: column !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label {
    display: flex !important;
    align-items: center !important;
    padding: 0.6rem 0.8rem !important;
    border-radius: 10px !important;
    cursor: pointer;
    transition: background 0.15s ease, color 0.15s ease;
    margin: 0 !important;
    border: 0 !important;
    background: transparent !important;
    min-height: auto !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
    background: color-mix(in srgb, var(--primary-color) 8%, transparent) !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background: color-mix(in srgb, var(--primary-color) 14%, transparent) !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {
    color: var(--primary-color) !important;
    font-weight: 600 !important;
}
/* Hide the default radio circle — keep the nav clean */
[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child,
[data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] {
    display: none !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label > div {
    width: 100%;
}
[data-testid="stSidebar"] [role="radiogroup"] > label p {
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: var(--text-color) !important;
    margin: 0 !important;
    line-height: 1.4 !important;
}

/* Sidebar footer */
.es-side-foot {
    padding: 1rem 0.8rem 0;
    margin-top: 1.25rem;
    border-top: 1px solid var(--es-border);
    font-size: 0.75rem;
    color: var(--es-muted);
    line-height: 1.5;
}
.es-side-foot strong {
    color: var(--text-color);
    font-weight: 600;
    display: block;
    margin-bottom: 0.25rem;
    font-size: 0.8rem;
    letter-spacing: -0.005em;
}

/* -------- INPUT -------- */
[data-testid="stTextArea"] label {
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: var(--text-color) !important;
    letter-spacing: -0.005em;
}
.stTextArea textarea {
    background: var(--background-color) !important;
    border: 1.5px solid var(--es-border) !important;
    border-radius: var(--es-radius-md) !important;
    font-size: 1rem !important;
    line-height: 1.6 !important;
    padding: 1rem 1.15rem !important;
    min-height: 150px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    color: var(--text-color) !important;
    resize: vertical !important;
}
.stTextArea textarea:focus {
    border-color: var(--primary-color) !important;
    box-shadow: 0 0 0 4px color-mix(in srgb, var(--primary-color) 18%, transparent) !important;
    outline: none !important;
}
.stTextArea textarea::placeholder { color: var(--es-muted); opacity: 0.65; }

/* -------- BUTTONS -------- */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: var(--primary-color) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.72rem 1.9rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.005em !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease, filter 0.15s ease !important;
    box-shadow: 0 4px 14px color-mix(in srgb, var(--primary-color) 30%, transparent) !important;
}
.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px);
    filter: brightness(1.06);
    box-shadow: 0 8px 22px color-mix(in srgb, var(--primary-color) 40%, transparent) !important;
}
.stButton > button:active,
[data-testid="stFormSubmitButton"] > button:active {
    transform: translateY(0);
}

/* -------- RESULT -------- */
.es-result {
    background: var(--secondary-background-color);
    border: 1px solid var(--es-border);
    border-radius: var(--es-radius-lg);
    padding: 1.85rem;
    box-shadow: var(--es-shadow-sm);
    height: 100%;
}
.es-emotion-row {
    display: flex;
    align-items: center;
    gap: 1.1rem;
    margin: 0.35rem 0 1.5rem;
}
.es-emoji {
    font-size: 3.4rem;
    line-height: 1;
    filter: drop-shadow(0 2px 6px rgba(0,0,0,0.08));
}
.es-emotion-name {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    text-transform: capitalize;
    color: var(--text-color);
    line-height: 1.1;
}
.es-confidence-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.45rem;
}
.es-confidence-lbl {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--es-muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.es-confidence-val {
    font-weight: 800;
    color: var(--primary-color);
    font-size: 1.1rem;
    letter-spacing: -0.015em;
}
.es-bar {
    height: 8px;
    background: color-mix(in srgb, var(--primary-color) 10%, transparent);
    border-radius: 100px;
    overflow: hidden;
}
.es-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--primary-color), var(--es-accent2));
    border-radius: 100px;
    transition: width 0.8s cubic-bezier(0.22, 1, 0.36, 1);
}
.es-quote {
    margin-top: 0.45rem;
    padding: 0.95rem 1.1rem;
    background: var(--background-color);
    border-left: 3px solid var(--primary-color);
    border-radius: 8px;
    color: var(--text-color);
    font-size: 0.95rem;
    line-height: 1.65;
    word-wrap: break-word;
}

/* -------- STATS -------- */
.es-stat {
    background: var(--secondary-background-color);
    border: 1px solid var(--es-border);
    border-radius: var(--es-radius-md);
    padding: 1.2rem 1.35rem;
    box-shadow: var(--es-shadow-sm);
    height: 100%;
}
.es-stat-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--es-muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.es-stat-value {
    font-size: 1.85rem;
    font-weight: 800;
    margin-top: 0.3rem;
    letter-spacing: -0.025em;
    color: var(--text-color);
    line-height: 1.15;
}

/* -------- STEPS -------- */
.es-steps { display: flex; flex-direction: column; gap: 0.65rem; margin-top: 0.8rem; }
.es-step {
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
    padding: 0.75rem 0.9rem;
    background: var(--background-color);
    border-radius: 10px;
    border: 1px solid var(--es-border);
}
.es-step-num {
    width: 28px; height: 28px;
    display: flex; align-items: center; justify-content: center;
    background: color-mix(in srgb, var(--primary-color) 15%, transparent);
    color: var(--primary-color);
    border-radius: 8px;
    font-weight: 700;
    font-size: 0.85rem;
    flex-shrink: 0;
}
.es-step-text { color: var(--text-color); font-size: 0.95rem; line-height: 1.55; }
.es-step-text strong { font-weight: 600; }

/* -------- FEATURE ICON -------- */
.es-feat-icon {
    width: 46px; height: 46px;
    display: flex; align-items: center; justify-content: center;
    background: color-mix(in srgb, var(--primary-color) 12%, transparent);
    color: var(--primary-color);
    border-radius: 12px;
    font-size: 1.4rem;
    margin-bottom: 0.9rem;
}

/* -------- CHIPS & SKILLS -------- */
.es-chips { list-style: none; padding: 0; margin: 0.2rem 0 0; display: flex; flex-wrap: wrap; gap: 0.55rem; }
.es-chips li {
    padding: 0.5rem 0.95rem;
    background: color-mix(in srgb, var(--primary-color) 8%, transparent);
    color: var(--text-color);
    border-radius: 100px;
    font-size: 0.9rem;
    border: 1px solid color-mix(in srgb, var(--primary-color) 18%, transparent);
}
.es-skills {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.7rem;
    margin-top: 0.3rem;
}
.es-skill {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.85rem 1.05rem;
    background: var(--background-color);
    border: 1px solid var(--es-border);
    border-radius: 12px;
    font-weight: 500;
    color: var(--text-color);
    font-size: 0.95rem;
}
.es-skill .es-skill-ico { font-size: 1.35rem; }

/* -------- DATAFRAMES + EXPANDERS -------- */
[data-testid="stDataFrame"] {
    border: 1px solid var(--es-border);
    border-radius: var(--es-radius-md);
    overflow: hidden;
}
[data-testid="stExpander"] {
    background: var(--secondary-background-color) !important;
    border: 1px solid var(--es-border) !important;
    border-radius: var(--es-radius-md) !important;
    box-shadow: var(--es-shadow-sm);
    margin-bottom: 1.1rem;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] details > summary {
    font-weight: 600 !important;
    padding: 0.9rem 1.1rem !important;
    color: var(--text-color) !important;
}

[data-testid="stForm"] {
    border: 0 !important;
    padding: 0 !important;
    background: transparent !important;
}

/* -------- SIDEBAR POLISH (safe, no positioning) -------- */
[data-testid="stSidebar"] {
    background: var(--secondary-background-color) !important;
    border-right: 1px solid var(--es-border) !important;
    box-shadow: 12px 0 36px rgba(0, 0, 0, 0.28) !important;
}

[data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div,
[data-testid="stSidebar"] > div > div {
    background: var(--secondary-background-color) !important;
}

@media (prefers-color-scheme: dark) {
    [data-testid="stSidebar"],
    [data-testid="stSidebarContent"],
    [data-testid="stSidebar"] > div,
    [data-testid="stSidebar"] > div > div {
        background: #151820 !important;
    }
}

@media (max-width: 900px) {
    [data-testid="stSidebar"] {
        box-shadow: 18px 0 48px rgba(0, 0, 0, 0.45) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.12) !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding: 2.25rem 1rem 1.5rem !important;
    }

    .es-brand {
        margin-bottom: 1.35rem !important;
        padding-bottom: 1.35rem !important;
    }

    .es-nav-label {
        margin-top: 0.4rem !important;
        margin-bottom: 0.75rem !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label {
        padding: 0.75rem 0.9rem !important;
        margin-bottom: 0.2rem !important;
        background: rgba(255, 255, 255, 0.025) !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:hover {
        background: color-mix(in srgb, var(--primary-color) 14%, transparent) !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
        background: color-mix(in srgb, var(--primary-color) 20%, transparent) !important;
        box-shadow: inset 3px 0 0 var(--primary-color) !important;
    }

    .es-side-foot {
        margin-top: 1.6rem !important;
        padding-top: 1.2rem !important;
    }
}

/* -------- RESPONSIVE -------- */
@media (max-width: 900px) {
    .main .block-container {
        padding: 1.2rem 1rem 2.5rem !important;
        max-width: 100% !important;
    }

    .es-title {
        font-size: 1.6rem !important;
        line-height: 1.2 !important;
    }

    .es-subtitle {
        font-size: 0.92rem !important;
        line-height: 1.5 !important;
        max-width: 100% !important;
    }

    .es-hero {
        margin-bottom: 1.4rem !important;
    }

    .stTextArea textarea {
        min-height: 110px !important;
        font-size: 0.92rem !important;
    }

    .es-card,
    .es-result,
    .es-stat {
        padding: 1rem !important;
        border-radius: 12px !important;
    }

    .es-emotion-name {
        font-size: 1.4rem !important;
    }

    .es-emoji {
        font-size: 2.5rem !important;
    }

    .es-stat-value {
        font-size: 1.4rem !important;
    }
}

/* Force Streamlit sidebar to be visually solid */
[data-testid="stSidebar"],
[data-testid="stSidebar"] *,
[data-testid="stSidebarContent"],
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] > div > div {
    background-color: #151820 !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(255, 255, 255, 0.14) !important;
    box-shadow: 20px 0 60px rgba(0, 0, 0, 0.55) !important;
}

/* Keep text readable inside sidebar */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {
    color: #F7F7F7 !important;
}

/* Preserve muted sidebar helper text */
.es-brand-sub,
.es-nav-label,
.es-side-foot {
    color: #A0AEC0 !important;
}

/* Keep nav hover/active visible */
[data-testid="stSidebar"] [role="radiogroup"] > label {
    background-color: rgba(255,255,255,0.04) !important;
}

[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
    background-color: rgba(0,209,178,0.14) !important;
}

[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background-color: rgba(0,209,178,0.22) !important;
    box-shadow: inset 3px 0 0 #00D1B2 !important;
}
</style>
"""


def _md(html):
    """Inject raw HTML via Markdown, stripping common leading whitespace so
    indented source blocks are not treated as Markdown code blocks."""
    st.markdown(dedent(html), unsafe_allow_html=True)


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def render_hero(eyebrow, title_html, subtitle):
    _md(f"""
<div class="es-hero">
  <span class="es-eyebrow">{eyebrow}</span>
  <h1 class="es-title">{title_html}</h1>
  <p class="es-subtitle">{subtitle}</p>
</div>
""")


def render_sidebar():
    with st.sidebar:
        _md("""
<div class="es-brand">
  <div class="es-brand-logo">E</div>
  <div>
    <div class="es-brand-text">EmotionSense</div>
    <div class="es-brand-sub">AI Text Analyzer</div>
  </div>
</div>
<div class="es-nav-label">Navigation</div>
""")
        menu = ["Home", "Monitor", "About"]
        icons = {"Home": "🏠", "Monitor": "📊", "About": "ℹ️"}
        choice = st.radio(
            "Menu",
            menu,
            format_func=lambda x: f"{icons[x]}  {x}",
            label_visibility="collapsed",
        )
        _md("""
<div class="es-side-foot">
  <strong>Powered by ML</strong>
  Logistic Regression trained on 34k+ labeled text samples across 8 emotion classes.
</div>
""")
    return choice


def home_page():
    add_page_visited_details("Home", datetime.now(IST))

    render_hero(
        eyebrow="Real-time analysis",
        title_html='Understand emotions in <span class="es-gradient">any text</span>',
        subtitle="Paste a tweet, a customer review, or any short message. Our NLP model identifies the primary emotion and tells you how confident it is — instantly.",
    )

    with st.form(key="emotion_clf_form", clear_on_submit=False):
        raw_text = st.text_area(
            "Enter text to analyze",
            placeholder="e.g. I can't believe how amazing today has been — everything just clicked.",
            height=150,
        )
        submit_text = st.form_submit_button(label="Analyze text")

    if submit_text:
        if not raw_text.strip():
            st.warning("Please enter some text before analyzing.")
            return

        prediction = predict_emotions(raw_text)
        probability = get_prediction_proba(raw_text)
        conf = float(np.max(probability))

        add_prediction_details(raw_text, prediction, conf, datetime.now(IST))

        emoji_icon = emotions_emoji_dict.get(prediction, "🎯")
        conf_pct = f"{conf * 100:.1f}"
        # Escape user text and collapse newlines so dedent common-prefix logic
        # is not broken by unindented user-supplied lines.
        safe_text = _html.escape(raw_text).replace("\n", "<br>")

        _md("<div style='height:1.25rem'></div>")

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            _md(f"""
<div class="es-result">
  <div class="es-card-label">Detected emotion</div>
  <div class="es-emotion-row">
    <span class="es-emoji">{emoji_icon}</span>
    <span class="es-emotion-name">{prediction}</span>
  </div>
  <div class="es-confidence-top">
    <span class="es-confidence-lbl">Confidence</span>
    <span class="es-confidence-val">{conf_pct}%</span>
  </div>
  <div class="es-bar"><div class="es-bar-fill" style="width:{conf_pct}%"></div></div>
  <div class="es-card-label" style="margin-top:1.75rem;">Your text</div>
  <div class="es-quote">{safe_text}</div>
</div>
""")

        with col2:
            _md("""
<div class="es-card-label" style="margin-bottom:0.5rem;">Emotion probability distribution</div>
""")
            proba_df = pd.DataFrame(probability, columns=pipe_lr.classes_)
            proba_df_clean = proba_df.T.reset_index()
            proba_df_clean.columns = ["emotions", "probability"]

            fig = (
                alt.Chart(proba_df_clean)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("emotions", sort="-y", title=None, axis=alt.Axis(labelAngle=-25)),
                    y=alt.Y("probability", title=None, axis=alt.Axis(format=".0%", grid=True)),
                    color=alt.Color(
                        "emotions",
                        legend=None,
                        scale=alt.Scale(scheme="teals"),
                    ),
                    tooltip=[
                        alt.Tooltip("emotions", title="Emotion"),
                        alt.Tooltip("probability", title="Probability", format=".2%"),
                    ],
                )
                .properties(height=320)
                .configure_view(strokeOpacity=0)
                .configure_axis(
                    grid=True,
                    gridColor="rgba(128,128,128,0.12)",
                    domainOpacity=0,
                    labelFontSize=12,
                    labelFontWeight="normal",
                )
            )
            st.altair_chart(fig, width="stretch")


def monitor_page():
    add_page_visited_details("Monitor", datetime.now(IST))

    render_hero(
        eyebrow="Analytics",
        title_html='Usage <span class="es-gradient">monitor</span>',
        subtitle="Track page visits, prediction volume, and the distribution of detected emotions across all sessions.",
    )

    page_visited_details = pd.DataFrame(
        view_all_page_visited_details(), columns=["Page Name", "Time of Visit"]
    )
    df_emotions = pd.DataFrame(
        view_all_prediction_details(),
        columns=["Rawtext", "Prediction", "Probability", "Time_of_Visit"],
    )

    total_visits = len(page_visited_details)
    total_preds = len(df_emotions)
    if not df_emotions.empty:
        most_common = df_emotions["Prediction"].mode().iat[0]
        mc_emoji = emotions_emoji_dict.get(most_common, "")
        top_display = f"{mc_emoji} {most_common}"
    else:
        top_display = "—"

    c1, c2, c3 = st.columns(3)
    with c1:
        _md(f"""
<div class="es-stat">
  <div class="es-stat-label">Total visits</div>
  <div class="es-stat-value">{total_visits:,}</div>
</div>
""")
    with c2:
        _md(f"""
<div class="es-stat">
  <div class="es-stat-label">Predictions made</div>
  <div class="es-stat-value">{total_preds:,}</div>
</div>
""")
    with c3:
        _md(f"""
<div class="es-stat">
  <div class="es-stat-label">Top emotion</div>
  <div class="es-stat-value" style="text-transform:capitalize;">{top_display}</div>
</div>
""")

    _md("<div style='height:1.75rem'></div>")

    with st.expander("Page Metrics", expanded=True):
        st.dataframe(page_visited_details, width="stretch", hide_index=True)

        if not page_visited_details.empty:
            pg_count = (
                page_visited_details["Page Name"]
                .value_counts()
                .rename_axis("Page Name")
                .reset_index(name="Counts")
            )
            cc1, cc2 = st.columns(2)
            with cc1:
                c = (
                    alt.Chart(pg_count)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Page Name", title=None),
                        y=alt.Y("Counts", title=None),
                        color=alt.Color(
                            "Page Name",
                            legend=None,
                            scale=alt.Scale(scheme="teals"),
                        ),
                    )
                    .properties(height=300)
                    .configure_view(strokeOpacity=0)
                )
                st.altair_chart(c, width="stretch")
            with cc2:
                p = px.pie(pg_count, values="Counts", names="Page Name", hole=0.58)
                p.update_traces(textinfo="percent+label")
                p.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter", size=13),
                    margin=dict(t=20, b=10, l=10, r=10),
                    height=300,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.18),
                )
                st.plotly_chart(p, width="stretch")

    with st.expander("Emotion Classifier Metrics", expanded=True):
        st.dataframe(df_emotions, width="stretch", hide_index=True)

        if not df_emotions.empty:
            prediction_count = (
                df_emotions["Prediction"]
                .value_counts()
                .rename_axis("Prediction")
                .reset_index(name="Counts")
            )
            pc = (
                alt.Chart(prediction_count)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Prediction", title=None),
                    y=alt.Y("Counts", title=None),
                    color=alt.Color(
                        "Prediction",
                        legend=None,
                        scale=alt.Scale(scheme="teals"),
                    ),
                )
                .properties(height=320)
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(pc, width="stretch")


def about_page():
    add_page_visited_details("About", datetime.now(IST))

    render_hero(
        eyebrow="About",
        title_html='EmotionSense — <span class="text-gray-400">Social Media Emotion Analyzer</span>',
        subtitle="A smart text analysis tool built with natural language processing and machine learning to detect and classify emotions in social media posts and written text.",
    )

    _md("""
<div class="es-card">
  <div class="es-card-title">Welcome</div>
  <p class="es-card-text">Welcome to EmotionSense, a smart text analysis tool designed as part of my student project. This application uses natural language processing (NLP) and machine learning techniques to detect and classify emotions in social media posts and written text.</p>
</div>
<div class="es-card">
  <div class="es-card-title">Project Purpose</div>
  <p class="es-card-text">The goal of this project is to explore how machine learning can understand human emotions from text. Social media platforms generate massive amounts of user opinions every day, and analyzing these emotions can provide valuable insights into behavior, trends, and public sentiment.</p>
</div>
<div class="es-card">
  <div class="es-card-title">How the System Works</div>
  <p class="es-card-text" style="margin-bottom:0.9rem;">When a user inputs text, the system processes it through several steps:</p>
  <div class="es-steps">
    <div class="es-step">
      <span class="es-step-num">1</span>
      <div class="es-step-text"><strong>Clean and prepare</strong> the text data.</div>
    </div>
    <div class="es-step">
      <span class="es-step-num">2</span>
      <div class="es-step-text"><strong>Extract features</strong> using NLP techniques.</div>
    </div>
    <div class="es-step">
      <span class="es-step-num">3</span>
      <div class="es-step-text"><strong>Pass the processed data</strong> into a trained machine learning model.</div>
    </div>
    <div class="es-step">
      <span class="es-step-num">4</span>
      <div class="es-step-text"><strong>Predict</strong> the most likely emotion — displayed with a confidence score indicating how certain the model is.</div>
    </div>
  </div>
</div>
""")

    _md('<div class="es-section-heading">Core Features</div>')

    features = [
        ("🎯", "Emotion Detection", "The system identifies emotions such as happiness, sadness, anger, fear, surprise, and neutrality from user input text."),
        ("📈", "Confidence Score", "Each prediction is accompanied by a confidence level, helping users understand how reliable the result is."),
        ("✨", "Interactive Interface", "The app is designed to be easy to use, allowing anyone to input text and instantly receive results without technical knowledge."),
    ]
    cols = st.columns(3, gap="medium")
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            _md(f"""
<div class="es-card" style="height:100%;">
  <div class="es-feat-icon">{icon}</div>
  <div class="es-card-title">{title}</div>
  <p class="es-card-text">{desc}</p>
</div>
""")

    _md('<div class="es-section-heading">Use Cases</div>')
    _md("""
<div class="es-card">
  <p class="es-card-text" style="margin-bottom:0.9rem;">This project can be applied in several real-world scenarios:</p>
  <ul class="es-chips">
    <li>Analyzing public opinion on social media</li>
    <li>Understanding customer feedback and reviews</li>
    <li>Monitoring brand reputation</li>
    <li>Supporting academic research in sentiment analysis</li>
    <li>Enhancing recommendation systems</li>
  </ul>
</div>
""")

    _md('<div class="es-section-heading">About This Project</div>')
    _md("""
<div class="es-card">
  <p class="es-card-text" style="margin-bottom:1rem;">This Emotion Detection App was developed as part of a student learning project to demonstrate practical skills in:</p>
  <div class="es-skills">
    <div class="es-skill"><span class="es-skill-ico">🐍</span> Python programming</div>
    <div class="es-skill"><span class="es-skill-ico">🤖</span> Machine Learning</div>
    <div class="es-skill"><span class="es-skill-ico">💬</span> Natural Language Processing</div>
    <div class="es-skill"><span class="es-skill-ico">📊</span> Data analysis and visualization</div>
  </div>
</div>
""")


# Main Application
def main():
    inject_css()
    create_page_visited_table()
    create_emotionclf_table()

    choice = render_sidebar()

    if choice == "Home":
        home_page()
    elif choice == "Monitor":
        monitor_page()
    else:
        about_page()


if __name__ == "__main__":
    main()
