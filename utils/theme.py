import streamlit as st


def apply_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap');

    :root {
        --pa-bg: #080d14;
        --pa-surface: rgba(13, 20, 33, 0.92);
        --pa-border: rgba(52, 168, 83, 0.18);
        --pa-text: #d6dde6;        /* body text: ~12:1 contrast on bg */
        --pa-text-muted: #a3afbd;  /* captions/secondary: ~7:1 */
        --pa-heading: #f3f6fa;
        --pa-accent: #3fbf65;
        --pa-link: #6cb6ff;
        --pa-font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --pa-mono: 'JetBrains Mono', ui-monospace, Menlo, monospace;
    }

    .stApp {
        background-color: var(--pa-bg);
        background-image:
            radial-gradient(ellipse at 20% 50%, #0d2137 0%, transparent 50%),
            radial-gradient(ellipse at 80% 20%, #071a10 0%, transparent 40%),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'%3E%3Cg opacity='0.04' fill='%2334a853'%3E%3Cellipse cx='60' cy='30' rx='8' ry='12'/%3E%3Cellipse cx='60' cy='45' rx='13' ry='8'/%3E%3Cellipse cx='60' cy='58' rx='17' ry='8'/%3E%3Cellipse cx='60' cy='71' rx='20' ry='8'/%3E%3Cellipse cx='60' cy='84' rx='16' ry='7'/%3E%3Crect x='57' y='88' width='6' height='14' rx='2'/%3E%3C/g%3E%3C/svg%3E");
        background-size: auto, auto, 120px 120px;
        color: var(--pa-text);
        font-family: var(--pa-font);
    }

    /* Main content area */
    .main .block-container {
        background: var(--pa-surface);
        border: 1px solid var(--pa-border);
        border-radius: 12px;
        padding: 2rem 3rem;
        backdrop-filter: blur(12px);
    }

    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: var(--pa-font);
        font-weight: 700;
        color: var(--pa-heading) !important;
        letter-spacing: -0.01em;
        line-height: 1.25;
    }

    h1 {
        border-bottom: 1px solid rgba(52, 168, 83, 0.3);
        padding-bottom: 0.5rem;
    }

    /* General text */
    p, li, label, td, th, span, div {
        font-family: var(--pa-font);
    }
    p, li, label, td, th,
    [data-testid="stMarkdownContainer"] {
        color: var(--pa-text);
    }
    strong, b { color: var(--pa-heading); }
    [data-testid="stCaptionContainer"], small, .stCaption {
        color: var(--pa-text-muted) !important;
    }

    /* Links */
    a, a:visited { color: var(--pa-link) !important; }
    a:hover { color: #9ccfff !important; }

    /* Markdown extras: blockquotes, code, tables, rules */
    [data-testid="stMarkdownContainer"] blockquote {
        border-left: 3px solid var(--pa-accent);
        background: rgba(52, 168, 83, 0.06);
        margin: 1rem 0;
        padding: 0.5rem 1rem;
        border-radius: 0 6px 6px 0;
    }
    [data-testid="stMarkdownContainer"] blockquote p { color: var(--pa-text); }
    [data-testid="stMarkdownContainer"] code {
        font-family: var(--pa-mono);
        background: rgba(255, 255, 255, 0.08);
        color: #e6edf3;
        padding: 0.1em 0.35em;
        border-radius: 4px;
    }
    [data-testid="stMarkdownContainer"] table {
        border-collapse: collapse;
    }
    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] td {
        border: 1px solid rgba(255, 255, 255, 0.15);
        padding: 0.4rem 0.75rem;
    }
    [data-testid="stMarkdownContainer"] th { background: rgba(255, 255, 255, 0.06); }
    hr { border-color: rgba(255, 255, 255, 0.12) !important; }

    /* Images: many embedded images (e.g. Medium exports) are transparent PNGs
       with dark text, which disappear on a dark background. Give them a light
       backing so they're always legible. */
    [data-testid="stMarkdownContainer"] img,
    [data-testid="stImage"] img {
        background: #ffffff;
        padding: 6px;
        border-radius: 8px;
        max-width: 100%;
        height: auto;
    }

    /* Metrics */
    [data-testid="metric-container"], [data-testid="stMetric"] {
        background: rgba(52, 168, 83, 0.06);
        border: 1px solid rgba(52, 168, 83, 0.2);
        border-radius: 8px;
        padding: 1rem;
    }
    [data-testid="stMetricLabel"] p { color: var(--pa-text-muted); }
    [data-testid="stMetricValue"] {
        font-family: var(--pa-mono);
        color: var(--pa-accent);
        font-size: 1.8rem !important;
    }
    [data-testid="stMetricDelta"] { font-family: var(--pa-mono); }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(6, 10, 18, 0.97);
        border-right: 1px solid var(--pa-border);
    }

    /* Dataframes & tables */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--pa-border);
        border-radius: 8px;
    }

    /* Buttons */
    .stButton > button {
        background: rgba(52, 168, 83, 0.12);
        color: var(--pa-accent);
        border: 1px solid rgba(52, 168, 83, 0.35);
        border-radius: 6px;
        font-family: var(--pa-font);
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: rgba(52, 168, 83, 0.22);
        border-color: var(--pa-accent);
        color: #7ee29b;
        box-shadow: 0 0 12px rgba(52, 168, 83, 0.2);
    }

    /* Selectboxes & inputs */
    .stSelectbox > div > div,
    .stTextInput > div > div {
        background: rgba(10, 16, 28, 0.9);
        border-color: rgba(52, 168, 83, 0.25) !important;
        color: var(--pa-heading);
    }
    [data-testid="stNumberInput"] input {
        font-family: var(--pa-mono);
        color: var(--pa-accent);
    }

    /* Positive/negative colors for finance */
    .positive { color: #4cc46f; }
    .negative { color: #ff6b5e; }
    </style>
    """, unsafe_allow_html=True)


def apply_reading_typography():
    """Comfortable long-form typography for blog posts."""
    st.markdown("""
    <style>
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        font-family: 'Source Serif 4', Georgia, 'Times New Roman', serif;
        font-size: 1.12rem;
        line-height: 1.75;
        color: #dde3ea;
    }
    [data-testid="stMarkdownContainer"] p { margin-bottom: 1.1rem; }
    .main .block-container { max-width: 820px; }
    </style>
    """, unsafe_allow_html=True)
