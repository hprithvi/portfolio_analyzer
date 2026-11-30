import streamlit as st

# Design note: Streamlit applies the active theme (light/dark, chosen from the
# app's Settings menu) to backgrounds and text itself. This CSS deliberately
# does NOT hardcode background or text colours; it only layers translucent
# accents and inherits text colour, so it reads well in both themes.


def apply_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap');

    :root {
        --pa-accent: #2e9e52;                    /* readable on white and on near-black */
        --pa-accent-soft: rgba(46, 158, 82, 0.10);
        --pa-accent-line: rgba(46, 158, 82, 0.35);
        --pa-neutral-soft: rgba(128, 128, 128, 0.10);
        --pa-neutral-line: rgba(128, 128, 128, 0.30);
        --pa-font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --pa-mono: 'JetBrains Mono', ui-monospace, Menlo, monospace;
    }

    /* Background: keep Streamlit's theme colour, add translucent accents on top */
    .stApp {
        background-image:
            radial-gradient(ellipse at 20% 50%, rgba(40, 110, 200, 0.07) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 20%, rgba(46, 158, 82, 0.07) 0%, transparent 40%);
        font-family: var(--pa-font);
        isolation: isolate;  /* lets the ::before pattern sit above the bg, below content */
    }

    /* Conifer pattern. It's a mask filled with a mix of the theme's text colour
       and green: dark green on the light theme, soft light green on the dark one. */
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: -1;
        pointer-events: none;
        background-color: #2e7d46;
        background-color: color-mix(in srgb, currentColor 45%, #2e7d46);
        opacity: 0.09;
        -webkit-mask-image: var(--pa-conifer);
        mask-image: var(--pa-conifer);
        -webkit-mask-size: 120px 120px;
        mask-size: 120px 120px;
        -webkit-mask-repeat: repeat;
        mask-repeat: repeat;
    }
    :root {
        --pa-conifer: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'%3E%3Cg fill='%23000'%3E%3Cellipse cx='60' cy='30' rx='8' ry='12'/%3E%3Cellipse cx='60' cy='45' rx='13' ry='8'/%3E%3Cellipse cx='60' cy='58' rx='17' ry='8'/%3E%3Cellipse cx='60' cy='71' rx='20' ry='8'/%3E%3Cellipse cx='60' cy='84' rx='16' ry='7'/%3E%3Crect x='57' y='88' width='6' height='14' rx='2'/%3E%3C/g%3E%3C/svg%3E");
    }

    .main .block-container {
        border: 1px solid var(--pa-accent-line);
        border-radius: 12px;
        padding: 2rem 3rem;
        margin-top: 1rem;
    }

    /* Typography: inherit colour from the active theme */
    p, li, label, td, th, span, div, input, textarea, button {
        font-family: var(--pa-font);
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: var(--pa-font);
        font-weight: 700;
        color: inherit;
        letter-spacing: -0.01em;
        line-height: 1.25;
    }
    h1 {
        border-bottom: 1px solid var(--pa-accent-line);
        padding-bottom: 0.5rem;
    }

    /* Markdown extras */
    [data-testid="stMarkdownContainer"] blockquote {
        border-left: 3px solid var(--pa-accent);
        background: var(--pa-accent-soft);
        margin: 1rem 0;
        padding: 0.5rem 1rem;
        border-radius: 0 6px 6px 0;
    }
    [data-testid="stMarkdownContainer"] code {
        font-family: var(--pa-mono);
        background: var(--pa-neutral-soft);
        color: inherit;
        padding: 0.1em 0.35em;
        border-radius: 4px;
    }
    [data-testid="stMarkdownContainer"] table { border-collapse: collapse; }
    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] td {
        border: 1px solid var(--pa-neutral-line);
        padding: 0.4rem 0.75rem;
    }
    [data-testid="stMarkdownContainer"] th { background: var(--pa-neutral-soft); }

    /* Images: many are transparent PNGs with dark text. A white backing keeps
       them legible in dark mode and is invisible in light mode. */
    [data-testid="stMarkdownContainer"] img,
    [data-testid="stImage"] img {
        background: #ffffff;
        padding: 6px;
        border-radius: 8px;
        border: 1px solid var(--pa-neutral-line);
        max-width: 100%;
        height: auto;
    }

    /* Metrics */
    [data-testid="metric-container"], [data-testid="stMetric"] {
        background: var(--pa-accent-soft);
        border: 1px solid var(--pa-accent-line);
        border-radius: 8px;
        padding: 1rem;
    }
    [data-testid="stMetricValue"] {
        font-family: var(--pa-mono);
        color: var(--pa-accent);
        font-size: 1.8rem !important;
    }
    [data-testid="stMetricDelta"] { font-family: var(--pa-mono); }

    /* Sidebar: keep the theme's own background, add a divider */
    [data-testid="stSidebar"] { border-right: 1px solid var(--pa-accent-line); }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--pa-accent-line);
        border-radius: 8px;
    }

    /* Buttons: theme text colour on a soft green tint */
    .stButton > button {
        background: var(--pa-accent-soft);
        color: inherit;
        border: 1px solid var(--pa-accent-line);
        border-radius: 6px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: rgba(46, 158, 82, 0.20);
        border-color: var(--pa-accent);
        color: inherit;
    }

    [data-testid="stNumberInput"] input { font-family: var(--pa-mono); }

    /* Blog: post titles are links but should read as headings */
    h3.blog-title { margin: 0.25rem 0 0.1rem; border: none; }
    h3.blog-title a, h3.blog-title a:visited {
        color: inherit !important;
        text-decoration: none;
    }
    h3.blog-title a:hover {
        color: var(--pa-accent) !important;
        text-decoration: underline;
        text-underline-offset: 4px;
    }
    a.blog-back {
        color: var(--pa-accent) !important;
        text-decoration: none;
        font-weight: 500;
    }
    a.blog-back:hover { text-decoration: underline; }

    .positive { color: #2e9e52; }
    .negative { color: #d93a2b; }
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
    }
    [data-testid="stMarkdownContainer"] p { margin-bottom: 1.1rem; }
    .main .block-container { max-width: 820px; }

    /* Plain reading background: drop the conifer pattern and gradients so only
       the theme's own light/dark background colour shows. */
    .stApp { background-image: none !important; }
    .stApp::before { display: none !important; }
    </style>
    """, unsafe_allow_html=True)
