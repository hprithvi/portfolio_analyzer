import streamlit as st
import re
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.theme import apply_theme, apply_reading_typography

st.set_page_config(page_title="Blog", page_icon="📝", layout="wide")
apply_theme()

BLOGS_DIR = Path(__file__).resolve().parent.parent / "blogs"

YAML_FRONT_MATTER = re.compile(r'\A---\s*\n(.*?)\n---\s*\n', re.DOTALL)
COMMENT_META = re.compile(r'<!--\s*(\w+):\s*(.+?)\s*-->\n?')
# Exported posts repeat the title/summary, then separate the real body with "---\n\n---".
EXPORT_SEPARATOR = re.compile(r'\n---\s*\n\s*\n---\s*\n')


def _clean(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return " ".join(value.split())  # collapse multi-line titles


def parse_front_matter(content):
    """Return (metadata, body). Supports YAML front matter and <!-- key: value --> comments."""
    metadata = {}
    body = content

    m = YAML_FRONT_MATTER.match(content)
    if m:
        body = content[m.end():]
        # Split on lines that start a new "key:" so quoted values may span lines.
        for key, value in re.findall(r'^(\w+):(.*?)(?=^\w+:|\Z)', m.group(1), re.MULTILINE | re.DOTALL):
            metadata[key] = _clean(value)

    for key, value in COMMENT_META.findall(body):
        metadata.setdefault(key, _clean(value))
    body = COMMENT_META.sub('', body)

    return metadata, body.strip()


def extract_summary(body):
    """Use the first blockquote line as a summary if none is given."""
    m = re.search(r'^>\s*(.+)$', body, re.MULTILINE)
    return m.group(1).strip() if m else ""


def strip_export_header(body):
    """Drop the duplicated title/summary block that precedes the real body in exported posts."""
    parts = EXPORT_SEPARATOR.split(body, maxsplit=1)
    if len(parts) != 2:
        return body
    # The title is already rendered above, so drop a repeated leading heading.
    return re.sub(r'\A#{1,6}\s.*\n+', '', parts[1].strip())


def load_posts():
    """Load all .md files from the blogs directory, sorted by date (newest first)."""
    posts = []
    if not BLOGS_DIR.exists():
        return posts
    for md_file in BLOGS_DIR.glob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        meta, body = parse_front_matter(content)
        posts.append({
            "filename": md_file.name,
            "title": meta.get("title", md_file.stem.replace("-", " ").title()),
            "date": meta.get("date", ""),
            "source": meta.get("source", ""),
            "summary": meta.get("summary") or extract_summary(body),
            "body": body,
        })
    posts.sort(key=lambda p: p["date"], reverse=True)
    return posts


def show_listing(posts):
    """Render the blog listing view with cards for each post."""
    st.title("📝 Blog")
    st.markdown("Thoughts on investing, portfolio strategy, and market analysis.")
    st.markdown("---")

    if not posts:
        st.info("No blog posts yet. Add `.md` files to the `blogs/` folder to get started.")
        return

    for post in posts:
        with st.container():
            st.subheader(post["title"])
            if post["date"]:
                st.caption(post["date"])
            if post["summary"]:
                st.markdown(post["summary"])
            if st.button("Read →", key=f"read_{post['filename']}"):
                st.session_state.selected_post = post["filename"]
                st.rerun()
            st.markdown("---")


def show_post(posts, filename):
    """Render a single blog post."""
    post = next((p for p in posts if p["filename"] == filename), None)
    if post is None:
        st.error("Post not found.")
        return

    apply_reading_typography()

    if st.button("← Back to all posts"):
        st.session_state.selected_post = None
        st.rerun()

    st.title(post["title"])
    byline = [post["date"]] if post["date"] else []
    if post["source"]:
        byline.append(f"[Originally published on Medium]({post['source']})")
    if byline:
        st.caption(" · ".join(byline))

    st.markdown(strip_export_header(post["body"]))


def main():
    if "selected_post" not in st.session_state:
        st.session_state.selected_post = None

    posts = load_posts()

    if st.session_state.selected_post:
        show_post(posts, st.session_state.selected_post)
    else:
        show_listing(posts)


main()
