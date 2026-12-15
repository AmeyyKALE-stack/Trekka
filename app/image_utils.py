"""Product image helper for the Trekka Streamlit app.

Usage in app.py:
    from image_utils import show_image
    show_image(row["image_url"], caption=row["product_name"])
"""
from pathlib import Path

import requests
import streamlit as st

PLACEHOLDER = Path(__file__).parent / "assets" / "placeholder.png"
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def _fetch(url: str):
    """Download the image on the server (avoids hotlink blocking). Returns bytes, or None if it fails."""
    try:
        r = requests.get(url, headers=_HEADERS, timeout=8)
        if r.ok and r.headers.get("Content-Type", "").startswith("image/") and len(r.content) > 500:
            return r.content
    except requests.RequestException:
        pass
    return None


def show_image(url, caption=None, **kwargs):
    """Show a product image; use the placeholder when the URL is blank or the link is dead."""
    data = _fetch(url) if isinstance(url, str) and url.startswith("http") else None
    src = data if data else str(PLACEHOLDER)
    try:
        st.image(src, caption=caption, width="stretch", **kwargs)
    except TypeError:  # older Streamlit versions
        st.image(src, caption=caption, use_container_width=True, **kwargs)
