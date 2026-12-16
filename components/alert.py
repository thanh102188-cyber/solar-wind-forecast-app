"""Localized alert presentation helper."""

import streamlit as st


def render_alert(message: str, kind: str = "info") -> None:
    renderers = {
        "success": st.success,
        "warning": st.warning,
        "error": st.error,
        "info": st.info,
    }
    renderers.get(kind, st.info)(message)
