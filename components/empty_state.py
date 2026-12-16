"""Empty state component."""

import streamlit as st


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f'<div class="empty-state"><div class="empty-state-title">{title}</div>'
        f'<div class="empty-state-copy">{message}</div></div>',
        unsafe_allow_html=True,
    )
