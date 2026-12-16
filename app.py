"""Streamlit entry point for the Renewable Energy Forecast Dashboard."""

from pathlib import Path

import streamlit as st

from src.config import APP_TITLE, STYLES_PATH
from views.forecast import _get_model_bundle, render_forecast_page


def _load_styles() -> None:
    st.markdown(
        f"<style>{Path(STYLES_PATH).read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


def _render_sidebar() -> None:
    model_ready = _get_model_bundle() is not None
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-mark">RF</div>'
            '<div><div class="brand-title">Renewable</div>'
            '<div class="brand-subtitle">Forecast</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Dự báo năng lượng**")
        st.caption(f"Model: {'sẵn sàng' if model_ready else 'chưa sẵn sàng'}")
        st.divider()
        st.caption("PI-BHTF · Solar + Wind")


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)
_load_styles()
_render_sidebar()
render_forecast_page()
