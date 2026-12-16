"""Streamlit entry point for the Renewable Energy Forecast Dashboard."""

from pathlib import Path

import streamlit as st

from src.config import APP_TITLE, STYLES_PATH
from views.forecast import render_forecast_page


def _load_styles() -> None:
    st.markdown(
        f"<style>{Path(STYLES_PATH).read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=None,
    layout="wide",
)
_load_styles()
render_forecast_page()
