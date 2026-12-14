"""Minimal Streamlit entry point for Phase 01."""

import streamlit as st

from src.config import APP_TITLE


st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.info("Project đã được khởi tạo. Chức năng dự báo sẽ được triển khai ở các Phase sau.")

