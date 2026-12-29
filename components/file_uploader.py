"""File upload and template download components."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any

import streamlit as st

from src.excel_io import TEMPLATE_FILENAME, create_excel_template
from src.validation import ValidationResult, validate_excel_file


@st.cache_data(show_spinner=False)
def template_bytes() -> bytes:
    """Build template bytes without creating a project artifact."""

    with TemporaryDirectory() as directory:
        path = create_excel_template(Path(directory) / TEMPLATE_FILENAME)
        return path.read_bytes()


def render_file_uploader() -> Any:
    """Render the .xlsx uploader and return the uploaded file."""

    header_column, action_column = st.columns([5, 1], gap="medium")
    with header_column:
        st.markdown('<div class="field-label">Tệp dữ liệu Excel</div>', unsafe_allow_html=True)
        st.caption(
            "Điền ít nhất 48 giờ liên tiếp vào history_48h. Để đối sánh, "
            "nhập thời gian và công suất Solar, Wind của 24 giờ kế tiếp "
            "vào actual_next_24h, cùng đơn vị với lịch sử."
        )
    with action_column:
        st.markdown('<div class="field-label">File mẫu</div>', unsafe_allow_html=True)
        st.download_button(
            "Tải file mẫu",
            data=template_bytes(),
            file_name=TEMPLATE_FILENAME,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            icon=":material/download:",
        )
    return st.file_uploader(
        "Kéo thả file Excel hoặc chọn từ máy tính",
        type=["xlsx"],
        label_visibility="collapsed",
        key="forecast_excel_uploader",
    )


def validate_uploaded_file(uploaded_file: Any) -> ValidationResult:
    """Validate an UploadedFile through the existing validation module."""

    with NamedTemporaryFile(suffix=".xlsx", delete=False) as temporary:
        temporary.write(uploaded_file.getvalue())
        temporary_path = Path(temporary.name)
    try:
        return validate_excel_file(temporary_path)
    finally:
        temporary_path.unlink(missing_ok=True)
