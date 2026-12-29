"""Renewable energy forecast dashboard view."""

from __future__ import annotations

import hashlib
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from components.alert import render_alert
from components.empty_state import render_empty_state
from components.file_uploader import render_file_uploader, validate_uploaded_file
from src.baselines import BASELINES, load_baseline
from src.comparison import compare, export_comparison
from src.config import DEPLOYMENT_DIR
from src.excel_io import forecast_export_filename, read_actual_next_24h
from src.inference import run_inference
from src.model_loader import load_deployment
from views.comparison import render_comparison

REQUIRED = ("PI_BHTF.pt", "preprocessing.joblib", "config.json")


@st.cache_resource(show_spinner=False)
def _load_cached_bundle(signature: tuple[tuple[str, int, int], ...]) -> Any:
    """Cache loaded models and availability by deployment artifact fingerprint."""

    del signature
    bundle = load_deployment(DEPLOYMENT_DIR, device="cpu")
    models = {}
    warnings = []
    for name in BASELINES:
        path = DEPLOYMENT_DIR / f"{name}.pt"
        if not path.is_file():
            warnings.append(f"Thiếu {path.name}.")
            continue
        try:
            models[name] = load_baseline(path, bundle.preprocessing)
        except Exception as error:
            warnings.append(f"Không thể nạp {name}: {error}")
    return bundle, models, warnings


def _artifact_signature() -> tuple[tuple[str, int, int], ...]:
    names = (*REQUIRED, *(f"{name}.pt" for name in BASELINES))
    return tuple(
        (name, path.stat().st_mtime_ns, path.stat().st_size)
        for name in names
        for path in [DEPLOYMENT_DIR / name]
        if path.is_file()
    )


def _get_model_bundle() -> Any:
    signature = _artifact_signature()
    if st.session_state.get("artifact_signature") != signature:
        if "artifact_signature" in st.session_state:
            st.session_state.pop("comparison_result", None)
        st.session_state["artifact_signature"] = signature
    if not all((DEPLOYMENT_DIR / name).is_file() for name in REQUIRED):
        st.session_state["model_load_error"] = (
            "Thiếu một hoặc nhiều artifact trong artifacts/deployment: "
            "PI_BHTF.pt, preprocessing.joblib, config.json."
        )
        return None
    try:
        bundle = _load_cached_bundle(signature)
        st.session_state.pop("model_load_error", None)
        return bundle
    except Exception as error:
        st.session_state["model_load_error"] = str(error)
        return None


def _render_header(model_available: bool) -> None:
    header, status = st.columns([4, 1], gap="large")
    with header:
        st.markdown('<div class="eyebrow">PI-BHTF · LSTM · GRU</div>', unsafe_allow_html=True)
        st.markdown('<h1 class="page-title">Dự báo năng lượng tái tạo</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="page-description">Dự báo Solar và Wind trong 24 giờ và đối chiếu với công suất thực tế.</p>',
            unsafe_allow_html=True,
        )
    with status:
        state = "Sẵn sàng" if model_available else "Chưa sẵn sàng"
        state_class = "status-ready" if model_available else "status-warning"
        st.markdown(
            f'<div class="model-status {state_class}">'
            '<span class="status-dot"></span>'
            f'<span><strong>Trạng thái mô hình</strong><small>{state}</small></span></div>',
            unsafe_allow_html=True,
        )


def _render_input_section(model_available: bool) -> tuple[pd.DataFrame | None, bool, bool]:
    st.markdown('<div class="section-heading"><span>Dữ liệu đầu vào</span><small>Tối thiểu 48 giờ dữ liệu lịch sử liên tiếp</small></div>', unsafe_allow_html=True)
    with st.container(border=True, key="input_panel"):
        uploaded = render_file_uploader()
        dataframe = None
        valid = False
        if uploaded is None:
            for key in (
                "forecast_upload_key",
                "validation_result",
                "validated_dataframe",
                "comparison_result",
                "actual_next_24h",
                "actual_next_24h_errors",
            ):
                st.session_state.pop(key, None)
        else:
            upload_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
            upload_key = f"{uploaded.name}:{upload_hash}"
            if st.session_state.get("forecast_upload_key") != upload_key:
                st.session_state["forecast_upload_key"] = upload_key
                validation = validate_uploaded_file(uploaded)
                st.session_state["validation_result"] = validation
                st.session_state["validated_dataframe"] = validation.dataframe
                actual, actual_errors = read_actual_next_24h(BytesIO(uploaded.getvalue()))
                st.session_state["actual_next_24h"] = actual
                st.session_state["actual_next_24h_errors"] = actual_errors
                st.session_state.pop("comparison_result", None)
            validation = st.session_state.get("validation_result")
            for error in st.session_state.get("actual_next_24h_errors", []):
                st.warning(f"Không thể so sánh với dữ liệu thực tế: {error}")
            if validation.is_valid and validation.dataframe is not None:
                valid = True
                dataframe = st.session_state.get("validated_dataframe")
                st.markdown(
                    f'<div class="validation-summary"><strong>Dữ liệu hợp lệ</strong>'
                    f'<span>{validation.record_count} bản ghi</span>'
                    f'<span>{validation.start_time:%d/%m/%Y %H:%M} → {validation.end_time:%d/%m/%Y %H:%M}</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                for error in validation.errors:
                    st.error(error)

        st.divider()
        info_column, action_column = st.columns([2, 1], gap="medium")
        with info_column:
            if valid:
                st.markdown(
                    '<div class="forecast-window"><span>Khoảng thời gian dự báo</span>'
                    '<strong>24 giờ tiếp theo</strong></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Chọn file hợp lệ để bắt đầu dự báo.")
        with action_column:
            forecast_clicked = st.button(
                "Dự báo và so sánh",
                type="primary",
                disabled=not (valid and model_available),
                use_container_width=True,
                icon=":material/insights:",
            )
        return dataframe, valid, forecast_clicked


def render_forecast_page() -> None:
    loaded = _get_model_bundle()
    _render_header(loaded is not None)
    dataframe, valid, clicked = _render_input_section(loaded is not None)
    if loaded is None:
        render_alert(st.session_state["model_load_error"], "warning")
        return
    bundle, models, warnings = loaded
    for warning in warnings:
        st.warning(f"{warning} Chỉ dự báo với các mô hình khả dụng, không xếp hạng.")
    if clicked and valid:
        try:
            with st.spinner("Đang dự báo và đối chiếu dữ liệu..."):
                result = run_inference(dataframe, bundle, baselines=models)
                report = compare(result.dataframe, st.session_state.get("actual_next_24h"))
                export = export_comparison(report, result.metadata)
            st.session_state["comparison_result"] = (result, report, export)
        except Exception as error:
            st.session_state.pop("comparison_result", None)
            render_alert(f"Không thể thực hiện dự báo: {error}", "error")
            return

    cached = st.session_state.get("comparison_result")
    if cached is None:
        render_empty_state(
            "Chưa có kết quả dự báo",
            "Tải file mẫu, nhập tối thiểu 48 giờ lịch sử rồi tải lên để bắt đầu.",
        )
        return
    result, report, export = cached
    render_comparison(report, result.dataframe)
    st.download_button(
        "Tải báo cáo so sánh Excel",
        data=export,
        file_name=forecast_export_filename(result.metadata),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/download:",
    )
