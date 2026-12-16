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
from components.metric_card import render_metric_card
from src.charts import comparison_chart, forecast_chart
from src.config import DEPLOYMENT_DIR
from src.excel_io import export_forecast_excel, forecast_export_filename, read_actual_next_24h
from src.inference import run_inference
from src.model_loader import load_deployment


def _format_number(value: float) -> str:
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _model_artifacts_exist() -> bool:
    names = ("PI_BHTF.pt", "preprocessing.joblib", "config.json")
    return all((DEPLOYMENT_DIR / name).is_file() for name in names)


@st.cache_resource(show_spinner=False)
def _load_cached_bundle(signature: tuple[tuple[str, int, int], ...]) -> Any:
    """Cache only successful bundles, keyed by deployment artifact fingerprint."""

    del signature
    return load_deployment(DEPLOYMENT_DIR, device="cpu")


def _artifact_signature() -> tuple[tuple[str, int, int], ...]:
    names = ("PI_BHTF.pt", "preprocessing.joblib", "config.json")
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
            st.session_state.pop("forecast_result", None)
            st.session_state.pop("forecast_metadata", None)
            st.session_state.pop("excel_export_bytes", None)
        st.session_state["artifact_signature"] = signature
    if not _model_artifacts_exist():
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
        st.markdown('<div class="eyebrow">PI-BHTF · SOLAR + WIND</div>', unsafe_allow_html=True)
        st.markdown('<h1 class="page-title">Dự báo năng lượng tái tạo</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="page-description">Dự báo công suất trong 24 giờ với khoảng bất định 90%.</p>',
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
                "forecast_result",
                "forecast_metadata",
                "excel_export_bytes",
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
                st.session_state.pop("forecast_result", None)
                st.session_state.pop("forecast_metadata", None)
                st.session_state.pop("excel_export_bytes", None)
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
        info_column, action_column = st.columns([3, 1], gap="medium")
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
                "Dự báo 24 giờ",
                type="primary",
                disabled=not (valid and model_available),
                use_container_width=True,
                icon=":material/insights:",
            )
        return dataframe, valid, forecast_clicked


def _render_actual_comparison(forecast: pd.DataFrame) -> None:
    actual = st.session_state.get("actual_next_24h")
    if actual is None:
        return
    comparison = forecast.merge(actual, on="forecast_time", how="inner")
    if comparison.empty:
        st.warning("Không có mốc thời gian trùng nhau để so sánh với dữ liệu thực tế.")
        return

    st.markdown(
        '<div class="section-heading"><span>So sánh với công suất thực tế</span>'
        '<small>Đánh giá trên các mốc thời gian trùng nhau</small></div>',
        unsafe_allow_html=True,
    )
    metrics = st.columns(4)
    for index, target in enumerate(("solar", "wind")):
        error = comparison[f"{target}_prediction"] - comparison[f"{target}_actual"]
        with metrics[index * 2]:
            render_metric_card(f"MAE {target.title()}", _format_number(error.abs().mean()))
        with metrics[index * 2 + 1]:
            render_metric_card(f"RMSE {target.title()}", _format_number((error.pow(2).mean()) ** 0.5))

    charts = st.columns(2, gap="medium")
    with charts[0]:
        st.plotly_chart(
            comparison_chart(forecast, actual, "solar"),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with charts[1]:
        st.plotly_chart(
            comparison_chart(forecast, actual, "wind"),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    st.caption(f"Đã đối chiếu {len(comparison)}/{len(forecast)} mốc thời gian dự báo.")


def _render_results(forecast: pd.DataFrame, metadata: dict[str, Any]) -> None:
    st.markdown('<div class="section-heading"><span>Tổng quan dự báo</span><small>Giá trị cực đại và trung bình trong 24 giờ</small></div>', unsafe_allow_html=True)
    with st.container(border=True):
        metrics = st.columns(4, gap="medium")
        with metrics[0]:
            render_metric_card("Công suất Solar cực đại", _format_number(forecast["solar_prediction"].max()), "Đơn vị theo dữ liệu/artifact.")
        with metrics[1]:
            render_metric_card("Công suất Wind cực đại", _format_number(forecast["wind_prediction"].max()), "Đơn vị theo dữ liệu/artifact.")
        with metrics[2]:
            total_mean = (forecast["solar_prediction"] + forecast["wind_prediction"]).mean()
            render_metric_card("Công suất tổng trung bình", _format_number(total_mean), "Đơn vị theo dữ liệu/artifact.")
        with metrics[3]:
            render_metric_card(
                "Mức bao phủ danh nghĩa", "90%",
                "Mức danh nghĩa của prediction interval, không phải độ chính xác.",
            )

    st.markdown('<div class="section-heading"><span>Dự báo 24 giờ tiếp theo</span><small>Đường dự báo và khoảng bất định 90%</small></div>', unsafe_allow_html=True)
    charts = st.columns(2, gap="medium")
    with charts[0]:
        st.plotly_chart(forecast_chart(forecast, "solar"), use_container_width=True, config={"displayModeBar": False})
    with charts[1]:
        st.plotly_chart(forecast_chart(forecast, "wind"), use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div class="section-heading table-heading"><span>Chi tiết kết quả dự báo</span><small>Đơn vị theo dữ liệu/artifact</small></div>', unsafe_allow_html=True)
    display = forecast.copy()
    display["forecast_time"] = display["forecast_time"].dt.strftime("%d/%m/%Y %H:%M")
    for column in display.columns[1:]:
        display[column] = display[column].map(_format_number)
    display = display.rename(
        columns={
            "forecast_time": "Thời gian dự báo",
            "solar_prediction": "Dự báo Solar",
            "solar_lower_90": "Cận dưới Solar (90%)",
            "solar_upper_90": "Cận trên Solar (90%)",
            "wind_prediction": "Dự báo Wind",
            "wind_lower_90": "Cận dưới Wind (90%)",
            "wind_upper_90": "Cận trên Wind (90%)",
        }
    )
    st.dataframe(display, hide_index=True, use_container_width=True, height=380)
    st.caption(
        f"Khoảng dự báo: {forecast['forecast_time'].min():%d/%m/%Y %H:%M} → "
        f"{forecast['forecast_time'].max():%d/%m/%Y %H:%M} · "
        f"Thiết bị: {metadata.get('device', 'chưa xác định')} · "
        f"MC Dropout: {metadata.get('mc_dropout_samples', 'chưa xác định')} mẫu"
    )
    _render_actual_comparison(forecast)
    export_bytes = st.session_state.get("excel_export_bytes")
    if export_bytes is not None:
        st.download_button(
            "Tải kết quả Excel",
            data=export_bytes,
            file_name=forecast_export_filename(metadata),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/download:",
        )


def render_forecast_page() -> None:
    model_bundle = _get_model_bundle()
    model_available = model_bundle is not None
    _render_header(model_available)
    dataframe, valid, forecast_clicked = _render_input_section(model_available)
    if not model_available:
        render_alert(
            "Model chưa sẵn sàng. "
            + st.session_state.get("model_load_error", "artifact chưa tương thích."),
            "warning",
        )
    if forecast_clicked:
        try:
            with st.spinner("Đang xử lý dữ liệu và chạy dự báo..."):
                result = run_inference(dataframe, model_bundle)
            st.session_state["forecast_result"] = result.dataframe
            st.session_state["forecast_metadata"] = result.metadata
            st.session_state["excel_export_bytes"] = export_forecast_excel(
                result.dataframe, result.metadata
            )
            st.success("Dự báo đã hoàn tất.")
        except Exception as error:
            st.session_state.pop("forecast_result", None)
            st.session_state.pop("forecast_metadata", None)
            st.session_state.pop("excel_export_bytes", None)
            render_alert(f"Không thể thực hiện dự báo: {error}", "error")

    forecast = st.session_state.get("forecast_result")
    metadata = st.session_state.get("forecast_metadata")
    if forecast is None or metadata is None:
        render_empty_state(
            "Chưa có kết quả dự báo",
            "Tải template Excel, nhập tối thiểu 48 giờ dữ liệu lịch sử rồi upload để bắt đầu.",
        )
    else:
        _render_results(forecast, metadata)
