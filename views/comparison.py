"""Vietnamese comparison tabs for a single 24-hour forecast."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.metric_card import render_metric_card
from src.charts import forecast_chart
from src.comparison import ACTUAL, MODEL, RANK, SOURCE, TIME, Comparison

COLORS = {
    ACTUAL: "#18181B", "PI-BHTF": "#2563EB", "LSTM": "#D97706", "GRU": "#15803D",
}


def _lines(report: Comparison, source: str, errors: bool = False) -> go.Figure:
    table = report.tables[source]
    names = list(report.models)
    if report.matched and not errors:
        names.insert(0, ACTUAL)
    figure = go.Figure()
    for name in names:
        column = f"Sai số tuyệt đối {name}" if errors else name
        figure.add_scatter(
            x=table[TIME], y=table[column], name=name, mode="lines+markers",
            line=dict(color=COLORS[name], width=3 if name == ACTUAL else 2),
            marker=dict(size=5), hovertemplate="%{y:,.4f}<extra></extra>",
        )
    figure.update_layout(
        template="plotly_white", height=350, margin=dict(l=10, r=10, t=12, b=10),
        legend=dict(orientation="h", y=1.12), hovermode="x unified",
        xaxis=dict(tickformat="%H:%M", hoverformat="%d/%m %H:%M"),
        yaxis_title="Sai số tuyệt đối" if errors else "Công suất",
    )
    return figure


def _scores(rows: pd.DataFrame) -> None:
    st.dataframe(
        rows.drop(columns=SOURCE), hide_index=True, use_container_width=True,
        column_config={
            key: st.column_config.NumberColumn(format="%.4f") for key in ("MAE", "RMSE", "R²")
        },
    )
    if rows["R²"].isna().any():
        st.caption("R² không xác định khi chỉ có một mốc hoặc công suất thực tế không đổi.")


def render_comparison(report: Comparison, forecast: pd.DataFrame) -> None:
    times = forecast["forecast_time"]
    st.subheader("Kết quả dự báo 24 giờ")
    st.caption(
        f"{times.iloc[0]:%d/%m/%Y %H:%M} → {times.iloc[-1]:%d/%m/%Y %H:%M} · "
        f"{report.matched}/24 giờ đã đối chiếu · Đơn vị theo dữ liệu đầu vào"
    )
    if report.supplied > report.matched:
        st.warning(f"Có {report.supplied - report.matched} mốc thực tế ngoài kỳ dự báo.")
    if not report.matched:
        st.info("Chưa có số liệu thực tế trùng giờ. Thêm dữ liệu vào actual_next_24h để đánh giá.")
    elif report.matched < 24:
        st.warning("Chỉ tính sai số trên các giờ trùng nhau. Cần đủ 24 giờ để xếp hạng.")

    overview, lines, analysis, detail = st.tabs([
        "Tổng quan", "Biểu đồ đối sánh", "Phân tích sai số", "Chi tiết dự báo",
    ])
    with overview:
        cards = st.columns(2)
        for card, (source, table) in zip(cards, report.tables.items()):
            winner = report.winners(source)
            with card:
                if winner:
                    best = report.scores.loc[report.scores[SOURCE] == source, "MAE"].min()
                    render_metric_card(f"{source} · MAE thấp nhất ({winner})", f"{best:,.4f}")
                else:
                    render_metric_card(
                        f"{source} · Đỉnh dự báo PI-BHTF", f"{table['PI-BHTF'].max():,.4f}"
                    )
        if report.matched:
            source = st.radio("Nguồn năng lượng", ["Solar", "Wind"], horizontal=True)
            _scores(report.scores.loc[report.scores[SOURCE] == source].sort_values(RANK))
            st.caption(
                "Xếp hạng theo MAE tăng dần khi đủ 3 mô hình và 24 giờ thực tế. "
                "MAE bằng nhau được đồng hạng."
            )
        else:
            st.dataframe(pd.DataFrame([
                {SOURCE: source, **{m: table[m].mean() for m in report.models}}
                for source, table in report.tables.items()
            ]), hide_index=True, use_container_width=True)
            st.caption("Công suất dự báo trung bình trong 24 giờ.")
    with lines:
        st.caption("Chọn tên đường để ẩn hoặc hiện. Kéo trên biểu đồ để phóng to.")
        for source in report.tables:
            st.markdown(f"**Công suất {source}**")
            st.plotly_chart(_lines(report, source), key=f"power_{source}", use_container_width=True)
    with analysis:
        if not report.matched:
            st.info("Cần số liệu thực tế để tính MAE, RMSE và R².")
        else:
            selected = st.radio("Phân tích theo nguồn", ["Solar", "Wind"], horizontal=True)
            rows = report.scores.loc[report.scores[SOURCE] == selected]
            winner = report.winners(selected)
            if winner:
                st.write(f"**{winner}** có MAE thấp nhất cho {selected} trong 24 giờ này.")
            bars = go.Figure()
            for _, row in rows.iterrows():
                bars.add_bar(name=row[MODEL], x=["MAE", "RMSE"], y=[row["MAE"], row["RMSE"]],
                             marker_color=COLORS[row[MODEL]])
            bars.update_layout(template="plotly_white", height=290, barmode="group",
                               margin=dict(l=10, r=10, t=16, b=10))
            st.plotly_chart(bars, use_container_width=True)
            st.markdown("**Sai số tuyệt đối theo giờ**")
            st.plotly_chart(_lines(report, selected, errors=True), use_container_width=True)
            _scores(rows)
    with detail:
        st.caption("Khoảng dự báo 90% của PI-BHTF thể hiện độ bất định của dự báo.")
        for source, table in report.tables.items():
            st.markdown(f"**{source}**")
            st.plotly_chart(forecast_chart(forecast, source.lower()), key=f"pi_{source}",
                            use_container_width=True)
            display = table if report.matched else table[[TIME, *report.models, *table.columns[-2:]]]
            st.dataframe(display, hide_index=True, use_container_width=True,
                         column_config={TIME: st.column_config.DatetimeColumn(format="DD/MM HH:mm")})
