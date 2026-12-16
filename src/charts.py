"""Plotly charts for real forecast results."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


SOLAR_COLOR = "#D97706"
WIND_COLOR = "#0284C7"


def forecast_chart(
    forecast: pd.DataFrame,
    target: str,
    *,
    unit: str | None = None,
) -> go.Figure:
    """Create a linear forecast line and uncertainty band."""

    if target not in {"solar", "wind"}:
        raise ValueError("target phải là solar hoặc wind.")
    prefix = "Solar" if target == "solar" else "Wind"
    color = SOLAR_COLOR if target == "solar" else WIND_COLOR
    fill_color = "rgba(217, 119, 6, 0.14)" if target == "solar" else "rgba(2, 132, 199, 0.14)"
    prediction = f"{target}_prediction"
    lower = f"{target}_lower_90"
    upper = f"{target}_upper_90"
    suffix = f" ({unit})" if unit else ""

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=forecast["forecast_time"], y=forecast[upper], mode="lines",
        line={"width": 0}, hoverinfo="skip", showlegend=False,
    ))
    figure.add_trace(go.Scatter(
        x=forecast["forecast_time"], y=forecast[lower], mode="lines",
        line={"width": 0}, fill="tonexty", fillcolor=fill_color,
        name="Khoảng 90%", hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=forecast["forecast_time"], y=forecast[prediction], mode="lines+markers",
        line={"color": color, "width": 2}, marker={"size": 5, "color": color},
        name=f"{prefix} dự báo", customdata=forecast[[lower, upper]].to_numpy(),
        hovertemplate=(
            "Thời gian: %{x|%d/%m %H:%M}<br>"
            f"{prefix}: %{{y:,.2f}}{suffix}<br>"
            "Cận dưới: %{customdata[0]:,.2f}<br>"
            "Cận trên: %{customdata[1]:,.2f}<extra></extra>"
        ),
    ))
    figure.update_layout(
        height=330, margin={"l": 8, "r": 8, "t": 12, "b": 8},
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif", "size": 12, "color": "#09090B"},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0, "font": {"size": 11}},
        xaxis={"title": "Thời gian", "showgrid": False, "fixedrange": True},
        yaxis={"title": f"Công suất{suffix}", "showgrid": True, "gridcolor": "#F4F4F5", "fixedrange": True},
    )
    return figure


def comparison_chart(
    forecast: pd.DataFrame,
    actual: pd.DataFrame,
    target: str,
) -> go.Figure:
    """Create a forecast-versus-actual comparison chart."""

    if target not in {"solar", "wind"}:
        raise ValueError("target phải là solar hoặc wind.")
    prefix = "Solar" if target == "solar" else "Wind"
    color = SOLAR_COLOR if target == "solar" else WIND_COLOR
    prediction = f"{target}_prediction"
    actual_column = f"{target}_actual"

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=forecast["forecast_time"], y=forecast[prediction], mode="lines+markers",
        name=f"{prefix} dự báo", line={"color": color, "width": 2},
        marker={"size": 5, "color": color},
    ))
    figure.add_trace(go.Scatter(
        x=actual["forecast_time"], y=actual[actual_column], mode="lines+markers",
        name=f"{prefix} thực tế", line={"color": "#18181B", "width": 2, "dash": "dot"},
        marker={"size": 5, "color": "#18181B"},
    ))
    figure.update_layout(
        height=330, margin={"l": 8, "r": 8, "t": 12, "b": 8},
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif", "size": 12, "color": "#09090B"},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0, "font": {"size": 11}},
        xaxis={"title": "Thời gian", "showgrid": False, "fixedrange": True},
        yaxis={"title": "Công suất", "showgrid": True, "gridcolor": "#F4F4F5", "fixedrange": True},
    )
    return figure
