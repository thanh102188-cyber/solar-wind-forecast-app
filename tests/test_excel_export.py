"""Tests for forecast workbook export."""

from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
openpyxl = pytest.importorskip("openpyxl")

from src.excel_io import export_forecast_excel, forecast_export_filename


def _forecast() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "forecast_time": pd.date_range("2026-01-02 23:00", periods=2, freq="h"),
            "solar_prediction": [123.4567890123, 234.5678901234],
            "solar_lower_90": [100.0, 200.0],
            "solar_upper_90": [150.0, 270.0],
            "wind_prediction": [321.123456789, 333.987654321],
            "wind_lower_90": [300.0, 310.0],
            "wind_upper_90": [340.0, 350.0],
        }
    )


def test_forecast_export_structure_and_metadata(tmp_path: Path) -> None:
    metadata = {
        "t0": pd.Timestamp("2026-01-02 23:00"),
        "forecast_horizons": [1, 2],
        "device": "cpu",
        "mc_dropout_samples": 40,
    }
    content = export_forecast_excel(_forecast(), metadata)
    path = tmp_path / forecast_export_filename(metadata)
    path.write_bytes(content)
    workbook = openpyxl.load_workbook(path, data_only=False)
    worksheet = workbook["Dự báo"]
    metadata_sheet = workbook["Metadata"]

    assert list(worksheet.values)[0] == (
        "forecast_time",
        "solar_prediction",
        "solar_lower_90",
        "solar_upper_90",
        "wind_prediction",
        "wind_lower_90",
        "wind_upper_90",
    )
    assert worksheet.freeze_panes == "A2"
    assert worksheet.auto_filter.ref == "A1:G3"
    assert worksheet["A1"].font.bold is True
    assert worksheet["A2"].number_format == "dd/mm/yyyy hh:mm"
    assert worksheet["B2"].number_format == "0.0000000000"
    assert worksheet["B2"].value == pytest.approx(123.4567890123)
    assert metadata_sheet["A1"].value == "Trường"
    assert metadata_sheet["B2"].value == "2026-01-02T23:00:00"
    assert forecast_export_filename(metadata) == "ket_qua_du_bao_solar_wind_20260102_2300.xlsx"
