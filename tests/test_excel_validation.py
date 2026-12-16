"""Unit tests for the Phase 03 Excel template and validation contract."""

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from src.excel_io import CANONICAL_HEADERS, VIETNAMESE_HEADERS, create_excel_template
from src.validation import validate_dataframe, validate_excel_file


def _valid_frame(rows: int = 48) -> pd.DataFrame:
    values = {header: [float(index) for index in range(rows)] for header in CANONICAL_HEADERS[1:]}
    values["timestamp"] = pd.date_range("2026-01-01", periods=rows, freq="h")
    return pd.DataFrame(values, columns=CANONICAL_HEADERS)


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame([VIETNAMESE_HEADERS]).to_excel(writer, index=False, header=False)
        pd.DataFrame([CANONICAL_HEADERS]).to_excel(writer, index=False, header=False, startrow=1)
        frame.to_excel(writer, index=False, header=False, startrow=2)


def test_template_structure_and_formatting(tmp_path: Path) -> None:
    path = create_excel_template(tmp_path / "template_du_bao_solar_wind.xlsx")
    workbook = load_workbook(path)
    worksheet = workbook.active
    assert list(worksheet.iter_rows(min_row=1, max_row=1, values_only=True))[0] == VIETNAMESE_HEADERS
    assert list(worksheet.iter_rows(min_row=2, max_row=2, values_only=True))[0] == CANONICAL_HEADERS
    assert worksheet.row_dimensions[2].hidden is True
    assert worksheet.freeze_panes == "A3"
    assert worksheet["A1"].font.bold is True
    assert worksheet["A3"].number_format == "dd/mm/yyyy hh:mm"
    assert worksheet.max_row == 50
    assert worksheet["A3"].border.left.style == "thin"


def test_valid_excel_file_and_trailing_blank_rows(tmp_path: Path) -> None:
    path = tmp_path / "input.xlsx"
    _write_frame(path, _valid_frame())
    result = validate_excel_file(path)
    assert result.is_valid is True
    assert result.record_count == 48
    assert result.start_time == pd.Timestamp("2026-01-01 00:00:00")
    assert result.end_time == pd.Timestamp("2026-01-02 23:00:00")
    assert result.dataframe is not None


def test_schema_missing_and_duplicate_headers(tmp_path: Path) -> None:
    path = tmp_path / "invalid_schema.xlsx"
    frame = _valid_frame()
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame([(*VIETNAMESE_HEADERS[:-1], "Mật độ không khí")]).to_excel(
            writer, index=False, header=False
        )
        pd.DataFrame([(*CANONICAL_HEADERS[:-1], "wind_speed")]).to_excel(
            writer, index=False, header=False, startrow=1
        )
        frame.to_excel(writer, index=False, header=False, startrow=2)
    result = validate_excel_file(path)
    assert result.is_valid is False
    assert any("trùng" in error for error in result.errors)


def test_rejects_too_few_records_and_timestamp_gap() -> None:
    frame = _valid_frame(48)
    frame.loc[20:, "timestamp"] += pd.Timedelta(hours=1)
    frame = frame.iloc[:47]
    result = validate_dataframe(frame)
    assert result.is_valid is False
    assert any("tối thiểu" in error for error in result.errors)
    assert any("1 giờ" in error for error in result.errors)


def test_rejects_invalid_duplicate_and_decreasing_timestamp() -> None:
    frame = _valid_frame()
    frame.loc[5, "timestamp"] = frame.loc[4, "timestamp"]
    result = validate_dataframe(frame)
    assert result.is_valid is False
    assert any("trùng" in error for error in result.errors)
    assert any("không tăng dần" in error for error in result.errors)


def test_rejects_non_numeric_and_infinity() -> None:
    frame = _valid_frame()
    frame.loc[4, "wind_speed"] = "không phải số"
    frame.loc[5, "air_density"] = float("inf")
    result = validate_dataframe(frame)
    assert result.is_valid is False
    assert any("wind_speed" in error and "số" in error for error in result.errors)
    assert any("air_density" in error and "Infinity" in error for error in result.errors)


def test_missing_numeric_values_are_preserved_for_contract_preprocessing() -> None:
    frame = _valid_frame()
    frame.loc[10, "temperature"] = None
    result = validate_dataframe(frame)
    assert result.is_valid is True
    assert pd.isna(result.dataframe.loc[10, "temperature"])
