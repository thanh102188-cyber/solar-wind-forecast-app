"""Tests for the optional actual_next_24h workbook sheet."""

from io import BytesIO

import pandas as pd

from src.excel_io import read_actual_next_24h


def _workbook_bytes(include_actual: bool) -> BytesIO:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame({"Thời gian": ["31/12/2019 00:00"]}).to_excel(
            writer,
            sheet_name="history_48h",
            index=False,
        )
        if include_actual:
            pd.DataFrame(
                {
                    "Thời gian": pd.date_range("2019-12-31", periods=2, freq="h"),
                    "Công suất Solar": [10.0, 20.0],
                    "Công suất Wind": [30.0, 40.0],
                }
            ).to_excel(writer, sheet_name="actual_next_24h", index=False)
    output.seek(0)
    return output


def test_reads_optional_actual_sheet() -> None:
    actual, errors = read_actual_next_24h(_workbook_bytes(include_actual=True))

    assert errors == []
    assert actual is not None
    assert list(actual.columns) == ["forecast_time", "solar_actual", "wind_actual"]
    assert actual["solar_actual"].tolist() == [10.0, 20.0]


def test_missing_actual_sheet_is_not_an_error() -> None:
    actual, errors = read_actual_next_24h(_workbook_bytes(include_actual=False))

    assert actual is None
    assert errors == []


def test_skips_hidden_canonical_schema_row() -> None:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(
            {
                "Thời gian": ["timestamp", "31/12/2019 00:00"],
                "Công suất Solar": ["solar_power_raw", 10.0],
                "Công suất Wind": ["wind_power_raw", 30.0],
            }
        ).to_excel(writer, sheet_name="actual_next_24h", index=False)
    output.seek(0)

    actual, errors = read_actual_next_24h(output)

    assert errors == []
    assert actual is not None
    assert len(actual) == 1
    assert actual.iloc[0]["solar_actual"] == 10.0
