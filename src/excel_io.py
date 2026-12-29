"""Excel template creation, input loading, and forecast export utilities."""

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


TEMPLATE_FILENAME = "template_du_bao_solar_wind.xlsx"
HEADER_MAPPING: tuple[tuple[str, str], ...] = (
    ("Thời gian", "timestamp"),
    ("Công suất Solar", "solar_power_raw"),
    ("Công suất Wind", "wind_power_raw"),
    ("Nhiệt độ", "temperature"),
    ("Độ ẩm", "humidity"),
    ("Bức xạ mặt đất", "irradiance_ground"),
    ("Bức xạ khí quyển", "irradiance_atmospheric"),
    ("Tốc độ gió", "wind_speed"),
    ("Mật độ không khí", "air_density"),
)
VIETNAMESE_HEADERS = tuple(item[0] for item in HEADER_MAPPING)
CANONICAL_HEADERS = tuple(item[1] for item in HEADER_MAPPING)
FORECAST_EXPORT_COLUMNS = (
    "forecast_time",
    "solar_prediction",
    "solar_lower_90",
    "solar_upper_90",
    "wind_prediction",
    "wind_lower_90",
    "wind_upper_90",
)
FORECAST_EXPORT_PREFIX = "ket_qua_du_bao_solar_wind"
ACTUAL_SHEET_NAME = "actual_next_24h"
ACTUAL_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "forecast_time": ("Thời gian", "timestamp", "forecast_time"),
    "solar_actual": ("Công suất Solar", "solar_power_raw", "solar_actual"),
    "wind_actual": ("Công suất Wind", "wind_power_raw", "wind_actual"),
}


def read_actual_next_24h(source: Any) -> tuple[pd.DataFrame | None, list[str]]:
    """Read the optional actual_next_24h sheet into a canonical DataFrame."""

    try:
        raw = pd.read_excel(
            source,
            sheet_name=ACTUAL_SHEET_NAME,
            header=None,
            engine="openpyxl",
        )
    except ValueError as error:
        if "Worksheet named" in str(error):
            return None, []
        return None, [f"Không thể đọc sheet {ACTUAL_SHEET_NAME}: {error}"]
    except Exception as error:
        return None, [f"Không thể đọc sheet {ACTUAL_SHEET_NAME}: {error}"]

    if raw.empty:
        return None, [f"Sheet {ACTUAL_SHEET_NAME} không có dữ liệu."]

    header_row = 0
    normalized = {
        str(value).strip(): index
        for index, value in enumerate(raw.iloc[header_row].tolist())
        if not pd.isna(value)
    }
    selected: dict[str, Any] = {}
    errors: list[str] = []
    for canonical, aliases in ACTUAL_COLUMN_ALIASES.items():
        matches = [normalized[alias] for alias in aliases if alias in normalized]
        if not matches:
            errors.append(f"Sheet {ACTUAL_SHEET_NAME} thiếu cột: {aliases[0]}.")
        else:
            selected[canonical] = matches[0]
    if errors:
        return None, errors

    data_start = header_row + 1
    schema_markers = {"timestamp", "solar_power_raw", "wind_power_raw"}
    for row_index in range(data_start, min(len(raw), data_start + 3)):
        row_values = {
            str(value).strip()
            for value in raw.iloc[row_index].tolist()
            if not pd.isna(value)
        }
        if schema_markers.issubset(row_values):
            data_start = row_index + 1
            break

    frame = raw.iloc[data_start:, list(selected.values())].copy()
    frame.columns = list(selected.keys())
    frame = frame.dropna(how="all").reset_index(drop=True)
    if frame.empty:
        return None, []

    errors = []
    frame["forecast_time"] = pd.to_datetime(frame["forecast_time"], errors="coerce", dayfirst=True)
    if frame["forecast_time"].isna().any():
        errors.append(f"Sheet {ACTUAL_SHEET_NAME} có thời gian không hợp lệ.")
    for column in ("solar_actual", "wind_actual"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any() or not np.isfinite(frame[column].to_numpy()).all():
            errors.append(f"Sheet {ACTUAL_SHEET_NAME} có giá trị không hợp lệ ở cột {column}.")
    if frame["forecast_time"].duplicated().any():
        errors.append(f"Sheet {ACTUAL_SHEET_NAME} có thời gian bị trùng.")
    if not frame["forecast_time"].is_monotonic_increasing:
        errors.append(f"Sheet {ACTUAL_SHEET_NAME} phải có thời gian tăng dần.")
    if errors:
        return None, errors
    return frame, []


def create_excel_template(
    output_path: Path | str = TEMPLATE_FILENAME,
    minimum_rows: int = 48,
) -> Path:
    """Create the canonical Solar/Wind input workbook."""

    if minimum_rows < 48:
        raise ValueError("Template phải có tối thiểu 48 dòng nhập liệu.")
    path = Path(output_path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Template chỉ được lưu dưới định dạng .xlsx.")

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "history_48h"
    thin_border = Border(
        left=Side(style="thin", color="B7C3D0"),
        right=Side(style="thin", color="B7C3D0"),
        top=Side(style="thin", color="B7C3D0"),
        bottom=Side(style="thin", color="B7C3D0"),
    )
    header_fill = PatternFill("solid", fgColor="E2E8F0")

    for column, (vietnamese, canonical) in enumerate(HEADER_MAPPING, start=1):
        visible_cell = worksheet.cell(row=1, column=column, value=vietnamese)
        canonical_cell = worksheet.cell(row=2, column=column, value=canonical)
        visible_cell.font = Font(bold=True)
        visible_cell.fill = header_fill
        visible_cell.border = thin_border
        canonical_cell.border = thin_border
        worksheet.column_dimensions[get_column_letter(column)].width = max(
            len(vietnamese) + 4,
            len(canonical) + 4,
            16,
        )

    for row in range(3, minimum_rows + 3):
        for column in range(1, len(HEADER_MAPPING) + 1):
            cell = worksheet.cell(row=row, column=column)
            cell.border = thin_border
            if column == 1:
                cell.number_format = "dd/mm/yyyy hh:mm"

    worksheet.row_dimensions[2].hidden = True
    worksheet.freeze_panes = "A3"
    actual = workbook.create_sheet(ACTUAL_SHEET_NAME)
    actual.freeze_panes = "A2"
    for column, label in enumerate(VIETNAMESE_HEADERS[:3], 1):
        cell = actual.cell(1, column, label)
        cell.font = Font(bold=True)
        cell.fill = header_fill
        actual.column_dimensions[get_column_letter(column)].width = 23
        for row in range(2, 26):
            cell = actual.cell(row, column)
            cell.border = thin_border
            if column == 1:
                cell.number_format = "dd/mm/yyyy hh:mm"
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


def create_template(output_path: Path | str = TEMPLATE_FILENAME) -> Path:
    """Backward-compatible short name for template creation."""

    return create_excel_template(output_path)


def forecast_export_filename(metadata: dict[str, Any]) -> str:
    """Create the required filename from the actual inference t0."""

    t0 = metadata.get("t0")
    if t0 is None:
        raise ValueError("Thiếu t0 trong metadata inference.")
    timestamp = t0.to_pydatetime() if hasattr(t0, "to_pydatetime") else t0
    return f"{FORECAST_EXPORT_PREFIX}_{timestamp:%Y%m%d_%H%M}.xlsx"


def export_forecast_excel(forecast: Any, metadata: dict[str, Any]) -> bytes:
    """Export a forecast DataFrame and actual inference metadata to XLSX."""

    columns = list(getattr(forecast, "columns", []))
    missing = [column for column in FORECAST_EXPORT_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"Forecast thiếu cột export: {', '.join(missing)}.")

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Dự báo"
    metadata_sheet = workbook.create_sheet("Metadata")
    thin_border = Border(
        left=Side(style="thin", color="B7C3D0"),
        right=Side(style="thin", color="B7C3D0"),
        top=Side(style="thin", color="B7C3D0"),
        bottom=Side(style="thin", color="B7C3D0"),
    )
    header_font = Font(bold=True)

    for column_index, column_name in enumerate(FORECAST_EXPORT_COLUMNS, start=1):
        cell = worksheet.cell(row=1, column=column_index, value=column_name)
        cell.font = header_font
        cell.border = thin_border
    for row_index, row in enumerate(forecast.loc[:, FORECAST_EXPORT_COLUMNS].itertuples(index=False), start=2):
        for column_index, value in enumerate(row, start=1):
            cell = worksheet.cell(row=row_index, column=column_index, value=value)
            cell.border = thin_border
            if column_index == 1:
                cell.number_format = "dd/mm/yyyy hh:mm"
            else:
                cell.number_format = "0.0000000000"

    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions
    widths = [22, 20, 20, 20, 20, 20, 20]
    for index, width in enumerate(widths, start=1):
        worksheet.column_dimensions[get_column_letter(index)].width = width

    metadata_sheet.append(["Trường", "Giá trị"])
    for cell in metadata_sheet[1]:
        cell.font = header_font
        cell.border = thin_border
    for key, value in metadata.items():
        if isinstance(value, (list, tuple, dict)):
            rendered = json.dumps(value, ensure_ascii=False, default=str)
        else:
            rendered = value.isoformat() if hasattr(value, "isoformat") else value
        metadata_sheet.append([key, rendered])
    for row in metadata_sheet.iter_rows():
        for cell in row:
            cell.border = thin_border
    metadata_sheet.freeze_panes = "A2"
    metadata_sheet.auto_filter.ref = metadata_sheet.dimensions
    metadata_sheet.column_dimensions["A"].width = 32
    metadata_sheet.column_dimensions["B"].width = 80

    output = BytesIO()
    workbook.save(output)
    return output.getvalue()
