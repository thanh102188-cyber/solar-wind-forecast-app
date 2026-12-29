"""Validation of the canonical Excel input contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.excel_io import ACTUAL_SHEET_NAME, CANONICAL_HEADERS


DEFAULT_MINIMUM_RECORDS = 48
NUMERIC_HEADERS = CANONICAL_HEADERS[1:]


@dataclass
class ValidationResult:
    """Structured result returned by Excel validation."""

    is_valid: bool
    errors: list[str]
    record_count: int
    start_time: pd.Timestamp | None = None
    end_time: pd.Timestamp | None = None
    dataframe: pd.DataFrame | None = None

    @property
    def valid(self) -> bool:
        """Alias for callers that use a shorter status name."""

        return self.is_valid


def _error_result(*errors: str, record_count: int = 0) -> ValidationResult:
    return ValidationResult(False, list(errors), record_count)


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip()) or pd.isna(value)


def _trim_trailing_blank_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop only rows after the final non-empty input row."""

    non_blank = frame.apply(lambda column: column.map(lambda value: not _is_blank(value)))
    populated_rows = non_blank.any(axis=1)
    if not populated_rows.any():
        return frame.iloc[0:0].copy()
    last_row = populated_rows[populated_rows].index[-1]
    return frame.loc[:last_row].copy()


def _validate_headers(raw: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    if len(raw.index) < 2:
        return ["File Excel phải có row 1 là tiêu đề tiếng Việt và row 2 là schema canonical."]

    actual = [str(value).strip() if not _is_blank(value) else "" for value in raw.iloc[1].tolist()]
    non_empty = [value for value in actual if value]
    duplicated = sorted({value for value in non_empty if non_empty.count(value) > 1})
    if duplicated:
        errors.append(f"Row 2 có canonical header bị trùng: {', '.join(duplicated)}.")
    missing = [header for header in CANONICAL_HEADERS if header not in non_empty]
    if missing:
        errors.append(f"Row 2 thiếu canonical header: {', '.join(missing)}.")
    extra = [header for header in non_empty if header not in CANONICAL_HEADERS]
    if extra:
        errors.append(f"Row 2 có canonical header không được hỗ trợ: {', '.join(extra)}.")
    if not errors and tuple(actual[: len(CANONICAL_HEADERS)]) != CANONICAL_HEADERS:
        errors.append("Thứ tự canonical header ở row 2 không đúng model contract.")
    return errors


def validate_dataframe(
    dataframe: pd.DataFrame,
    minimum_records: int = DEFAULT_MINIMUM_RECORDS,
) -> ValidationResult:
    """Validate an already canonical DataFrame without sorting or filling it."""

    errors: list[str] = []
    if minimum_records < 1:
        return _error_result("Số dòng tối thiểu phải lớn hơn 0.")
    missing = [header for header in CANONICAL_HEADERS if header not in dataframe.columns]
    duplicated = sorted(
        {str(column) for column in dataframe.columns if list(dataframe.columns).count(column) > 1}
    )
    if missing:
        errors.append(f"Thiếu canonical column: {', '.join(missing)}.")
    if duplicated:
        errors.append(f"Canonical column bị trùng: {', '.join(duplicated)}.")
    if errors:
        return _error_result(*errors)

    frame = dataframe.loc[:, list(CANONICAL_HEADERS)].copy()
    frame = _trim_trailing_blank_rows(frame)
    record_count = len(frame)
    if record_count < minimum_records:
        errors.append(
            f"Có {record_count} dòng dữ liệu; cần tối thiểu {minimum_records} dòng."
        )

    timestamp = pd.to_datetime(frame["timestamp"], errors="coerce", dayfirst=True)
    invalid_timestamp = timestamp.isna()
    for index in frame.index[invalid_timestamp]:
        errors.append(f"Dòng Excel {index + 3}, cột timestamp: thời gian không hợp lệ.")
    if not invalid_timestamp.any():
        if timestamp.duplicated(keep=False).any():
            for index in frame.index[timestamp.duplicated(keep=False)]:
                errors.append(f"Dòng Excel {index + 3}, cột timestamp: thời gian bị trùng.")
        differences = timestamp.diff()
        for index in frame.index[1:]:
            difference = differences.loc[index]
            if difference <= pd.Timedelta(0):
                errors.append(f"Dòng Excel {index + 3}, cột timestamp: thời gian không tăng dần.")
            elif difference != pd.Timedelta(hours=1):
                errors.append(
                    f"Dòng Excel {index + 3}, cột timestamp: khoảng cách phải đúng 1 giờ."
                )

    frame["timestamp"] = timestamp
    for column in NUMERIC_HEADERS:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        non_empty = ~frame[column].map(_is_blank)
        invalid_numeric = numeric.isna() & non_empty
        for index in frame.index[invalid_numeric]:
            errors.append(f"Dòng Excel {index + 3}, cột {column}: giá trị phải là số.")
        infinite = numeric.notna() & np.isinf(numeric.to_numpy())
        for index in frame.index[infinite]:
            errors.append(f"Dòng Excel {index + 3}, cột {column}: không được là Infinity.")
        frame[column] = numeric

    if errors:
        return ValidationResult(False, errors, record_count)
    return ValidationResult(
        True,
        [],
        record_count,
        start_time=timestamp.iloc[0],
        end_time=timestamp.iloc[-1],
        dataframe=frame.reset_index(drop=True),
    )


def validate_excel_file(
    file_path: Path | str,
    minimum_records: int = DEFAULT_MINIMUM_RECORDS,
) -> ValidationResult:
    """Read and validate an .xlsx file using row 2 as its canonical schema."""

    path = Path(file_path)
    if path.suffix.lower() != ".xlsx":
        return _error_result("Chỉ chấp nhận file Excel có phần mở rộng .xlsx.")
    try:
        with pd.ExcelFile(path, engine="openpyxl") as book:
            sheet = "history_48h" if "history_48h" in book.sheet_names else book.sheet_names[0]
            if sheet == ACTUAL_SHEET_NAME:
                return _error_result("Thiếu trang lịch sử history_48h.")
            raw = book.parse(sheet, header=None)
    except FileNotFoundError:
        return _error_result(f"Không tìm thấy file Excel: {path.name}.")
    except Exception as error:
        return _error_result(f"Không thể đọc file Excel: {error}")

    errors = _validate_headers(raw)
    if errors:
        return _error_result(*errors)
    data = raw.iloc[2:, : len(CANONICAL_HEADERS)].copy()
    data.columns = list(CANONICAL_HEADERS)
    return validate_dataframe(data, minimum_records=minimum_records)


def read_and_validate_excel(
    file_path: Path | str,
    minimum_records: int = DEFAULT_MINIMUM_RECORDS,
) -> ValidationResult:
    """Alias for the public Excel read and validation operation."""

    return validate_excel_file(file_path, minimum_records)


def read_excel_file(
    file_path: Path | str,
    minimum_records: int = DEFAULT_MINIMUM_RECORDS,
) -> ValidationResult:
    """Public alias for reading and validating an Excel file."""

    return validate_excel_file(file_path, minimum_records)
