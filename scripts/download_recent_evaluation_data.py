"""Create a same-source evaluation workbook for the PI-BHTF model.

The training notebook uses Mendeley Data dataset ``gxc6j5btrx``. This script
downloads its eight seasonal Excel files, applies the same source mappings,
and writes 48 history rows plus the following 24 observed rows.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from openpyxl import Workbook
from openpyxl.styles import Border, Font, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.excel_io import CANONICAL_HEADERS, HEADER_MAPPING  # noqa: E402


DATASET_ID = "gxc6j5btrx"
SOURCE_DIR = ROOT / "data" / "source" / "main_mendeley"
MENDELEY_PUBLIC_API = "https://data.mendeley.com/public-api/datasets"
DOWNLOAD_HEADERS = {
    "User-Agent": "Renewable-Forecast-Lab/1.0",
    "Accept": "*/*",
    "Referer": "https://data.mendeley.com/",
}
SOURCE_FILE_NAMES = {
    "光伏冬季发电.xlsx": "solar_winter_generation.xlsx",
    "光伏春季发电.xlsx": "solar_spring_generation.xlsx",
    "光伏夏季发电.xlsx": "solar_summer_generation.xlsx",
    "光伏秋季发电.xlsx": "solar_autumn_generation.xlsx",
    "风力冬季发电.xlsx": "wind_winter_generation.xlsx",
    "风力春季发电.xlsx": "wind_spring_generation.xlsx",
    "风力夏季发电.xlsx": "wind_summer_generation.xlsx",
    "风力秋季发电.xlsx": "wind_autumn_generation.xlsx",
}
SOURCE_COLUMNS = {
    "solar": {
        "年份": "timestamp", "时间": "hour_index", "温度": "temperature",
        "湿度": "humidity", "地面辐射强度": "irradiance_ground",
        "大气上层辐射强度": "irradiance_atmospheric", "光伏发电": "solar_power_raw",
    },
    "wind": {
        "年份": "timestamp", "时间": "hour_index", "空气密度": "air_density",
        "风速": "wind_speed", "发电功率": "wind_power_raw",
    },
}


class DataFetchError(RuntimeError):
    """Raised when the trusted training source is incomplete or unavailable."""


def _download_file(session: requests.Session, file_id: str, destination: Path) -> None:
    metadata_url = f"{MENDELEY_PUBLIC_API}/{DATASET_ID}/files/{file_id}?version=1"
    metadata_response = session.get(
        metadata_url,
        headers={**DOWNLOAD_HEADERS, "Accept": "application/json"},
        timeout=45,
    )
    metadata_response.raise_for_status()
    metadata = metadata_response.json()
    url = metadata.get("content_details", {}).get("download_url")
    if not isinstance(url, str) or not url:
        raise DataFetchError(f"Mendeley không trả download_url cho {destination.name}.")
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = session.get(
                url, headers=DOWNLOAD_HEADERS, stream=True, timeout=180,
                allow_redirects=True,
            )
            if response.status_code in {429, 500, 502, 503, 504}:
                time.sleep(min(2**attempt, 8))
                continue
            response.raise_for_status()
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
            return
        except requests.RequestException as error:
            last_error = error
            if attempt < 3:
                time.sleep(min(2**attempt, 8))
    raise DataFetchError(f"Không thể tải {destination.name} từ Mendeley: {last_error}")


def ensure_source_files(session: requests.Session, refresh: bool = False) -> list[Path]:
    listing_url = f"{MENDELEY_PUBLIC_API}/{DATASET_ID}/files"
    listing_response = session.get(
        listing_url,
        params={"version": "1", "folder_id": "root"},
        headers={**DOWNLOAD_HEADERS, "Accept": "application/json"},
        timeout=45,
    )
    listing_response.raise_for_status()
    listing = listing_response.json()
    by_name = {item.get("filename"): item for item in listing if isinstance(item, dict)}
    paths = []
    for source_name, filename in SOURCE_FILE_NAMES.items():
        item = by_name.get(source_name)
        if not item or not item.get("id"):
            raise DataFetchError(f"Mendeley không tìm thấy file nguồn: {source_name}")
        destination = SOURCE_DIR / filename
        if refresh or not destination.is_file():
            print(f"Đang tải Mendeley: {filename}")
            _download_file(session, item["id"], destination)
        paths.append(destination)
    return paths


def _read_source(path: Path, mapping: dict[str, str]) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    missing = [column for column in mapping if column not in raw.columns]
    if missing:
        raise DataFetchError(f"{path.name} thiếu cột nguồn: {missing}")
    frame = raw.loc[:, list(mapping)].rename(columns=mapping).copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    for column in frame.columns:
        if column != "timestamp":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["timestamp"])
    return frame.groupby("timestamp", as_index=False).mean(numeric_only=True)


def load_training_source(paths: list[Path]) -> pd.DataFrame:
    solar = pd.concat(
        [_read_source(path, SOURCE_COLUMNS["solar"]) for path in paths
         if path.name.startswith("solar_")], ignore_index=True,
    )
    wind = pd.concat(
        [_read_source(path, SOURCE_COLUMNS["wind"]) for path in paths
         if path.name.startswith("wind_")], ignore_index=True,
    )
    frame = solar.merge(wind, on="timestamp", how="outer").sort_values("timestamp")
    frame = frame.drop_duplicates("timestamp").reset_index(drop=True)
    defaults = {
        "air_density": 1.225, "wind_speed": 0.0, "temperature": 25.0,
        "humidity": 0.01, "irradiance_ground": 0.0,
        "irradiance_atmospheric": 0.0,
    }
    for column, default in defaults.items():
        if column not in frame:
            frame[column] = default
        frame[column] = frame[column].interpolate(limit_direction="both").fillna(default)
    frame["timestamp"] = frame["timestamp"].dt.floor("h")
    frame = frame.groupby("timestamp", as_index=False).mean(numeric_only=True)
    required = list(CANONICAL_HEADERS[1:])
    missing = [column for column in required if column not in frame]
    if missing:
        raise DataFetchError(f"Nguồn Mendeley thiếu dữ liệu canonical: {missing}")
    result = frame.loc[:, list(CANONICAL_HEADERS)].sort_values("timestamp")
    if result[required].isna().any().any():
        raise DataFetchError("Nguồn Mendeley còn giá trị thiếu sau khi ghép dữ liệu.")
    return result.reset_index(drop=True)


def _select_window(
    frame: pd.DataFrame, anchor: str | None,
) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    t0 = (
        timestamps.max() - pd.Timedelta(value=24, unit="h")
        if not anchor
        else pd.Timestamp(anchor)
    )
    if t0.tzinfo is not None:
        t0 = t0.tz_localize(None)
    t0 = t0.floor("h")
    history_index = pd.date_range(
        t0 - pd.Timedelta(value=47, unit="h"), t0, freq="h"
    )
    actual_index = pd.date_range(
        t0 + pd.Timedelta(value=1, unit="h"),
        t0 + pd.Timedelta(value=24, unit="h"),
        freq="h",
    )
    indexed = frame.set_index("timestamp")
    indexed.index.name = "timestamp"
    try:
        history = indexed.loc[history_index].reset_index().rename(
            columns={"index": "timestamp"}
        )
        actual = indexed.loc[actual_index].reset_index().rename(
            columns={"index": "timestamp"}
        )
    except KeyError as error:
        raise DataFetchError(
            f"Mendeley không có đủ 48 giờ trước và 24 giờ sau t0={t0}. "
            "Chọn --anchor nằm trong khoảng dữ liệu nguồn."
        ) from error
    return t0, history, actual


def _write_sheet(workbook: Workbook, title: str, frame: pd.DataFrame) -> None:
    sheet = workbook.create_sheet(title)
    thin = Side(style="thin", color="B7C3D0")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for column, (vietnamese, canonical) in enumerate(HEADER_MAPPING, start=1):
        first = sheet.cell(1, column, vietnamese)
        second = sheet.cell(2, column, canonical)
        first.font = Font(bold=True)
        first.border = border
        second.border = border
    for row_index, row in enumerate(frame.itertuples(index=False), start=3):
        for column_index, value in enumerate(row, start=1):
            excel_value: Any = value.to_pydatetime() if column_index == 1 else float(value)
            cell = sheet.cell(row_index, column_index, excel_value)
            cell.border = border
            cell.number_format = "dd/mm/yyyy hh:mm" if column_index == 1 else "0.0000000000"
    sheet.row_dimensions[2].hidden = True
    sheet.freeze_panes = "A3"
    sheet.auto_filter.ref = sheet.dimensions
    for column in range(1, len(CANONICAL_HEADERS) + 1):
        sheet.column_dimensions[get_column_letter(column)].width = 24 if column == 1 else 20


def download_workbook(output: Path, anchor: str | None = None, refresh: bool = False) -> Path:
    session = requests.Session()
    paths = ensure_source_files(session, refresh=refresh)
    frame = load_training_source(paths)
    return write_evaluation_workbook(frame, paths, output, anchor)


def write_evaluation_workbook(
    frame: pd.DataFrame, paths: list[Path], output: Path, anchor: str | None = None,
) -> Path:
    """Export one forecast day from an already loaded Mendeley dataset."""
    t0, history, actual = _select_window(frame, anchor)
    workbook = Workbook()
    workbook.remove(workbook.active)
    _write_sheet(workbook, "history_48h", history)
    _write_sheet(workbook, "actual_next_24h", actual)
    metadata = workbook.create_sheet("metadata")
    metadata.append(["field", "value"])
    rows = {
        "t0": t0.isoformat(),
        "history_start": history["timestamp"].min().isoformat(),
        "actual_end": actual["timestamp"].max().isoformat(),
        "source": f"Mendeley Data {DATASET_ID}",
        "citation": "Yue Liu (2024), Wind and solar power generation dataset, v1",
        "doi": f"https://doi.org/10.17632/{DATASET_ID}.1",
        "license": "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
        "changes": "Merged hourly records, translated headers, selected 48+24 hours.",
        "source_files": ", ".join(path.name for path in paths),
        "note": "Same-source evaluation; actual_next_24h is observed ground truth after t0.",
    }
    for key, value in rows.items():
        metadata.append([key, value])
    metadata.freeze_panes = "A2"
    metadata.auto_filter.ref = metadata.dimensions
    metadata.column_dimensions["A"].width = 24
    metadata.column_dimensions["B"].width = 100
    for cell in metadata[1]:
        cell.font = Font(bold=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", help="t0, ví dụ 2019-12-30 23:00")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--refresh", action="store_true", help="Tải lại 8 file nguồn")
    args = parser.parse_args()
    try:
        output = args.output or Path("data/evaluation") / "evaluation_mendeley_same_source.xlsx"
        print(f"Đang ghi: {output}")
        print("Đang dùng Mendeley Data, không dùng SMARD/Open-Meteo...")
        print(f"Đã tạo: {download_workbook(output, args.anchor, args.refresh)}")
    except (DataFetchError, requests.RequestException, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
