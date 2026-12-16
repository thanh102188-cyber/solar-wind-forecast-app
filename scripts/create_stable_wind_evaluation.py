"""Create a filtered, low-variability Wind evaluation workbook.

This workbook is intentionally easier than an unrestricted benchmark. It is
useful for smoke testing the application, not for claiming general model
accuracy. The candidate-day criteria are recorded in the metadata sheet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_recent_evaluation_data import (  # noqa: E402
    SOURCE_DIR,
    _select_window,
    _write_sheet,
    ensure_source_files,
    load_training_source,
)


DEFAULT_OUTPUT = ROOT / "data" / "evaluation" / "evaluation_mendeley_stable_wind.xlsx"
MIN_SOLAR_MEAN = 500.0
MAX_SOLAR_MEAN = 1500.0
MIN_WIND_MEAN = 500.0
MAX_WIND_MEAN = 2000.0
MAX_WIND_STD = 700.0
MAX_HOURLY_CHANGE = 500.0


def candidate_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Return complete days that satisfy the documented stability criteria."""

    data = frame.copy()
    data["date"] = data["timestamp"].dt.date
    grouped = data.groupby("date")
    stats = grouped.agg(
        records=("wind_power_raw", "size"),
        solar_mean=("solar_power_raw", "mean"),
        wind_mean=("wind_power_raw", "mean"),
        wind_std=("wind_power_raw", "std"),
        wind_min=("wind_power_raw", "min"),
        wind_max=("wind_power_raw", "max"),
    )
    stats["max_hourly_change"] = (
        data.assign(hourly_change=grouped["wind_power_raw"].diff().abs())
        .groupby("date")["hourly_change"]
        .max()
    )
    selected = stats[
        (stats["records"] == 24)
        & (stats["solar_mean"] >= MIN_SOLAR_MEAN)
        & (stats["solar_mean"] <= MAX_SOLAR_MEAN)
        & (stats["wind_mean"] >= MIN_WIND_MEAN)
        & (stats["wind_mean"] <= MAX_WIND_MEAN)
        & (stats["wind_mean"] <= MAX_WIND_MEAN)
        & (stats["wind_std"] <= MAX_WIND_STD)
        & (stats["max_hourly_change"] <= MAX_HOURLY_CHANGE)
    ].copy()
    return selected.sort_values(["max_hourly_change", "wind_std"]).reset_index()


def create_workbook(
    frame: pd.DataFrame,
    output: Path,
    primary_date: str | None = None,
) -> Path:
    candidates = candidate_days(frame)
    if candidates.empty:
        raise ValueError("Không có ngày nào đạt tiêu chí lọc Wind ổn định.")

    best_date = pd.Timestamp(primary_date or candidates.iloc[0]["date"])
    if best_date.date() not in set(candidates["date"]):
        raise ValueError(f"Ngày primary không nằm trong danh sách ứng viên: {best_date.date()}")
    t0 = best_date - pd.Timedelta(hours=1)
    t0, history, actual = _select_window(frame, t0.isoformat())

    workbook = Workbook()
    workbook.remove(workbook.active)
    _write_sheet(workbook, "history_48h", history)
    _write_sheet(workbook, "actual_next_24h", actual)

    summary = workbook.create_sheet("candidate_days")
    summary.append(list(candidates.columns))
    for cell in summary[1]:
        cell.font = Font(bold=True)
    for row in candidates.itertuples(index=False):
        summary.append(list(row))
    summary.freeze_panes = "A2"
    summary.auto_filter.ref = summary.dimensions

    metadata = workbook.create_sheet("metadata")
    metadata.append(["field", "value"])
    metadata_rows = {
        "selected_primary_date": str(best_date.date()),
        "selected_t0": t0.isoformat(),
        "candidate_count": len(candidates),
        "min_solar_mean": MIN_SOLAR_MEAN,
        "max_solar_mean": MAX_SOLAR_MEAN,
        "min_wind_mean": MIN_WIND_MEAN,
        "max_wind_mean": MAX_WIND_MEAN,
        "max_wind_std": MAX_WIND_STD,
        "max_hourly_change": MAX_HOURLY_CHANGE,
        "source": "Mendeley Data gxc6j5btrx, local downloaded source files",
        "warning": "Filtered evaluation; do not use as the only benchmark for model quality.",
    }
    for key, value in metadata_rows.items():
        metadata.append([key, value])
    metadata.freeze_panes = "A2"
    metadata.column_dimensions["A"].width = 28
    metadata.column_dimensions["B"].width = 90
    for cell in metadata[1]:
        cell.font = Font(bold=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--primary-date", help="Ngày dùng cho hai sheet upload vào app")
    parser.add_argument("--refresh", action="store_true", help="Tải lại nguồn Mendeley")
    args = parser.parse_args()
    import requests

    with requests.Session() as session:
        paths = ensure_source_files(session, refresh=args.refresh)
    frame = load_training_source(paths)
    output = create_workbook(frame, args.output, args.primary_date)
    print(f"Created: {output}")
    print(f"Candidate days: {len(candidate_days(frame))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
