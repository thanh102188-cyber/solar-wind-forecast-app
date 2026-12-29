"""Align observations once for the dashboard and its Excel report."""

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from src.baselines import BASELINES

MODELS = ("PI-BHTF", *BASELINES)
TIME = "Thời gian"
ACTUAL = "Thực tế"
RANK = "Xếp hạng"
MODEL = "Mô hình"
SOURCE = "Nguồn"


@dataclass
class Comparison:
    tables: dict[str, pd.DataFrame]
    scores: pd.DataFrame
    matched: int
    supplied: int
    models: list[str]

    def winners(self, source: str) -> str:
        rows = self.scores
        return ", ".join(rows.loc[(rows[SOURCE] == source) & (rows[RANK] == 1), MODEL])


def compare(forecast: pd.DataFrame, actual: pd.DataFrame | None) -> Comparison:
    models = ["PI-BHTF"] + [m for m in BASELINES if f"solar_{m}" in forecast]
    aligned = forecast.set_index("forecast_time", verify_integrity=True)
    if actual is not None:
        aligned = aligned.join(actual.set_index("forecast_time"), validate="one_to_one")
    else:
        aligned = aligned.assign(solar_actual=np.nan, wind_actual=np.nan)
    common = aligned[["solar_actual", "wind_actual"]].notna().all(axis=1)
    matched = int(common.sum())
    tables = {}
    rows = []
    for target in ("solar", "wind"):
        source = target.title()
        table = pd.DataFrame(index=aligned.index)
        table[ACTUAL] = aligned[f"{target}_actual"]
        observed = table.loc[common, ACTUAL]
        for name in models:
            key = "prediction" if name == "PI-BHTF" else name
            table[name] = aligned[f"{target}_{key}"]
        for name in models:
            table[f"Sai số tuyệt đối {name}"] = (table[name] - table[ACTUAL]).abs()
            if matched:
                errors = table.loc[common, name] - observed
                mse = errors.pow(2).mean()
                variance = observed.var(ddof=0)
                rows.append({
                    SOURCE: source, MODEL: name, "Số giờ": matched,
                    "MAE": errors.abs().mean(), "RMSE": np.sqrt(mse),
                    "R²": 1 - mse / variance if observed.nunique() > 1 else np.nan,
                })
        table["PI-BHTF · Cận dưới 90%"] = aligned[f"{target}_lower_90"]
        table["PI-BHTF · Cận trên 90%"] = aligned[f"{target}_upper_90"]
        tables[source] = table.rename_axis(TIME).reset_index()
    scores = pd.DataFrame(rows, columns=[SOURCE, MODEL, "Số giờ", "MAE", "RMSE", "R²"])
    scores[RANK] = pd.Series(pd.NA, index=scores.index, dtype="Int64")
    if matched == len(aligned) == 24 and len(models) == len(MODELS):
        scores[RANK] = scores.groupby(SOURCE)["MAE"].rank(method="min").astype("Int64")
    return Comparison(tables, scores, matched, 0 if actual is None else len(actual), models)


def export_comparison(report: Comparison, metadata: dict[str, Any]) -> bytes:
    summary = pd.DataFrame([
        {SOURCE: source, "Số giờ đối chiếu": report.matched,
         "Mô hình dẫn đầu": report.winners(source) or "Chưa xếp hạng",
         "MAE thấp nhất": (
             report.scores.loc[report.scores[SOURCE] == source, "MAE"].min()
             if report.winners(source) else None
         )}
        for source in report.tables
    ])
    info = {
        "Giờ cuối lịch sử": metadata["t0"],
        "Mô hình đã chạy": ", ".join(report.models),
        "Số mẫu MC Dropout của PI-BHTF": metadata["mc_dropout_samples"],
        "Khoảng dự báo PI-BHTF": "90% danh nghĩa",
        "Số dòng thực tế": report.supplied,
        "Xếp hạng": "MAE tăng dần khi đủ 24 giờ và 3 mô hình",
        "R²": "Để trống khi giá trị thực tế không biến thiên",
        "Đơn vị công suất": "Theo dữ liệu đầu vào",
    }
    sheets = {
        "Tong_quan": summary,
        "Du_bao_Solar": report.tables["Solar"],
        "Du_bao_Wind": report.tables["Wind"],
        "Chi_so_danh_gia": report.scores,
        "Thong_tin_mo_hinh": pd.DataFrame(info.items(), columns=["Thông tin", "Giá trị"]),
    }
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for title, frame in sheets.items():
            frame.to_excel(writer, sheet_name=title, index=False)
            sheet = writer.sheets[title]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1E3A5F")
                width = max(len(str(c.value)) for c in sheet[get_column_letter(cell.column)])
                sheet.column_dimensions[get_column_letter(cell.column)].width = max(14, width + 4)
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if cell.is_date:
                        cell.number_format = "dd/mm/yyyy hh:mm"
                    elif isinstance(cell.value, float):
                        cell.number_format = "0.0000"
    return output.getvalue()
