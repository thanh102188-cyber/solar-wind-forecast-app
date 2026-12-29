"""Run from the repository root with python -m scripts.evaluate_30_days."""

from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from scripts.download_recent_evaluation_data import (
    SOURCE_DIR, SOURCE_FILE_NAMES, _select_window, _write_sheet, load_training_source,
)
from src.baselines import BASELINES, load_baseline
from src.comparison import ACTUAL, MODELS, TIME, compare
from src.config import DEPLOYMENT_DIR, PROJECT_ROOT
from src.excel_io import read_actual_next_24h
from src.inference import run_inference
from src.model_loader import load_deployment
from src.validation import validate_excel_file

OUT = PROJECT_ROOT / "data/evaluation/30_ngay"
DOI = "https://doi.org/10.17632/gxc6j5btrx.1"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_training_source([SOURCE_DIR / name for name in SOURCE_FILE_NAMES.values()])
    bundle = load_deployment(DEPLOYMENT_DIR, device="cpu")
    models = {m: load_baseline(DEPLOYMENT_DIR / f"{m}.pt", bundle.preprocessing)
              for m in BASELINES}
    torch.manual_seed(20261229)
    results = {"Solar": [], "Wind": []}
    daily = []
    with ZipFile(OUT.parent / "30_ngay_Mendeley.zip", "w", ZIP_DEFLATED) as archive:
        for day in pd.date_range("2019-12-02", "2019-12-31"):
            anchor = day - pd.Timedelta(hours=1)
            _, history, actual = _select_window(frame, str(anchor))
            book = Workbook()
            book.remove(book.active)
            _write_sheet(book, "history_48h", history)
            _write_sheet(book, "actual_next_24h", actual)
            for sheet in book:
                for cell in sheet[1]:
                    sheet.column_dimensions[cell.column_letter].width = max(24, len(cell.value) + 4)
                    cell.fill = PatternFill("solid", fgColor="163C55")
                    cell.font = Font(bold=True, color="FFFFFF")
            meta = book.create_sheet("metadata")
            meta.append(["Nguồn", DOI])
            meta.append(["Giờ cuối lịch sử", str(anchor)])
            meta.append(["Ngày đối sánh", str(day.date())])
            meta.column_dimensions["A"].width = 26
            meta.column_dimensions["B"].width = 55
            path = OUT / f"Solar_Wind_{day:%Y-%m-%d}.xlsx"
            book.save(path)
            validation = validate_excel_file(path)
            observed, errors = read_actual_next_24h(path)
            if not validation.is_valid or errors or observed is None:
                raise ValueError((path, validation.errors, errors))
            assert validation.record_count == 48 and validation.end_time == anchor
            assert observed.forecast_time.tolist() == actual.timestamp.tolist()
            np.testing.assert_allclose(observed.iloc[:, 1:], actual.iloc[:, 1:3])
            prediction = run_inference(validation.dataframe, bundle, baselines=models)
            report = compare(prediction.dataframe, observed)
            assert report.matched == 24 and report.supplied == 24
            daily.append(report.scores.assign(Ngày=day.date()))
            for source, table in report.tables.items():
                results[source].append(table)
            archive.write(path, path.name)

    summary = []
    tables = {}
    for source, parts in results.items():
        table = pd.concat(parts, ignore_index=True)
        assert table[TIME].tolist() == list(pd.date_range("2019-12-02", periods=720, freq="h"))
        assert np.isfinite(table.iloc[:, 1:]).all().all()
        tables[source] = table
        for days in (7, 14, 30):
            period = table.tail(days * 24)
            obs = period[ACTUAL]
            for name in MODELS:
                error = period[name] - obs
                summary.append([days, source, name, len(obs), error.abs().mean(),
                                np.sqrt(error.pow(2).mean()), 1 - error.pow(2).mean() / obs.var(ddof=0)])
    scores = pd.DataFrame(summary, columns=["Ngày", "Nguồn", "Mô hình", "Giờ", "MAE", "RMSE", "R²"])
    sheets = {"Tong_hop": scores, "Tung_ngay": pd.concat(daily), **tables,
              "Nguon": pd.DataFrame({"Dữ liệu": [DOI, "02–31/12/2019, 48 giờ đầu vào, 24 giờ dự báo",
                                                "PyTorch CPU, seed 20261229, MC Dropout"]})}
    with pd.ExcelWriter(OUT.parent / "Doi_sanh_30_ngay.xlsx", engine="openpyxl") as writer:
        for name, data in sheets.items():
            data.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.fill = PatternFill("solid", fgColor="163C55")
                cell.font = Font(bold=True, color="FFFFFF")
                sheet.column_dimensions[get_column_letter(cell.column)].width = (
                    65 if name == "Nguon" else max(23, len(cell.value) + 4)
                )
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.0000"
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
