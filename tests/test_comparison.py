"""Cross-check Streamlit comparison results against the exported workbook."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from src.baselines import load_baseline
from src.comparison import ACTUAL, MODELS, RANK, compare, export_comparison
from src.config import DEPLOYMENT_DIR, PROJECT_ROOT
from src.excel_io import create_excel_template, read_actual_next_24h
from src.validation import validate_excel_file
from tests.test_inference import _raw_frame


@pytest.fixture
def history(tmp_path: Path) -> Path:
    path = create_excel_template(tmp_path / "input.xlsx")
    book = load_workbook(path)
    for index, row in enumerate(_raw_frame().itertuples(index=False), 3):
        for column, value in enumerate(row, 1):
            book["history_48h"].cell(index, column, value)
    book.save(path)
    return path


def test_history_only_and_reordered_sheets(history: Path) -> None:
    assert read_actual_next_24h(history) == (None, [])
    book = load_workbook(history)
    book.move_sheet("actual_next_24h", offset=-1)
    book.save(history)
    assert validate_excel_file(history).is_valid


def test_wrong_checkpoint_schema() -> None:
    with pytest.raises(ValueError, match="feature_columns"):
        load_baseline(DEPLOYMENT_DIR / "GRU.pt", {"feature_columns": []})


def test_upload_compare_export(history: Path) -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    if not hasattr(app, "file_uploader") or not hasattr(app.file_uploader[0], "upload"):
        pytest.skip("Phiên bản AppTest chưa hỗ trợ tải Excel.")
    app.file_uploader[0].upload(history.name, history.read_bytes()).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    result, report, _ = app.session_state["comparison_result"]
    assert report.scores.empty and report.matched == 0
    assert len(app.tabs) == 4 and len(result.dataframe) == 24
    assert np.isfinite(result.dataframe.iloc[:, 1:].to_numpy()).all()
    assert report.models == list(MODELS)

    book = load_workbook(history)
    for i, timestamp in enumerate(result.dataframe.forecast_time, 2):
        for col, value in enumerate([timestamp, i, 50], 1):
            book["actual_next_24h"].cell(i, col, value)
    book.save(history)
    app.file_uploader[0].upload(history.name, history.read_bytes()).run()
    assert not app.tabs
    app.button[0].click().run()
    assert not app.exception and not app.error
    result, report, export = app.session_state["comparison_result"]
    assert report.matched == 24 and report.scores[RANK].notna().all()
    assert report.scores.loc[report.scores["Nguồn"] == "Wind", "R²"].isna().all()
    sheets = pd.read_excel(BytesIO(export), sheet_name=None)
    assert list(sheets) == [
        "Tong_quan", "Du_bao_Solar", "Du_bao_Wind", "Chi_so_danh_gia", "Thong_tin_mo_hinh"
    ]
    pd.testing.assert_frame_equal(sheets["Chi_so_danh_gia"], report.scores, check_dtype=False)
    for source in ("Solar", "Wind"):
        table = sheets[f"Du_bao_{source}"]
        for model in MODELS:
            error = table[model] - table[ACTUAL]
            score = report.scores.query("`Nguồn` == @source and `Mô hình` == @model").iloc[0]
            assert score["MAE"] == pytest.approx(error.abs().mean())
            assert score["RMSE"] == pytest.approx(np.sqrt(error.pow(2).mean()))
    app.radio[0].set_value("Wind").run()
    assert not app.exception and app.session_state["comparison_result"][2] == export

    actual, _ = read_actual_next_24h(history)
    partial = compare(result.dataframe, actual.iloc[1:])
    assert partial.matched == 23 and partial.scores[RANK].isna().all()
    actual["forecast_time"] += pd.Timedelta(days=1)
    assert compare(result.dataframe, actual).scores.empty
    assert export_comparison(partial, result.metadata)
    app.file_uploader[0].clear().run()
    assert not app.tabs


def test_missing_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from views import forecast

    monkeypatch.setattr(forecast, "DEPLOYMENT_DIR", tmp_path)
    monkeypatch.setattr(forecast, "load_deployment", lambda *args, **kwargs: object())
    _, models, warnings = forecast._load_cached_bundle((("missing", 0, 0),))
    assert not models and len(warnings) == 2
    assert "LSTM.pt" in warnings[0] and "GRU.pt" in warnings[1]
