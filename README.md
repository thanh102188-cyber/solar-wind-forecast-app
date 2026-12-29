.\.venv\Scripts\python.exe -m streamlit run app.py

# Dự báo năng lượng tái tạo Solar + Wind

Ứng dụng Streamlit dự báo công suất Solar và Wind bằng mô hình PI-BHTF,
kết hợp định lượng độ bất định aleatoric, epistemic và standardized conformal
prediction.

## Kiến trúc

```text
Excel template
    ↓
Excel validation
    ↓
Feature engineering theo notebook huấn luyện
    ↓
Saved preprocessing + PI-BHTF checkpoint
    ↓
MC Dropout + conformal interval
    ↓
Forecast table, Plotly charts và Excel export
```

Business logic nằm trong `src/`; Streamlit chỉ điều phối giao diện và gọi các
module này. UI không train lại model, không fit scaler và không tạo forecast
giả.

## Cấu trúc chính

- `app.py`: entry point Streamlit.
- `views/forecast.py`: dashboard upload, inference và kết quả.
- `components/`: uploader, alert, metric và empty state.
- `src/model.py`: kiến trúc `PIBHTFNet` theo notebook.
- `src/model_loader.py`: strict loader cho deployment artifacts.
- `src/features.py`: feature engineering và preprocessing parity.
- `src/inference.py`: inference tại t0 và forecast theo horizon.
- `src/uncertainty.py`: MC Dropout, aleatoric/epistemic variance và conformal interval.
- `src/excel_io.py`: template Excel và forecast export.
- `src/validation.py`: validation schema và dữ liệu thời gian.
- `src/charts.py`: biểu đồ Plotly Solar/Wind.
- `artifacts/deployment/`: checkpoint, preprocessing bundle và config.
- `tests/`: unit tests cho các module chính.

## PI-BHTF và artifacts

PI-BHTF gồm Solar branch, Wind branch, Temporal branch, Cross-context branch,
gating layer, fusion layer, mean head và log-variance head. Kiến trúc được tái
tạo từ notebook `Train_Solar_Wind_With_Uncertainty_Quantification.ipynb`.

Deployment package cần có:

- `PI_BHTF.pt`: checkpoint gồm state dictionary và schema model.
- `preprocessing.joblib`: feature order, quantile, median, scaler, capacity
  proxy, `q_std` và sequence length.
- `config.json`: target bases, horizons và uncertainty methods.

Các artifact phải được tạo từ pipeline huấn luyện thực tế. Không tạo checkpoint
giả, không fit scaler mới và không tự suy đoán metadata công suất.

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` bao gồm Streamlit, PyTorch, Pandas, NumPy, OpenPyXL, Joblib,
Plotly, scikit-learn, SciPy và Pytest để tương thích với notebook và artifact.

## Chạy ứng dụng

```powershell
streamlit run app.py
```

Dashboard hỗ trợ tải `template_du_bao_solar_wind.xlsx`, nhập tối thiểu 48 bản
ghi theo giờ, upload file `.xlsx`, validate và bấm **Dự báo 24 giờ**. Kết quả
có thể tải lại bằng file `ket_qua_du_bao_solar_wind_YYYYMMDD_HHMM.xlsx`.

## Đọc kết quả và uncertainty

Kết quả gồm prediction Solar/Wind cho từng horizon cùng cận dưới/cận trên
chuẩn hóa 90%. Đây là mức danh nghĩa của prediction interval sau calibration,
không phải tuyên bố rằng dự báo có độ chính xác 90%.

Capacity proxy trong preprocessing artifact được dùng để khôi phục giá trị
normalized về công suất thực. Đơn vị công suất chỉ được hiển thị khi metadata
artifact xác định được; project hiện tại không tự suy đoán đơn vị.

## Kiểm thử

```powershell
pytest -v
```

Integration test với model thật yêu cầu cài đầy đủ dependencies và có đủ ba
artifact trong `artifacts/deployment/`.

## Đối sánh trên 53 ngày bằng Excel

Mở [thư mục dữ liệu công suất theo ngày](examples/mendeley), tải một file `.xlsx` rồi chọn
**Dự báo và so sánh** trên Streamlit. Ngày trong tên file là ngày cần dự báo.
Ví dụ [09/11](examples/mendeley/Cong_suat_Solar_Wind_2019-11-09.xlsx),
[05/12](examples/mendeley/Cong_suat_Solar_Wind_2019-12-05.xlsx)
và [31/12](examples/mendeley/Cong_suat_Solar_Wind_2019-12-31.xlsx).

Mỗi file chứa 48 giờ lịch sử trong `history_48h`, 24 giờ quan sát kế tiếp trong
`actual_next_24h` và thông tin nguồn trong `metadata`. File ngày 31/12 trùng kỳ
với `evaluation_mendeley_same_source.xlsx`. Chỉ tính ngày đó một lần.

Bộ dữ liệu bao gồm mọi ngày trọn vẹn từ 09/11 đến 31/12/2019 có cả 48 giờ lịch sử
nằm trong tập kiểm thử bắt đầu lúc 10 giờ ngày 06/11. Các ngày có thể dùng chung
lịch sử nhưng 1.272 giờ đối sánh không trùng nhau. Để lặp lại kỳ 30 ngày trong
báo cáo, dùng các file từ 02/12 đến 31/12. Đây là đánh giá cùng nguồn với tập
huấn luyện. MC Dropout có thể làm dự báo PI-BHTF thay đổi nhẹ giữa các lần chạy.

Dữ liệu của Yue Liu (2024), [Wind and solar power generation dataset, v1](https://doi.org/10.17632/gxc6j5btrx.1),
theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dự án ghép dữ liệu
theo giờ, chuyển tên cột và chia thành các file theo ngày.

Để tải dữ liệu Mendeley và tạo một file khác, chọn giờ cuối lịch sử bằng `--anchor`.

```powershell
python scripts/download_recent_evaluation_data.py --anchor "2019-11-15 23:00" --output data/evaluation/test_2019-11-16.xlsx
```


## Giới hạn hiện tại

- Forecast chỉ hỗ trợ các horizon có trong checkpoint thực tế; artifact hiện
  tại được cấu hình H1–H24.
- Không có dữ liệu tương lai được dùng để tạo forecast.
- Chưa có retraining trong website.
- Chưa có xác nhận browser automation trong môi trường thiếu Streamlit.
- `docs/MODEL_CONTRACT.md` và `docs/IMPLEMENTATION_PLAN.md` chưa được cung cấp
  trong repository hiện tại.
- Không có thông tin repository nghiên cứu hoặc giấy phép bên ngoài trong
  source hiện tại; notebook local là nguồn tham chiếu được kiểm tra.
