Bạn có thể dùng prompt sau:

```text
Hãy xây dựng một dự án Python + Streamlit bằng tiếng Việt cho đề tài:

“Deep Learning dự báo năng lượng tái tạo Solar + Wind với Uncertainty Quantification”.

Mục tiêu: tạo website cho phép người dùng tải file Excel dữ liệu lịch sử lên, sau đó dự báo Solar và Wind trong 24 giờ tiếp theo bằng model PI-BHTF đã train.

## 1. Công nghệ

- Python 3.10+
- Streamlit
- PyTorch
- Pandas
- NumPy
- OpenPyXL
- Joblib
- Plotly hoặc Matplotlib
- Không train lại model trong website

## 2. Artifact model

Website phải load các file:

```text
artifacts/deployment/
├── PI_BHTF.pt
├── preprocessing.joblib
└── config.json
```

Trong đó:

- `PI_BHTF.pt`: checkpoint PI-BHTF;
- `preprocessing.joblib`: feature columns, scaler, median, quantile, capacity proxy và `q_std`;
- `config.json`: cấu hình horizon và uncertainty.

Phải tái tạo chính xác class `PIBHTFNet` giống lúc train, gồm:

- Solar branch;
- Wind branch;
- Temporal branch;
- Cross-context branch;
- Gating layer;
- Mean head;
- Log-variance head.

Không được tự fit lại scaler hoặc thay đổi feature schema khi inference.

## 3. Giao diện website

Tất cả nội dung giao diện phải bằng tiếng Việt.

Trang chính gồm:

- Tiêu đề đề tài;
- Mô tả ngắn về model;
- Button tải template Excel;
- Component upload file Excel;
- Button “Dự báo 24 giờ”;
- Khu vực hiển thị lỗi dữ liệu;
- Bảng kết quả;
- Biểu đồ dự báo Solar/Wind;
- Button tải kết quả dự báo Excel.

## 4. Template Excel

Tạo button tải file:

```text
template_du_bao_solar_wind.xlsx
```

Template phải có:

- Row 1: header tiếng Việt, hiển thị cho người dùng;
- Row 2: header tiếng Anh/canonical, ẩn hoàn toàn;
- Từ row 3: dữ liệu lịch sử theo giờ.

Header row 1:

```text
Thời gian
Công suất Solar
Công suất Wind
Nhiệt độ
Độ ẩm
Bức xạ mặt đất
Bức xạ khí quyển
Tốc độ gió
Mật độ không khí
```

Header row 2:

```text
timestamp
solar_power_raw
wind_power_raw
temperature
humidity
irradiance_ground
irradiance_atmospheric
wind_speed
air_density
```

Dùng OpenPyXL để:

- Tạo file Excel;
- In đậm row 1;
- Ẩn row 2 bằng `row_dimensions[2].hidden = True`;
- Cố định hai dòng header;
- Định dạng cột timestamp;
- Tạo tối thiểu 48 dòng trống để người dùng nhập dữ liệu.

## 5. Quy tắc kiểm tra file upload

File upload phải:

- Có phần mở rộng `.xlsx`;
- Có đủ row 1 và row 2;
- Row 2 phải chứa đúng canonical headers;
- Có tối thiểu 48 dòng dữ liệu;
- Có timestamp theo giờ;
- Timestamp không được trùng;
- Timestamp phải tăng dần;
- Không có khoảng thời gian bị thiếu;
- Các cột số phải chuyển đổi được sang numeric;
- Không được chứa giá trị vô hạn;
- Dữ liệu dòng cuối cùng là thời điểm hiện tại `t0`.

Nếu sai, hiển thị lỗi bằng tiếng Việt, ví dụ:

```text
File cần tối thiểu 48 dòng dữ liệu lịch sử theo giờ.
Thiếu cột: wind_speed.
Timestamp đang bị trùng.
Khoảng thời gian không liên tục.
```

Khi đọc Excel, dùng row 2 làm schema canonical, không dùng row 1 để xử lý model.

## 6. Feature engineering

Phải tái sử dụng chính xác logic feature engineering trong notebook train:

- Calendar features:
  - hour_sin;
  - hour_cos;
  - dayofyear_sin;
  - dayofyear_cos;
  - month_sin;
  - month_cos;
  - is_daylight_proxy.

- Lag features:

```text
1, 2, 3, 6, 12, 24 giờ
```

- Rolling windows:

```text
3, 6, 12, 24 giờ
```

- Rolling mean, std, min, max;
- Ramp features;
- Volatility features;
- Solar irradiance interaction;
- Wind speed interaction;
- Wind speed squared/cubed;
- Density-adjusted wind speed;
- Solar irradiance gate;
- Wind power curve basis.

Chỉ sử dụng dữ liệu quá khứ và hiện tại. Không sử dụng dữ liệu tương lai để tạo input feature.

## 7. Dự báo

Model dự báo:

```text
solar_power_h1 ... solar_power_h24
wind_power_h1  ... wind_power_h24
```

Dùng dòng cuối cùng `t0` để dự báo:

```text
t0 + 1 giờ
...
t0 + 24 giờ
```

Dùng MC Dropout với khoảng 30–50 lần forward pass.

Tính uncertainty:

```text
epistemic uncertainty = variance của các MC predictions
aleatoric uncertainty = variance từ logvar head
total_std = sqrt(epistemic + aleatoric)
```

Dùng `q_std` đã lưu trong `preprocessing.joblib` để tạo standardized conformal interval:

```python
lower = prediction - q_std * total_std
upper = prediction + q_std * total_std
```

Clip kết quả normalized về `[0, 1.5]`.

Sau đó chuyển về công suất thực tế:

```python
solar_raw = solar_normalized * solar_capacity_proxy
wind_raw = wind_normalized * wind_capacity_proxy
```

## 8. Bảng kết quả

Hiển thị bảng:

```text
Thời gian dự báo
Solar dự báo
Solar thấp nhất 90%
Solar cao nhất 90%
Wind dự báo
Wind thấp nhất 90%
Wind cao nhất 90%
```

Ví dụ:

```text
2026-12-15 01:00
Solar: 125.4
Solar lower 90%: 98.1
Solar upper 90%: 153.7
Wind: 220.8
Wind lower 90%: 190.4
Wind upper 90%: 251.3
```

## 9. Biểu đồ

Tạo hai biểu đồ:

1. Solar forecast:
   - đường dự báo;
   - vùng uncertainty 90%.

2. Wind forecast:
   - đường dự báo;
   - vùng uncertainty 90%.

Trục X là thời gian, trục Y là công suất.

## 10. Download kết quả

Tạo button:

```text
Tải kết quả dự báo Excel
```

File kết quả gồm các cột:

```text
forecast_time
solar_prediction
solar_lower_90
solar_upper_90
wind_prediction
wind_lower_90
wind_upper_90
```

## 11. Cấu trúc project

Tạo cấu trúc:

```text
solar-wind-forecast-app/
├── app.py
├── requirements.txt
├── README.md
├── artifacts/
│   └── deployment/
│       ├── PI_BHTF.pt
│       ├── preprocessing.joblib
│       └── config.json
├── src/
│   ├── model.py
│   ├── features.py
│   ├── excel_io.py
│   └── inference.py
└── tests/
    ├── test_excel_validation.py
    └── test_inference.py
```

## 12. Yêu cầu chất lượng

- Code đầy đủ, chạy được, không viết pseudocode;
- Tách UI, model, feature engineering và Excel processing thành module riêng;
- Dùng `st.cache_resource` để load model một lần;
- Không load model lại sau mỗi thao tác UI;
- Xử lý lỗi rõ ràng bằng tiếng Việt;
- Không train lại trong app;
- Không fit lại scaler;
- Có README hướng dẫn cài đặt và chạy:

```bash
pip install -r requirements.txt
streamlit run app.py
```

- Viết test cho:
  - kiểm tra header;
  - kiểm tra dữ liệu tối thiểu 48 dòng;
  - kiểm tra timestamp;
  - kiểm tra output có đủ 24 giờ;
  - kiểm tra lower <= prediction <= upper.
```
