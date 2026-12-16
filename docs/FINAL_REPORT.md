# Final Code Review and Quality Assurance Report

Ngày review: 2026-12-14

## Phạm vi review

Đã review source, notebook huấn luyện, deployment artifacts hiện có, UI
Streamlit, test files và dependency manifest.

Hai tài liệu được yêu cầu nhưng chưa có trong repository:

- `docs/MODEL_CONTRACT.md`
- `docs/IMPLEMENTATION_PLAN.md`

Notebook huấn luyện và schema trong `artifacts/deployment/` được dùng làm
nguồn đối chiếu thay thế. Đây là giới hạn quan trọng của review.

## Chức năng đã hoàn thành

- Excel template với canonical schema row 2.
- Excel validation theo timestamp, schema, số dòng, numeric values và hourly gap.
- Tái tạo kiến trúc `PIBHTFNet` từ notebook.
- Strict loading cho checkpoint, preprocessing và config.
- Feature engineering parity với notebook và saved preprocessing.
- Inference tại t0 cho các horizon có trong checkpoint.
- MC Dropout, aleatoric variance, epistemic variance và conformal interval.
- Capacity scaling cho Solar và Wind.
- Streamlit dashboard upload, validation, forecast, KPI, charts và result table.
- Excel export kết quả và metadata.
- Model caching theo fingerprint artifact.
- Session state cho upload, validation, forecast và export bytes.

## Code review

Đã kiểm tra:

- Không phát hiện import thừa qua kiểm tra AST.
- Không phát hiện circular import nội bộ.
- Không phát hiện đường dẫn tuyệt đối trong source application.
- Không có `strict=False`, `backward()` hoặc thao tác fit scaler trong inference.
- Business logic được tách khỏi Streamlit view.
- Các magic number chính liên quan model nằm ở constants/metadata hoặc phản ánh
  trực tiếp notebook.
- Error hiển thị trên UI được chuyển thành thông báo tiếng Việt, không lộ stack
  trace.
- MC Dropout dùng `inference_mode`, chỉ bật Dropout và giữ module khác ở eval;
  model dùng chung được bảo vệ bằng lock.

## Machine Learning review

- Kiến trúc branch/gating/fusion/head khớp cell `PIBHTFNet` trong notebook.
- Checkpoint được load strict và đối chiếu input/output/schema.
- Feature order lấy từ `preprocessing.joblib`.
- Target order là Solar H1–H24 rồi Wind H1–H24 theo checkpoint.
- Không nội suy horizon thiếu.
- Không train lại hoặc cập nhật parameter trong inference.
- Scaler, quantile, median và capacity proxy chỉ được đọc từ artifact.
- MC Dropout dùng 40 mẫu mặc định tương thích artifact hiện tại; config có thể
  cung cấp `mc_dropout_samples` trong khoảng 30–50.
- Aleatoric variance dùng `mean(exp(logvar))`; epistemic variance dùng variance
  của MC predictions.
- `q_std` bắt buộc phải có trước khi tạo prediction interval.
- Prediction và interval được clip normalized về `[0, 1.5]` trước capacity scaling.

Không thể xác nhận các điểm trên bằng integration test runtime vì môi trường
hiện tại chưa có PyTorch, Pandas, Joblib và Pytest.

## Functional testing

Luồng đã được rà soát bằng code:

1. Tải template Excel.
2. Upload file `.xlsx`.
3. Validate dữ liệu.
4. Bấm dự báo thủ công.
5. Hiển thị KPI từ forecast result.
6. Hiển thị biểu đồ Plotly từ forecast result.
7. Hiển thị bảng kết quả.
8. Tải workbook kết quả và metadata.
9. Upload file mới sẽ xóa result/export cũ.
10. Artifact lỗi hoặc thay đổi sẽ không dùng cache/model result cũ.

Runtime integration chưa được thực hiện thành công.

## UI review

Đã rà soát code và CSS cho:

- Desktop, laptop và layout hai chart.
- Tablet thông qua responsive columns và CSS breakpoint.
- Mobile ở mức sử dụng cơ bản với Streamlit responsive layout.
- Visual hierarchy, spacing, border, typography và màu Solar/Wind.
- Empty, loading, error và success states.
- Không dùng gradient, glassmorphism, neon hoặc emoji.
- Không hiển thị KPI/forecast giả.

Browser automation và screenshot chưa thực hiện được vì Streamlit chưa được
cài trong môi trường hiện tại.

## Kiểm thử thực tế

| Kiểm tra | Kết quả |
|---|---|
| `python -m compileall` | Passed |
| `pytest -v` | Chưa chạy: thiếu module `pytest` |
| Unit test runtime | Chưa collection |
| Integration test model thật | Chưa chạy |
| Streamlit startup | Chưa chạy: thiếu `streamlit` |
| Browser/screenshot | Chưa thực hiện |

Số test runtime: **0 passed, 0 failed, 0 skipped; test collection chưa thể
thực hiện**.

## Giới hạn còn tồn tại

- Chưa có `MODEL_CONTRACT.md` và `IMPLEMENTATION_PLAN.md`.
- Chưa cài dependencies trong môi trường QA.
- Chưa xác nhận load artifact thật và forecast thực tế.
- Chưa xác nhận giao diện bằng browser ở các viewport yêu cầu.
- Đơn vị công suất chưa được suy đoán nếu metadata không cung cấp.
- `old.md` là file chưa track có sẵn và không thuộc phạm vi review/chỉnh sửa.

## Hướng dẫn chạy

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

## Definition of Done

- [x] Source compile được.
- [x] Template và validation đã có.
- [x] Model loader strict đã có.
- [x] Feature engineering và inference pipeline đã có.
- [x] Uncertainty và conformal interval đã có.
- [x] Dashboard và export đã có.
- [x] Cache fingerprint và session state đã có.
- [x] README tiếng Việt đã hoàn thiện.
- [x] Final report đã tạo.
- [ ] `pytest -v` chạy thành công trong môi trường đầy đủ.
- [ ] Integration test với model thật thành công.
- [ ] Browser/screenshot QA thành công trên desktop, laptop và tablet.
- [ ] Bổ sung và phê duyệt `MODEL_CONTRACT.md`.
- [ ] Bổ sung và phê duyệt `IMPLEMENTATION_PLAN.md`.

Do các mục integration, runtime test và browser QA chưa hoàn thành, project
chưa được tuyên bố hoàn tất toàn bộ.
