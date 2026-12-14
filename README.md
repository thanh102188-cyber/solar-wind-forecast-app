# Solar + Wind Forecast App

Ứng dụng Streamlit dự báo năng lượng tái tạo Solar + Wind với Uncertainty
Quantification. Phase 01 chỉ khởi tạo cấu trúc project và entry point tối
thiểu; chưa triển khai model, preprocessing, inference hoặc UI hoàn chỉnh.

## Yêu cầu

- Python 3.10 trở lên
- Các dependency trong `requirements.txt`

## Thiết lập môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Chạy ứng dụng

```powershell
streamlit run app.py
```

## Chạy kiểm tra

```powershell
pytest
```

Các artifact deployment hiện có nằm trong `artifacts/deployment/` và không
được tạo lại trong Phase 01. `docs/MODEL_CONTRACT.md` cần được bổ sung trước
khi triển khai các Phase liên quan đến model hoặc inference.

