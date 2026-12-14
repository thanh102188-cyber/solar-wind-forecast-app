Hãy tạo file AGENTS.md tại thư mục gốc của project để quy định các nguyên tắc phát triển sau.

# Project Overview

Tên đề tài: Deep Learning dự báo năng lượng tái tạo Solar + Wind với Uncertainty Quantification.

Công nghệ: Python, Streamlit, PyTorch, Pandas, NumPy, OpenPyXL, Joblib, Plotly, Pytest.

Định hướng UI: shadcn/ui, Modern SaaS Dashboard, tối giản, chuyên nghiệp, toàn bộ nội dung giao diện bằng tiếng Việt.

# Development Rules

- Chỉ triển khai đúng phạm vi Phase được giao.
- Không tự ý triển khai Phase tiếp theo.
- Đọc và hiểu source code hiện tại trước khi sửa.
- Tái sử dụng code có sẵn, tránh duplicate code.
- Không refactor những module không liên quan.
- Không tự ý thay đổi kiến trúc project đã thống nhất.
- Không over-engineering.
- Sử dụng type hints và tuân thủ PEP 8.
- Tách biệt business logic, inference và UI.
- Không hard-code đường dẫn tuyệt đối.
- Không tự commit hoặc push Git khi chưa được yêu cầu.

# Machine Learning Rules

Notebook huấn luyện và artifact thực tế là nguồn thông tin chính xác duy nhất cho inference.

- Không tự thay đổi kiến trúc PIBHTFNet.
- Không thay đổi feature schema.
- Không thay đổi thứ tự features và targets.
- Không fit lại scaler.
- Không train lại model trong website.
- Không sử dụng dữ liệu tương lai.
- Không tạo model checkpoint giả.
- Không tạo kết quả dự báo giả.
- Không tự nội suy các forecast horizon mà model không hỗ trợ.
- Không tự suy đoán metadata hoặc đơn vị công suất.
- Không che giấu lỗi artifact không tương thích.

# UI Rules

- Phong cách shadcn/ui.
- Sử dụng design tokens thống nhất.
- Không gradient, glassmorphism hoặc hiệu ứng trang trí dư thừa.
- Không dùng emoji thay thế icon.
- Không hiển thị KPI hoặc biểu đồ giả.
- Hỗ trợ responsive desktop, laptop và tablet.
- Có empty state, loading state và error state.
- Ưu tiên component đơn giản, dễ bảo trì.

# Workflow

Trước mỗi Phase:

1. Đọc AGENTS.md.
2. Kiểm tra source code hiện tại.
3. Kiểm tra git status.
4. Xác định các file cần tạo hoặc chỉnh sửa.
5. Nêu ngắn gọn kế hoạch triển khai.

Sau mỗi Phase:

1. Chạy các test liên quan.
2. Kiểm tra lỗi runtime nếu có thể.
3. Kiểm tra git diff.
4. Liệt kê file đã tạo và chỉnh sửa.
5. Giải thích những quyết định kỹ thuật quan trọng.
6. Báo cáo kết quả test thực tế.
7. Báo cáo những vấn đề chưa giải quyết.
8. Đề xuất commit message.
9. Dừng lại để người dùng review.

Không báo cáo hoàn thành nếu chưa kiểm thử hoặc còn thiếu điều kiện nghiệm thu. Phân biệt rõ test thành công, test thất bại và test chưa thể chạy.

Trong nhiệm vụ hiện tại, chỉ tạo AGENTS.md, chưa triển khai application.
