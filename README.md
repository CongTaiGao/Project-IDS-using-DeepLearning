# Multi-Scale Convolutional Autoencoder with Latent Feature Gating for Web Query Anomaly Detection
## Đề tài: Phát triển IDS phát hiện truy vấn bất thường bằng học sâu

---


**Thành viên thực hiện**:

- Cao Thông Thái
- Phạm Thủy Tiên (https://github.com/ttien-pham)

**Giảng viên hướng dẫn**: TS. Trần Trung Tín (Email: trantrungtin@tdtu.edu.vn)

---

**Mô tả đề tài**:

Sự gia tăng của các kỹ thuật né tránh tấn công Web làm gia tăng rủi ro an ninh mạng, khiến bài toán phát hiện truy vấn bất thường trở nên phức tạp. Các kiến trúc Autoencoder tái tạo truyền thống thường gặp hiện tượng quá tổng quát hóa (Over-generalization) và ghi nhớ nhiễu (Memorization effect), dẫn đến việc tái tạo quá tốt các payload tấn công tinh vi và làm suy giảm độ chính xác. Đề tài đề xuất mô hình MS-1D-CNN-AE nâng cấp, tích hợp bộ lọc đặc trưng ẩn và cơ chế tối ưu gradient động cho bài toán phát hiện truy vấn Web bất thường.

Mô hình giải quyết các hạn chế trên qua ba thành phần cốt lõi. Thứ nhất là khối Tích chập 1D Đa tỷ lệ (MS-1D-CNN) sử dụng các kích thước kernel 3, 5 và 7 để trích xuất song song ngữ cảnh ký tự từ chuỗi ngắn đến chuỗi dài. Thứ hai là khối Lọc đặc trưng ẩn (Latent Feature Gate) ứng dụng cơ chế cổng điều tiết tại Bottleneck, giúp tự động triệt tiêu các đặc trưng rác và nhiễu trước khi đưa qua Decoder tái tạo. Thứ ba là hàm Composite Loss kết hợp giữa Reconstruction Loss và Latent Consistency Loss. Mô hình ưu tiên sử dụng cơ chế điều chỉnh trọng số gradient động (Adaptive Gradient Weighting) dựa trên tỷ lệ Frobenius Norm của Gradient kết hợp EMA để cân bằng độ lớn gradient giữa hai thành phần loss nhằm hạn chế sự mất cân bằng trong quá trình tối ưu hóa. Trong trường hợp cơ chế Adaptive chưa đảm bảo tính ổn định hoặc hội tụ, mô hình chuyển sang sử dụng Fixed Composite Loss với trọng số λ cố định làm phương án thay thế nhằm đảm bảo tiến độ và tính ổn định của quá trình huấn luyện.


---

### Cấu trúc thư mục:
```bash
Project/
│
├── datasets/    #Chứa các tập dữ liệu
│
├── docs/        #Chứa các tài liệu, báo cáo dự án
│
├── src/         #Chứa mã nguồn
│
├── models/      #Chứa các tệp .pth dữ liệu đã được huấn luyện
│
└── README.md   
```

---

## Tuần 1

### Môi trường:

**Local**

- Ngôn ngữ lập trình: Python 3.12
- Thư viện huấn luyện: Pytorch 2.13.0
- Phiên bản CUDA: 13.3
- Hề điều hành: Ubuntu 24.04

**Cloud**

Google colab

### Dataset lựa chọn:
- **SR-BH20**: là tập dữ liệu mở chuyên biệt cho an ninh mạng, chứa các chuỗi HTTP request/URL được gán nhãn gồm truy vấn lành tính (Benign) và truy vấn độc hại (Malicious). Tập dữ liệu này thường được sử dụng để huấn luyện, kiểm thử các mô hình học máy/học sâu trong bài toán phát hiện truy vấn bất thường và ngăn chặn tấn công Web (SQLi, XSS, Path Traversal...).
- **Tác giả SR-BH20**: Tomás Sureda Riera, Juan Ramón Bermejo Higuera
- **Số lượng mẫu**: (Normal/Attack): 525.195 / 382.619
- **Đường dẫn**: https://fkie-cad.github.io/COMIDDS/content/datasets/sr_bh_2020/

- **Một số tập dữ liệu khác**: CISC2010, Superviz25SQL

## Tuần 2


*Nội dung đang cập nhật...*
