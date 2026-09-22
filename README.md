# Multi-Scale Latent-Gated Convolutional Autoencoder for Unsupervised HTTP Request Anomaly Detection
## Đề tài: Phát triển IDS phát hiện truy vấn bất thường bằng học sâu

---


**Thành viên thực hiện**:

- Cao Thông Thái (https://github.com/CongTaiGao)
- Phạm Thủy Tiên (https://github.com/ttien-pham)

**Giảng viên hướng dẫn**: TS. Trần Trung Tín (Email: trantrungtin@tdtu.edu.vn)

---

---

### Cấu trúc thư mục:
```bash
Project/
│
├── datasets/    #Chứa các tập dữ liệu
│
├── docs/        #Chứa các tài liệu, log báo cáo dự án
│
├── src/         #Chứa mã nguồn
│
├── models/      #Chứa các tệp .pth dữ liệu đã được huấn luyện
│
└── README.md   
```

---

## Tuần 7

- [Log Tuần 7 Cao Thông Thái](docs/logs/week7/sv1.md)

- [Log Tuần 7 Phạm Thủy Tiên](docs/logs/week7/sv2.md)

## Tuần 6

- [Log Tuần 6 Cao Thông Thái](docs/logs/week6/sv1.md)

- [Log Tuần 6 Phạm Thủy Tiên](docs/logs/week6/sv2.md)

## Tuần 5

(*Nghĩ lễ quốc khánh 2/9*)

Bắt đầu từ 3/9/2026:
- [Log Tuần 5 Cao Thông Thái](docs/logs/week5/sv1_02.md)

- [Log Tuần 5 Phạm Thủy Tiên](docs/logs/week5/sv2.md)



## Tuần 4
- [Log Tuần 4 Cao Thông Thái](docs/logs/week4/sv1.md)

- [Log Tuần 4 Phạm Thủy Tiên](docs/logs/week4/sv2.md)

## Tuần 3
- [Log Tuần 3 Cao Thông Thái](docs/logs/week3/sv1.md)

- [Log Tuần 3 Phạm Thủy Tiên](docs/logs/week3/sv2.md)

## Tuần 2
- [Log Tuần 2 Cao Thông Thái](docs/logs/week2/sv1.md)

- [Log Tuần 2 Phạm Thủy Tiên](docs/logs/week2/sv2.md)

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


*Nội dung đang cập nhật...*



