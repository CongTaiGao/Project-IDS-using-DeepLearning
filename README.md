## Đề tài: Phát triển IDS phát hiện truy vấn bất thường bằng học sâu

Thành viên thực hiện:

- Cao Thông Thái
- Phạm Thủy Tiên

Giảng viên hướng dẫn: TS. Trần Trung Tín (Email: trantrungtin@tdtu.edu.vn)

### Mô tả đề tài:

- Hiện thực hệ thống phát hiện và phân loại dữ liệu bình thường & độc hại với đầu vào là các tập dữ liệu truy vấn log web HTTP/HTTPS và SQL
- Tiền xử lý dữ liệu: Input các chuỗi log, text -> Làm sạch và chuyển đổi thành các Token -> Embedding
- Hệ thống sử dụng 2 mô hình có giám sát: Học máy (Random Forest) và Học sâu (Long Short-Term memory - LSTM)
- Kết hợp và so sánh thêm giữa mô hình không giám sát (504091 - Dự án CNTT) và có giám sát
- Giao diện dashboard cho quản trị viên
- Output sản phẩm: Kết quả phát hiện và phân loại Web attack/SQL injection/Normal, Biểu đồ so sánh giữa 2 mô hình học máy và học sâu / Giám sát và không giám sát, Đánh giá khuyến nghị cho các mô hình, Trang UI hiển thị thống kê các dữ liệu, nhật ký ghi nhận bất thường


### Cấu trúc thư mục
```bash
Project/
│
├── datasets/    #Chứa các tập dữ liệu
│
├── docs/        #Chứa các tài liệu, báo cáo dự án
│
├── src/         #Chứa mã nguồn
│
└── README.md   
```

Nội dung đang cập nhật...
