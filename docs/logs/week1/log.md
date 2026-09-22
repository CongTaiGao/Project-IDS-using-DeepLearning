## *Tuần 1*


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

Xem commit:

- [eba6e26](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/commit/eba6e26)


- [430f86f](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/commit/430f86f)

