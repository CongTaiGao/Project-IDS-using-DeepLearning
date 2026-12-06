# Mạng tự mã hóa tích chập nhất quán biểu diễn ẩn cho phát hiện bất thường trong yêu cầu Web

*Tên đề tài chính thức: Phát triển hệ thống phát hiện truy vấn Web bất thường bằng Mạng tự mã hóa Nhất quán Biểu diễn Ẩn*


**Sinh viên thực hiện**:

- Cao Thông Thái ([CongTaiGao](https://github.com/CongTaiGao))
- Phạm Thủy Tiên ([ttien-pham](https://github.com/ttien-pham))

**Giảng viên hướng dẫn**: TS. Trần Trung Tín (Github: [tranttin](https://github.com/tranttin) | Email: trantrungtin@tdtu.edu.vn)

---

Repository này trình bày nghiên cứu phát hiện yêu cầu Web bất thường trên tập dữ liệu SR-BH 2020. Mô hình MSLG-CAE được đề xuất là một mạng tự mã hóa ở mức ký tự, kết hợp tích chập đa tỉ lệ, cổng điều tiết đặc trưng ẩn và hàm mất mát nhất quán biểu diễn ẩn. Nghiên cứu so sánh MSLG-CAE với các mô hình đối sánh học máy truyền thống và học sâu, khảo sát đóng góp của các thành phần và cơ chế điều chỉnh trọng số thích nghi thông qua thí nghiệm cắt bỏ, đồng thời phân tích biểu diễn ẩn và điểm bất thường để đánh giá khả năng phân tách yêu cầu thông thường và yêu cầu tấn công.

## Tập dữ liệu

### Thông tin tập dữ liệu

- **Tên**: SR-BH20 Multi-label Dataset

- **Tác giả**: Tomás Sureda Riera, Juan Ramón Bermejo Higuera, Javier Bermejo Higuera, José Javier Martínez Herraiz, Juan Antonio Sicilia Montalvo

- **Nguồn**: [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OGOIXX)

- **DOI**: 10.7910/DVN/OGOIXX

- **Mục đích**: Huấn luyện và đánh giá mô hình

- **Phạm vi sử dụng**: Chỉ phục vụ mục đích học thuật và nghiên cứu

- **Giấy phép**: CC0 1.0

- **Tài liệu tham khảo**: *A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques, Computers & Security, 2022.*


## Cấu trúc repository
```bash
Project/
│
├── datasets/     # chứa tập dữ liệu
│
├── docs/         # chứa tài liệu và nhật ký
│   │ 
│   ├─ logs/      # nhật ký theo tuần
│   │ 
│   ├─ notes/     # ghi chú
│   │ 
│   ├─ papers/    # tài liệu tham khảo
│   │
│   └─ report/    # báo cáo khóa luận
│
├── models/       # chứa các checkpoint của mô hình 
│
├── src/          # chứa mã nguồn Python và notebook
│   │
│   ├─ python/    # toàn bộ mã nguồn Python, bao gồm demo.py
│   │
│   └─ snapshots/ # bản lưu mã Python và notebook (chủ yếu ở nhánh Git /test)
│
├──.gitignore
│
├── README.md   
│
└── requirements.txt
```


## Cài đặt

- Phiên bản Python yêu cầu: 3.12

**Tải về:** Tải repository từ GitHub hoặc sao chép bằng lệnh:
```bash
git clone https://github.com/CongTaiGao/Project-IDS-using-DeepLearning
cd Project-IDS-using-DeepLearning
```
**Tải xuống tập dữ liệu**
```bash
python datasets/download_data.py
```

**Tạo môi trường ảo**
    
- Windows / Powershell

```bash
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

- Linux / zsh Terminal


```bash
python -m venv .venv
source ./.venv/bin/activate
```


**Cài đặt các thư viện phụ thuộc**

```bash
python -m pip install -r requirements.txt
```




## Các lệnh chạy

**Chạy toàn bộ thí nghiệm**


```bash
python src/python/main.py
```

Chương trình tự đặt thư mục làm việc tại thư mục gốc của repository và không đọc hoặc thực thi notebook Jupyter. Hãy cài đặt các thư viện Python cần thiết và bảo đảm có một trong hai tệp `datasets/data_capec_multilabel.csv` hoặc `datasets/SR-BH 2020.zip`.

Khi chạy toàn bộ, chương trình thực hiện tiền xử lý, huấn luyện và đánh giá các mô hình đối sánh, thí nghiệm cắt bỏ, phân tích theo nhãn tấn công và vẽ biểu đồ. Quá trình này có thể mất nhiều thời gian vì cần huấn luyện nhiều mô hình trên nhiều seed. Các checkpoint được lưu trong `models/`. Tệp kết quả được ghi vào một thư mục mới trong `docs/results/`; hãy dùng tên thư mục được in ra khi chạy.


**Chỉ chạy các mô hình đối sánh**

```bash
python src/python/main.py --mode baseline
```

**Chỉ chạy thí nghiệm cắt bỏ**

```bash
python src/python/main.py --mode ablation
```

Chế độ baseline chạy các mô hình đối sánh trên những lần chia chung đã cấu hình. Chế độ ablation chạy các cấu hình cắt bỏ trên những lần chia tương ứng. Cả hai chế độ đều chuẩn bị tập dữ liệu và tạo thư mục kết quả/checkpoint mới. Nếu không truyền `--mode`, chương trình sẽ chạy cả hai phần.

**Sử dụng lại checkpoint từ lần chạy trước**

```bash
python src/python/main.py --mode baseline --reuse-model-dir models/RUN_FOLDER/SHARED_SPLITS_FOLDER
```

Đối với checkpoint của thí nghiệm cắt bỏ, hãy dùng thư mục chia tập tương ứng; thư mục này cần chứa thư mục con `ablation/`. Chỉ có thể sử dụng lại checkpoint khi cách chia dữ liệu và cấu hình mô hình khớp với lần chạy hiện tại. Những checkpoint bị thiếu hoặc không khớp sẽ được huấn luyện lại.

Các tệp dùng chung trong `src/package/` được các chương trình trên nhập vào và không được thiết kế để chạy riêng lẻ.


**Hiển thị giá trị trung bình và độ lệch chuẩn của kết quả đối sánh trên năm seed**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view metrics
```

**Hiển thị kết quả thí nghiệm cắt bỏ**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view ablation
```

**Hiển thị các chỉ số theo nhãn tấn công**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view attacks
```

Các lệnh này đọc những tệp CSV đã có và không bắt đầu huấn luyện.

**Xem biểu đồ đối sánh từ các chỉ số đã lưu**

```bash
python src/python/view_results.py --results-dir docs/results/RUN_FOLDER --view plots
```

**Chạy demo trên dòng lệnh**

```bash
python src/python/demo.py 
```

Hiển thị các tùy chọn dòng lệnh:

```bash
python src/python/demo.py --help
```

## Tài liệu


| Tài liệu | Mô tả | 
| --- | ------ | 
| [Báo cáo luận văn](docs/report/Baocao.pdf)  | Báo cáo đầy đủ của đề tài | 
| [Nhật ký tiến độ hằng tuần](docs/logs/) | Cập nhật tiến độ và các thí nghiệm theo tuần | 
| [Hướng dẫn cài đặt và sử dụng](src/python/README.md) | Hướng dẫn cài đặt và các lệnh chạy chi tiết | 
| [Các bài báo tham khảo](docs/papers/papers.md) | Các bài báo nghiên cứu và tài liệu liên quan |

---

*Cập nhật lần cuối: 25/11/2026*



