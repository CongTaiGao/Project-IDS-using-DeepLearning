

#  TẬP DỮ LIỆU WEB ATTACK & SQL INJECTION


---

## 1. Mục tiêu & Phạm vi Huấn luyện

Hệ thống tập trung vào 2 bài toán phát hiện truy vấn bất thường chính:

1. **Phát hiện Tấn công Web tổng quát (Web Attack Detection):** Kiểm soát lưu lượng HTTP (URL, Headers, Parameters, Body) để phát hiện XSS, Command Injection, Path Traversal, File Inclusion...
2. **Phát hiện SQL Injection chuyên sâu (SQLi Detection):** Phân tích chuỗi truy vấn SQL thô ở mức Database Layer để phát hiện các payload tấn công vượt qua bộ lọc backend.

### Mô hình triển khai:
* **Học sâu (Deep Learning):** LSTM, GRU, LSTM, Autoencoder.
* **Học máy (Machine Learning):** Random Forest và Isolation Forest.

---


### Cấu hình `.gitignore` chuẩn cho Dataset:

File `.gitignore` dưới đây tự động bỏ qua toàn bộ các định dạng file dữ liệu nặng khi push code lên GitHub:

```gitignore
# Bỏ qua các thư mục chứa dữ liệu
data/*
!data/.gitkeep

# Bỏ qua các file thuộc 3 dataset
*csic*
*srbh*
*superviz*

# Bỏ qua các định dạng dữ liệu & file nén nặng
*.csv
*.xlsx
*.parquet
*.json
*.zip
*.rar
*.7z

```

---

##  2. Bảng tổng hợp & Mục đích sử dụng Dataset

| Dataset | Mục đích sử dụng chính | Tầng kiểm soát | Kiểu dữ liệu đầu vào | Mô hình áp dụng phù hợp |
|----------|-------------------------|----------------|----------------------|--------------------------|
| **Superviz25-SQL** | Kiểm thử và phát hiện chuyên sâu các dạng **SQL Injection** độc lập. | **Database Layer** (Truy vấn SQL) | Chuỗi câu lệnh SQL thô (`full_query`) |  - Isolation Forest<br>- Random Forest<br>- LSTM Autoencoder<br>- Random Forest |
| **SR-BH 2020** | Phát hiện đa dạng các loại **Web Attack** trên lưu lượng thực tế. | **Application / WAF Layer** | 24 đặc trưng số + HTTP Headers/Parameters |  - Isolation Forest<br>- Random Forest<br>- LSTM Autoencoder<br>- Random Forest |
| **CSIC 2010** | Đánh giá lưu lượng **HTTP Request** thô làm bộ dữ liệu baseline cho WAF. | **Network / HTTP Layer** | Raw HTTP Request (Method, URI, Body) |  - Isolation Forest<br>- Random Forest<br>- LSTM Autoencoder<br>- Random Forest |

---

##  3. Chi tiết các Loại kiểu Tấn công trong Dataset

### 1. Superviz25-SQL Dataset

* **Mục tiêu:** Đánh giá khả năng phát hiện các biến thể SQL Injection từ cơ bản đến phức tạp (đã mã hóa/obfuscated).
* **Các dạng tấn công chính:**
* **In-band SQLi:** Union-based SQLi, Error-based SQLi.
* **Inferential (Blind) SQLi:** Boolean-based Blind SQLi, Time-based Blind SQLi.
* **Piggybacked / Stacked Queries:** Chèn nhiều câu lệnh SQL nối tiếp bằng dấu `;`.


* **Cấu trúc phân bổ:**
* `Train Set`: **100% Benign (Lành tính)** $\rightarrow$ Dùng làm dữ liệu nền chuẩn cho **LSTM Autoencoder / Isolation Forest**.
* `Test Set`: Chứa hơn 3.3 triệu mẫu gồm cả Benign và đa dạng các kỹ thuật SQLi.



### 2. SR-BH 2020 Dataset

* **Mục tiêu:** Mô phỏng các cuộc tấn công web thực tế thu thập từ môi trường WordPress Honeypot thông qua ModSecurity WAF.
* **Các dạng tấn công chính (Phân loại theo tiêu chuẩn CAPEC):**
* **Cross-Site Scripting (XSS):** Stored XSS, Reflected XSS.
* **Path Traversal / Directory Traversal:** `../../etc/passwd`.
* **Command Injection / Remote Code Execution (RCE).**
* **Local / Remote File Inclusion (LFI/RFI).**
* **Cross-Site Request Forgery (CSRF) & Parameter Tampering.**



### 3. CSIC 2010 Dataset

* **Mục tiêu:** Cung cấp tập dữ liệu giao thức HTTP thô với hơn 36,000 request hợp lệ và 25,000 request tấn công.
* **Các dạng tấn công chính:** SQLi, XSS, Buffer Overflow, CRLF Injection, Parameter Tampering.

---

## 4. Quy trình Tiền xử lý Dữ liệu & Embedding (Data Preprocessing Pipeline)

Quy trình xử lý dữ liệu được thiết kế tối ưu hóa riêng cho từng họ kiến trúc mô hình:

```text
                               ┌─> Character-level Tokenization ──> Embedding ──> [ LSTM / GRU / Autoencoder ]
[ Raw Data: SQL / HTTP / CSV ] ┤
                               └─> TF-IDF N-grams / Feature Scaling ───────────> [ Random Forest / Isolation Forest ]

```

### A. Tiền xử lý & Embedding cho Mạng Học Sâu (LSTM / GRU / Autoencoder)

1. **Character-level Tokenization (Tách từ cấp độ Ký tự):**
* **Phương pháp:** Tách chuỗi SQL/URL thành từng ký tự riêng biệt (kể cả khoảng trắng và ký tự đặc biệt) thay vì tách theo từ.
* **Lý do chọn:** Các hành vi tấn công Injection phụ thuộc rất lớn vào ký tự cú pháp (như `'`, `"`, `--`, `;`, `=`, `%20`, `/*..*/`). Cách này giúp mô hình nhận diện được các payload cố tình viết hoa/thường đan xen hoặc mã hóa dạng Hex/URL.


2. **Sequence Padding & Truncation:**
* Cố định độ dài chuỗi đầu vào $N = 200$ ký tự bằng hàm `pad_sequences(..., maxlen=200, padding='post')` để đảm bảo kích thước tensor đồng nhất khi đưa vào mạng tuần hoàn.


3. **Character Embedding Layer:**
* Ánh xạ mỗi ID ký tự sang một Vector mật độ cao (Dense Vector Space, ví dụ: $D=64$).
* Tầng Embedding giúp LSTM/GRU học được mối quan hệ phụ thuộc theo chuỗi thời gian (Sequential dependence) giữa các ký tự liền kề nhau.



---

### B. Tiền xử lý cho Mô hình Học Máy (Random Forest / Isolation Forest)

1. **Trích xuất Đặc trưng Chuỗi bằng TF-IDF N-gram Ký tự (Cho Superviz25-SQL):**
* Áp dụng `TfidfVectorizer(analyzer='char', ngram_range=(2, 4))` để chuyển câu lệnh SQL thành ma trận tần suất n-gram ký tự.
* Giúp **Random Forest** phân biệt được tần suất xuất hiện bất thường của các cụm ký tự đặc biệt.


2. **Standard Feature Scaling (Cho SR-BH 2020):**
* Áp dụng `StandardScaler` trên 24 đặc trưng dạng số có sẵn của dataset SR-BH 2020 để đưa dữ liệu về cùng phân phối (Mean = 0, Std = 1), loại bỏ hiện tượng lệch tỷ trọng biến khi huấn luyện **Isolation Forest**.



---

### C. Chiến lược Tiền xử lý cho Bài toán Học Không Giám Sát (Anomaly Detection)

* **Thiết lập Baseline Lành tính (Benign Baseline):**
* Lọc tập dữ liệu huấn luyện chỉ lấy các mẫu lành tính (`label == 0` / `Benign`).


* **LSTM Autoencoder:**
* Mô hình nén chuỗi lành tính vào ẩn không gian (Latent Space) và tái tạo lại.
* **Ngưỡng phát hiện (Thresholding):** Tính **Sai số tái tạo (Reconstruction Error - MSE)**. Các truy vấn tấn công có cấu trúc lạ sẽ có sai số MSE cao vượt ngưỡng và bị đánh dấu là bất thường.


* **Isolation Forest:**
* Huấn luyện mô hình phân tách cô lập chỉ trên các vector đặc trưng lành tính. Các điểm dữ liệu tấn công nằm ngoài vùng phân phối sẽ bị cô lập nhanh hơn và trả về điểm bất thường (Anomaly Score) cao.



```

```
