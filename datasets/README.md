

#  TẬP DỮ LIỆU WEB ATTACK & SQL INJECTION

##  Chi tiết các Loại kiểu Tấn công trong Dataset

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


