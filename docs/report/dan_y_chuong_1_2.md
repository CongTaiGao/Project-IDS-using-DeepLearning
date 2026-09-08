
---
## Dàn ý Chương 1 & Chương 2

Thực hiện SV2: Phạm Thủy Tiên

Mục đích: bản dàn ý này là khung sườn để viết đầy đủ Chương 1, 2 ở Tuần 15 (theo kế hoạch). Mỗi mục có ghi chú **"Nội dung"** (ý cần triển khai) và **"Nguồn/minh chứng"** (tài liệu/kết quả thật trong repo để trích dẫn, tránh viết chung chung không có căn cứ khi bảo vệ).

---

## CHƯƠNG 1: TỔNG QUAN

### 1.1 Đặt vấn đề / Lý do chọn đề tài

**Nội dung:**
- Bối cảnh: ứng dụng Web ngày càng là bề mặt tấn công chính (SQLi, XSS, Path Traversal, Command Injection, HTTP Request Smuggling...); các payload hiện đại thường bị obfuscate/biến thể để né tránh phát hiện.
- Hạn chế của WAF/IDS truyền thống dựa trên luật (rule-based) hoặc chữ ký (signature-based): không tổng quát hóa được với biến thể tấn công mới (zero-day), tốn công duy trì luật thủ công.
- Vì sao chọn hướng học sâu + Anomaly Detection one-class: mô hình chỉ cần học phân bố truy vấn *lành tính* (Benign), không đòi hỏi tập dữ liệu tấn công được gán nhãn đầy đủ mọi loại - phù hợp với thực tế tấn công mới liên tục xuất hiện.

**Nguồn/minh chứng:**
- Phân loại các dạng tấn công trong dataset: [datasets/README.md](../../datasets/README.md)
- Số liệu thực tế: tỷ lệ Benign/Attack trong SR-BH20 sau cleaning. bản chuẩn hóa 3 trường (24.32% / 75.68%. tức 85.091 / 264.834 trên tổng 349.925 mẫu) — [docs/logs/week2/sv2.md](../logs/week2/sv2.md) mục 4.

### 1.2 Mục tiêu nghiên cứu

**Nội dung:**
- Mục tiêu tổng quát: xây dựng mô hình MS-1D-CNN-AE (Multi-Scale 1D-CNN Autoencoder) tích hợp Latent Feature Gate (LFG) và Composite Loss để phát hiện truy vấn Web bất thường ở mức ký tự (char-level).
- 3 câu hỏi nghiên cứu (Research Questions) làm khung cho Chương 4:
  - **RQ1**: Mô hình đề xuất có vượt trội hơn các baseline (Standard 1D-CNN-AE, LSTM-AE, Isolation Forest) không?
  - **RQ2**: Đóng góp riêng của từng thành phần (LFG, Composite Loss) là gì? (Ablation Study 4 cấu hình)
  - **RQ3**: Biểu diễn latent space có phân tách được Benign/Attack một cách trực quan không? (t-SNE/UMAP, KDE Plot)

**Nguồn/minh chứng:**
- Lịch trình RQ1 (tuần 9-10), RQ2 (tuần 11), RQ3 (tuần 13) trong `KẾ_HOẠCH-ĐỒ_ÁN_v7.xlsx`.
- Giả thuyết H1/H2 về trade-off Precision/Recall của LFG: [LFG_CompositeLoss_TechNote.md](../../../LFG_CompositeLoss_TechNote.md) mục 2.6 *(lưu ý: file TechNote hiện nằm ngoài repo, cần copy vào docs/ trước khi nộp báo cáo nếu muốn trích dẫn trực tiếp)*.

### 1.3 Đối tượng và phạm vi nghiên cứu

**Nội dung:**
- Đối tượng: chuỗi HTTP request line đã được chuẩn hóa, gồm **3 trường: method, URI, protocol**. Không xét các trường thuộc lớp mạng (IP, port), mã phản hồi HTTP, và **không dùng các header mở rộng** (`user_agent`, `referer`, `cookie`, `body`...).
- **Cơ sở của quyết định này (cần trình bày như một mini-ablation ở Chương 3):** các header mở rộng gây nhiễu cho mô hình — ROC-AUC tăng từ ≈ 0,59 (14 trường) lên ≈ 0,708 (3 trường), xem [docs/logs/week3/sv1.md](../logs/week3/sv1.md) mục 3.
- **Giới hạn cần nêu rõ:** bỏ `body` đồng nghĩa với việc không quan sát được các tấn công nằm trong phần thân request (SQLi/Command Injection qua POST, XSS qua form) — điều này đặt trần cho Recall và phải được ghi nhận trong phần Hạn chế.
- Phạm vi dữ liệu: tập SR-BH20 (dùng chính trong đồ án), có đối chiếu/nhắc đến CSIC 2010 và Superviz25-SQL như dữ liệu tham khảo/mở rộng.
- Phạm vi kỹ thuật: biểu diễn char-level (không dùng word-level/token BPE), kiến trúc Autoencoder một lớp (one-class), không triển khai thực tế thành sản phẩm WAF hoàn chỉnh (dừng ở mức nghiên cứu/đánh giá offline).

**Nguồn/minh chứng:**
- Định dạng chuẩn hóa request: [docs/logs/week2/sv1.md](../logs/week2/sv1.md) mục 1.
- Từ điển ký tự (68 mục, đã gồm `<PAD>`/`<UNK>`): [docs/logs/week2/sv1.md](../logs/week2/sv1.md) mục 3.

### 1.4 Ý nghĩa khoa học và thực tiễn

**Nội dung:**
- *Khoa học*: áp dụng lần đầu cơ chế Gate kiểu Highway Network/SE-Net vào latent bottleneck của Autoencoder cho bài toán char-level web anomaly detection (điểm mới, cần nói rõ đây là "áp dụng lại có trích dẫn", không phải "phát minh cơ chế mới").
- *Thực tiễn*: hướng tiếp cận không cần nhãn tấn công đầy đủ, có khả năng thích ứng với tấn công chưa từng thấy - giá trị tham khảo cho việc xây dựng lớp phát hiện bổ sung trước/song song với WAF truyền thống.

**Nguồn/minh chứng:**
- Trích dẫn nguồn gốc cơ chế Gate: [LFG_CompositeLoss_TechNote.md](../../../LFG_CompositeLoss_TechNote.md) mục 1.4 (Highway Networks - Srivastava et al. 2015; SE-Net - Hu et al. 2018; MemAE - Gong et al. 2019).

### 1.5 Bố cục đồ án

**Nội dung:** liệt kê ngắn gọn nội dung Chương 2 → 5 (Cơ sở lý thuyết, Mô hình đề xuất, Kết quả thực nghiệm, Kết luận), viết sau cùng khi đã có bản thảo đầy đủ các chương.

---

## CHƯƠNG 2: CƠ SỞ LÝ THUYẾT

### 2.1 Tổng quan về IDS và bài toán phát hiện bất thường Web

**Nội dung:**
- Phân biệt 2 hướng: Misuse Detection (dựa luật/chữ ký) vs Anomaly Detection (dựa mô hình hóa "bình thường", coi lệch chuẩn là bất thường).
- Vì sao bài toán này phù hợp Anomaly Detection one-class hơn là phân loại nhị phân có giám sát thông thường.

**Nguồn/minh chứng:** có thể trích các review paper về Web IDS/Anomaly Detection (cần bổ sung tài liệu tham khảo khi viết đầy đủ).

### 2.2 Các dạng tấn công Web phổ biến

**Nội dung:** mô tả ngắn gọn cơ chế + ví dụ payload cho từng loại: SQL Injection, XSS, Path Traversal, Command Injection, HTTP Request Smuggling/Splitting, Parameter Tampering.

**Nguồn/minh chứng:** [datasets/README.md](../../datasets/README.md) - danh sách phân loại theo chuẩn CAPEC đã dùng trong SR-BH20.

### 2.3 Biểu diễn dữ liệu chuỗi ở mức ký tự (Char-level Representation)

**Nội dung:**
- So sánh char-level vs word-level/token-level cho input mô hình học sâu trên văn bản: char-level không cần từ điển từ vựng khổng lồ, bắt được các mẫu tấn công dạng ký tự đặc biệt (`'`, `--`, `<script>`) tốt hơn, bền hơn trước biến thể/obfuscation ở mức từ.
- Quy trình mã hóa: xây từ điển ký tự → Char-level Indexing (ánh xạ ký tự → số nguyên, pad/truncate về độ dài cố định) → Embedding layer.

**Nguồn/minh chứng:**
- Toàn bộ quy trình + số liệu thật (68 ký tự, MAX_LEN=216, phân bố độ dài): [docs/logs/week2/sv1.md](../logs/week2/sv1.md), [docs/logs/week2/sv2.md](../logs/week2/sv2.md).
- Có thể trích dẫn Zhang, X., Zhao, J., & LeCun, Y. (2015). *Character-level Convolutional Networks for Text Classification* làm nền tảng char-CNN (cần kiểm chứng nguồn trước khi trích, theo đúng nguyên tắc "không lấy từ tóm tắt AI chưa kiểm chứng" mà nhóm đã thống nhất).

### 2.4 Mạng nơ-ron tích chập 1 chiều (1D-CNN) và kiến trúc Autoencoder

**Nội dung:**
- Nguyên lý Conv1D trên dữ liệu chuỗi (kernel trượt qua trục thời gian/ký tự, chia sẻ trọng số, bất biến vị trí cục bộ).
- Kiến trúc Autoencoder: Encoder nén chuỗi thành latent vector `z`, Decoder tái tạo lại chuỗi gốc; huấn luyện tối thiểu hóa Reconstruction Loss (MSE); dùng reconstruction error làm điểm bất thường (anomaly score).
- Mô hình baseline của nhóm: `CNN1DAE` - Embedding(68→16) → Conv1d(16→32→64, kernel=4, stride=2) → ConvTranspose1d ngược lại → MSE giữa reconstruction và one-hot ký tự gốc.
  *(Lưu ý khi viết: đây là baseline Tuần 3. Mô hình đề xuất hiện tại đã lớn hơn nhiều — embedding 32, 3 nhánh 256 kênh, kernels (3,9,17), ~879.000 tham số, dùng Cross-Entropy thay MSE. Phải mô tả đúng cấu hình cuối cùng ở Chương 3.)*

**Nguồn/minh chứng:**
- Kiến trúc + siêu tham số khởi điểm thật (embedding_dim=16, channels=(32,64), kernel=4, lr=1e-3, seed=523): [docs/logs/week3/sv1.md](../logs/week3/sv1.md) mục 2, mã nguồn [src/python/week3/baseline_ae.py](../../src/python/week3/baseline_ae.py).

### 2.5 Cơ chế Gate / Attention trong mạng nơ-ron (nền tảng cho LFG - Chương 3)

**Nội dung:**
- Transform Gate của Highway Networks: `T(x) = σ(W_T x + b_T)`, cho phép mạng học "mở/đóng" luồng thông tin qua từng chiều đặc trưng.
- Excitation step của Squeeze-and-Excitation Networks: gate qua sigmoid rồi nhân Hadamard vào feature map.
- Vấn đề over-generalization của Autoencoder (MemAE - Gong et al., 2019) mà cơ chế Gate hướng tới giải quyết.
- **Lưu ý quan trọng khi viết:** đây là *cơ sở lý thuyết nền* cho LFG (Latent Feature Gate) sẽ trình bày chi tiết công thức + lý do áp dụng ở Chương 3, Chương 2 chỉ nêu nguyên lý gốc, không lặp lại công thức LFG cụ thể.

**Nguồn/minh chứng:** [LFG_CompositeLoss_TechNote.md](../../../LFG_CompositeLoss_TechNote.md) mục 1.4 - đã đối chiếu trực tiếp DOI/CVF, bắt buộc trích dẫn 3 nguồn (Srivastava et al. 2015; Hu et al. 2018; Gong et al. 2019) khi viết.

### 2.6 Kỹ thuật cân bằng đa mục tiêu trong Loss (nền tảng cho Composite Loss - Chương 3)

**Nội dung:**
- Vấn đề: khi Loss tổng gồm nhiều thành phần (Reconstruction, Consistency, Sparsity), trọng số cố định giữa các thành phần có thể không tối ưu qua các giai đoạn huấn luyện.
- Nguyên lý GradNorm (Chen et al., 2018): cân bằng động dựa trên Frobenius norm của gradient từng thành phần loss, dùng EMA để làm mượt.

**Nguồn/minh chứng:** [LFG_CompositeLoss_TechNote.md](../../../LFG_CompositeLoss_TechNote.md) mục 2.2, 2.4 (đối chiếu PMLR trực tiếp).

### 2.7 Kỹ thuật huấn luyện ổn định: Early Stopping & Checkpointing

**Nội dung:**
- Vấn đề overfitting khi huấn luyện quá nhiều epoch trên tập Train: Train Loss tiếp tục giảm nhưng khả năng tổng quát hóa (đo qua Val Loss) không cải thiện hoặc xấu đi.
- Nguyên lý Early Stopping: theo dõi một độ đo trên tập Validation (ở đây là Val Loss - MSE reconstruction trên phần Benign của tập Validation, khớp đúng mục tiêu huấn luyện one-class); dừng huấn luyện khi độ đo không cải thiện sau `patience` epoch liên tiếp.
- Model Checkpointing: lưu lại trọng số mô hình tại thời điểm Val Loss tốt nhất (`best_model.pth`), đảm bảo mô hình dùng để đánh giá/suy luận không phải là mô hình ở epoch cuối cùng (có thể đã overfit) mà là mô hình tổng quát hóa tốt nhất quan sát được.

**Nguồn/minh chứng:** đây chính là phần SV2 lập trình trong tuần 3 - hàm `validate_epoch()` và lớp `EarlyStopping`: [docs/logs/week3/sv2.md](../logs/week3/sv2.md), mã nguồn [src/python/week3/baseline_ae.py](../../src/python/week3/baseline_ae.py).

### 2.8 Ngưỡng phát hiện bất thường dựa trên Reconstruction Error

**Nội dung:**
- Công thức `T* = μ_e + k·σ_e` với `μ_e, σ_e` là trung bình/độ lệch chuẩn reconstruction error đo trên tập Validation (phần Benign); `k` là siêu tham số điều chỉnh trade-off False Positive/False Negative.
- Mẫu có `e > T*` được phân loại là bất thường.

**Nguồn/minh chứng:** [LFG_CompositeLoss_TechNote.md](../../../LFG_CompositeLoss_TechNote.md) mục 3. *(Lưu ý: baseline tuần 3 hiện đang dùng percentile thủ công trên tập Validation trộn cả Attack để chọn threshold tạm thời - xem [docs/logs/week3/sv1.md](../logs/week3/sv1.md) mục 3 - sẽ thay bằng công thức μ+kσ chuẩn hóa chính thức ở Tuần 8 khi làm module `metrics.py`/`eval.py`.)*

### 2.9 Độ đo đánh giá mô hình phát hiện bất thường

**Nội dung:** định nghĩa và ý nghĩa của Accuracy, Precision, Recall, F1-score, F2-score (nhấn Recall hơn Precision - phù hợp bài toán an ninh nơi bỏ sót tấn công nguy hiểm hơn báo động giả), AUROC, AUPRC - và vì sao AUPRC phù hợp hơn AUROC khi dữ liệu mất cân bằng.

**Nguồn/minh chứng:** kế hoạch triển khai module đánh giá ở Tuần 8 (`metrics.py`, `eval.py`) trong `KẾ_HOẠCH-ĐỒ_ÁN_v7.xlsx`.

### 2.10 Công trình liên quan (Related Work)

**Nội dung:** tổng hợp 3-5 công trình cùng hướng (Autoencoder cho Web IDS, Char-CNN cho phát hiện SQLi/XSS, ứng dụng Gate/Attention trong anomaly detection) - **cần bổ sung khi viết đầy đủ**, tránh dùng tóm tắt AI chưa kiểm chứng nguồn gốc (theo đúng nguyên tắc đã thống nhất trong TechNote).

**Nguồn/minh chứng:** *(để trống, bổ sung ở Tuần 15 khi tra cứu thêm tài liệu)*.
