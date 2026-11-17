---
## *Tuần 15 (09/11 - 15/11/2026): kiểm tra bản tách mã nguồn, bản nháp Related work, rà mạch lập luận*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 09/11 - 15/11/2026, nội dung là **Tuần 15 của nhóm**, tương ứng dòng **Tuần 16** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9).*

Sản phẩm: bản nháp `docs/report/ban_nhap_muc_2.7.2.md`

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 16), phần SV2:** *"Đưa biểu đồ RQ3 (t-SNE, KDE Plot), Attack Breakdown, Latency vào Chương 4 và viết Chương 5."* SV1 đưa bảng RQ1, RQ2, kiểm định và đồ thị loss vào Chương 4.

**Thực tế:**
- Các nội dung theo kế hoạch đã có trong `Baocao.docx` từ bản giữa kỳ: 4.4.3 (theo loại tấn công), 4.4.5 (chi phí, độ trễ), 4.5 (KDE), 4.6 (t-SNE, SV1 làm tuần 10) và Chương 5. Việc rà lại chuyển sang tuần 16, cùng phần Chương 2 và Composite Loss còn nợ từ tuần 14.
- Tuần này SV2 làm ba việc: kiểm tra bản tách mã nguồn của SV1 (mục 1), soạn bản nháp Related work (mục 2) và rà mạch lập luận giữa các chương (mục 3).

---

### 1. Kiểm tra bản tách mã nguồn của SV1

SV1 tách notebook thành `src/notebook_v2.ipynb` và các module trong `src/python/`, rồi chạy lại toàn bộ ngày 08/11 (commit `dd8b4d3`…`6eeb174`, 09–10/11). SV2 so bảng tổng hợp in trong `notebook_v2` với `five_seed_results.csv` của GK_02, tức lượt đang dùng trong báo cáo:

| Mô hình | Recall Test | F1 Test | So với GK_02 |
| :--- | :--- | :--- | :--- |
| MSLG-CAE | 0,948312 ± 0,009090 | 0,957630 ± 0,004720 | khớp |
| CNN-AE | 0,879173 ± 0,006980 | 0,919723 ± 0,004140 | khớp |
| LSTM-AE | 0,957930 ± 0,006967 | 0,962373 ± 0,003001 | khớp |
| Isolation Forest | 0,947025 ± 0,001719 | 0,957042 ± 0,001505 | khớp |
| One-Class SVM | 0,935982 ± 0,002206 | 0,951170 ± 0,000700 | khớp |
| LOF | 0,908521 ± 0,004770 | 0,936513 ± 0,002125 | khớp |

- **Lần chia đầu, MSLG-CAE:** T\* 0,056552, Recall 0,956375, FPR 0,101222, trùng bảng chính thức.
- **Kết luận:** việc tách mã nguồn không làm đổi kết quả, nên số liệu trong báo cáo không cần sửa.
- **Ghi chú:** lần so đầu (10/11), bản in của notebook bị cắt mất dòng LOF. Dòng LOF được kiểm tra bổ sung ngày 17/11 và cũng khớp (AUROC 0,940251, FPR 0,098621).

---

### 2. Bản nháp Related work (mục 2.7.2, 2.7.3)

**Căn cứ:** mail GVHD ngày 15/10 yêu cầu Related work có 3 mục, mỗi mục ít nhất 5–7 bài. Lúc đó mục 2.7.2 mới có 4 bài ([4], [5], [20], [23]) và viết kiểu tóm tắt từng bài.

**Bản nháp** (`docs/report/ban_nhap_muc_2.7.2.md`) chia thành 3 hướng. Mỗi hướng nêu điểm chung, điểm khác và phần còn bỏ ngỏ. Mục 2.7.3 nối các phần bỏ ngỏ với RQ1, RQ2, RQ3.

| Hướng | Số bài | Bài mới |
| :--- | :--- | :--- |
| Phát hiện bất thường trên yêu cầu web | 9 | 5 (Kruegel 2003, Mac 2018, Vartouni 2018, Truong 2019, Babaey 2025) |
| Đa tỉ lệ và điều tiết thông tin | 9 | 4 (Kim 2014, Zhang 2015, Dauphin 2017, Park 2020) |
| Nhất quán và cân bằng mất mát | 8 | 5 (Sajjadi 2016, Tarvainen 2017, Sohn 2020, Chen 2020, Kendall 2018) |

**Kiểm chứng:**
- Nơi đăng: bài có DOI đối chiếu trên Crossref, bài không có DOI đối chiếu trên proceedings.neurips.cc (trang danh sách theo năm) và proceedings.mlr.press.
- Nội dung: viết theo tóm tắt lấy từ OpenAlex hoặc trang PMLR.
- Kim 2014: ý "nhiều độ rộng bộ lọc" không có trong tóm tắt. Ngày 17/11 đã đối chiếu trên bản PDF ở ACL Anthology (https://aclanthology.org/D14-1181/). Mục 2 của bài viết *"multiple filters (with varying window sizes)"*, mục 3.1 ghi cửa sổ 3, 4, 5.

**Đã loại:**
- Preprint: eXpose 2017, HTTP2vec 2021, WAMM 2025, bản TechRxiv 2024, X-WAD 2026.
- Rifai 2011 (Contractive AE): trang icml.cc báo lỗi kết nối, không kiểm chứng được nơi đăng chính thức.
- E-WebGuard 2025: bản trả phí, không đọc được tóm tắt.

---

### 3. Rà mạch lập luận giữa các chương

SV2 rà báo cáo theo chuỗi: vấn đề, cơ sở lý thuyết, phương pháp, bằng chứng, kết luận. Các điểm chưa khớp:

| Điểm | Thuộc phần |
| :--- | :--- |
| 2.7.3 mô tả đề tài làm gì, chưa nêu nghiên cứu trước còn thiếu gì | SV2, đã xử lý trong bản nháp |
| 2.4.3, 2.4.4 trùng nội dung với 3.4.3, 3.4.4 | SV2 (Composite Loss) |
| RQ1 chưa nhắc các phương pháp học một lớp dù 4.2.3 có so sánh | SV1 (Chương 1) |
| 4.4.4 (nhãn lớp thường) chưa gắn với RQ nào | chung |
| Nhánh tinh chỉnh được trình bày trong phần kết luận RQ2 (5.1) dù đề tài chính thức không có tinh chỉnh | chung |
| Chương 4 chưa có phần thảo luận đối chiếu kết quả với nghiên cứu liên quan | chung |

---

### 4. Đính chính

Log và báo cáo tuần 13, 14 ghi 50,3% mẫu thường sau khử trùng có chuỗi tấn công. Số đúng theo mục 4.4.4 của báo cáo chung là **50,2%** (42.718/85.091 = 0,50203).

---

### 5. Việc tuần tới

- Chép bản nháp 2.7.2, 2.7.3 vào `Baocao.docx`, bỏ phần lặp giữa Chương 2 và Chương 3, hoàn thiện Composite Loss (3.4).
- Rà phần RQ3 (4.5, 4.6), 4.4.3, 4.4.5 và Chương 5 cho bản final. Theo ý GVHD, nhóm hoàn thiện toàn bộ báo cáo rồi gửi thầy xem một lần.
- Thống nhất với SV1 các điểm ở mục 3, mâu thuẫn về độ trễ giữa 3.6.3 và 4.4.5, mục 3.5.1, và hạn gửi bản final.
- Chuyển `demo.py` vào `src/python` trên `main` (SV1 đã tách mã nguồn xong).
