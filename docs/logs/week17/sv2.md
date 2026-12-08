---
## *Tuần 17 (23/11 - 29/11/2026): gộp bản báo cáo, định dạng theo QĐ 2284/2020, kiểm chứng lại toàn bộ số liệu, nội dung đề tài trên elit*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 23/11 - 29/11/2026, nội dung là **Tuần 17 của nhóm**, tương ứng dòng **Tuần 18** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9).*

Sản phẩm: `docs/report/Baocao.docx` / `.pdf` (commit `ac84b9e`, `0ce5818`, `98b5755`), `src/python/week17/` (script kiểm chứng số liệu)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 18), phần SV2:** *"Chuẩn hóa định dạng quyển báo cáo theo quy định của Khoa (Margin, Font, Spacing, Đánh số Bảng/Hình tự động)."* SV1 chạy kiểm tra Turnitin.

**Thực tế:** phần định dạng đã làm theo quy định QĐ 2284/2020 (mục 2), trừ việc chuyển chú thích bảng, hình sang đánh số tự động. Ngoài kế hoạch có ba việc phát sinh: gộp bản báo cáo sau khi SV1 chuyển ký hiệu sang Equation (mục 1); kiểm chứng lại toàn bộ số liệu theo yêu cầu GVHD (mục 4); soạn lại nội dung đề tài trên elit theo góp ý GVHD, hạn 30/11 (mục 6).

---

### 1. Gộp bản báo cáo và xuất lại PDF (24/11)

- **Gộp:** ngày 21/11 SV1 chuyển các ký hiệu trong bài sang Equation (commit `2dc6111`, `72358f9`), song song với phần SV2 sửa ngày 20/11 trên cùng tệp Word. SV2 lấy bản 21/11 làm gốc rồi áp lại các sửa 20/11 bằng script (commit `ac84b9e`): 4.7 thêm ba đoạn thảo luận, 5.1 thêm đoạn bốn đóng góp, ghi RQ vào tên mục 4.2, 4.3, 4.5, 4.6, thống nhất thuật ngữ "cắt bỏ". Ký hiệu trong đoạn mới dùng đúng Equation SV1 đã tạo.
- **Kiểm tra sau gộp:** bản gộp chỉ khác bản 20/11 ở đúng hai chỗ SV1 sửa (tóm tắt, 3.2.1); mục lục 94/94 dòng mục và 30/30 dòng bảng, hình đúng trang.
- **PDF:** bản `Baocao.pdf` SV1 xuất bằng WPS hiển thị đúng nhưng lớp chữ mất khoảng trắng sau nhiều chữ có dấu ("đềtài" 30 lần, "xửlý" 21 lần; đọc được 24.433 từ so với 27.871 từ khi xuất bằng Word). Lớp chữ này là phần Turnitin đọc, nên SV2 xuất lại bằng Microsoft Word (commit `0ce5818`).
- **Đính chính:** khi nhắn SV1, SV2 có ghi "WPS dàn trang khác Word (80 so với 83 trang)". Đo lại: xuất cùng bản bằng Word cũng ra 80 trang; chênh 3 trang là do các đoạn mới ở 4.7 và 5.1. Tin nhắn đã sửa trước khi gửi.

---

### 2. Định dạng theo quy định trình bày QĐ 2284/2020 (25/11)

Đối chiếu báo cáo với "Hướng dẫn trình bày khóa luận, đồ án tốt nghiệp" kèm QĐ 2284/2020:

| Yêu cầu | Trước | Sau (commit `98b5755`) |
| :--- | :--- | :--- |
| Lề trên / dưới / trái / phải | 2,7 / 2,8 / 3,5 / 2 cm | 3,5 / 3 / 3,5 / 2 cm |
| Thụt đầu dòng 1 tab | Chương 4–5 thụt 1,0 cm (99 đoạn) | 206/206 đoạn thân bài 1,27 cm |
| Giãn dòng 1,5 | 2 đoạn 1,25 | 206/206 đoạn 1,5 |
| Cỡ chữ bìa (Mẫu 1, Mẫu 2) | họ tên 15,5; tên đề tài 21; ... | theo mẫu (14 / 24 / 22 / 22 / 14 và 14 / 22 / 20 / 20 / 14) |
| Ngày ký lời cảm ơn, cam đoan | 20/10/2026 | 25/11/2026 |

- Đạt sẵn: khổ A4, Times New Roman 13, số trang giữa đầu trang, tiểu mục tối đa 3 cấp và mỗi nhóm ≥ 2 tiểu mục, tên bảng trên bảng và tên hình dưới hình, 13 phương trình đánh số (2.1)–(3.8) ở lề phải, danh mục chữ viết tắt xếp ABC.
- Lề mới làm hai trang bìa tràn dòng "Thành phố Hồ Chí Minh"; đã bớt 5 dòng trống đệm, mỗi bìa nằm gọn một trang.
- Mục lục là bản gõ tay, chỉ số trang là trường PAGEREF. Word chạy ngầm cập nhật trường thì ra toàn số 1, nên số trang được ghi theo vị trí bookmark; đối chiếu 125/125 dòng mục lục và danh mục với PDF. Báo cáo 88 trang; nội dung Chương 1–5 dài 64 trang (quy định 40–80).
- **Chưa làm:** chú thích bảng, hình và mục lục vẫn gõ tay, chưa đánh số tự động; 10 bảng, hình chưa được nhắc theo số trong bài (Hình 3.1, Bảng 3.1–3.3, 4.3, 4.7, 4.11, 4.12, 4.14, Hình 4.5); quy định yêu cầu trích dẫn kiểu APA (tác giả, năm) và xếp TLTK theo ABC, báo cáo đang dùng [n] (107 chỗ), cần hỏi GVHD.

---

### 3. Rà commit của SV1 ngày 25/11 (`6dd5189`)

- Sửa lỗi import `package.*` trong `main.py`, `view_results.py` (SV2 báo tuần 16).
- `demo.py` dùng checkpoint mặc định `models/default/`; SV2 chạy lại, điểm các ví dụ không đổi (0,018643; 0,974323; T* = 0,056552).
- `Baocao.pdf` xuất bằng Word, 82 trang, lớp chữ đủ khoảng trắng; sơ đồ Chương 3 không còn lấn trang.

---

### 4. Kiểm chứng lại toàn bộ số liệu (26/11)

GVHD yêu cầu xác nhận lại mọi số liệu và lý lẽ trong báo cáo. SV2 viết script đọc trực tiếp các bảng trong `Baocao.docx` (bản `98b5755`) và tính lại từ dữ liệu gốc bằng cài đặt độc lập: đếm lại bước làm sạch từ CSV gốc (không dùng `prep_web`), chọn lại T\*, AUROC theo hạng, t-test ghép cặp, Holm, KDE/OVL; dựng lại mô hình từ checkpoint để đo kích thước và số tham số. Mô hình không huấn luyện lại; mọi chỉ số tính từ điểm thô của các lượt chạy thật.

Script: [kiem_chung_bao_cao.py](../../../src/python/week17/kiem_chung_bao_cao.py) (cùng `doc_bang_bao_cao.py`, `kiem_chung_du_lieu_cau_hinh.py`, `kiem_chung_nhan.py`, `kiem_chung_doi_chung.py`) · kết quả: [kiem_chung_bao_cao.json](../../../src/python/week17/ket_qua/kiem_chung_bao_cao.json)

| Kết quả | Số mục |
| :--- | ---: |
| Khớp | 935 |
| Lệch | 1 |
| Chưa có nguồn chứng minh | 3 |
| **Tổng** | **939** |

- Sai khác giữa CSV chính thức và tính lại từ điểm thô ≤ 10⁻⁶ (8 mô hình × 5 lần chia; 7 cấu hình cắt bỏ × 3 lần chia).
- **Lệch:** mục 4.1.3, Recall trần 50 vòng ghi 0,9293; theo T\* là 0,9292 (số cũ lấy từ script dùng ngưỡng FPR_val = 10%).
- **Chưa có nguồn:** VRAM lô 1 ở Bảng 4.16; các số độ trễ khác khớp output in của `notebook_v2` (cell 46) nhưng chưa có file kết quả.
- **Mô tả không khớp code:**
  - Mục 3.7.2, 4.6 viết t-SNE "chiếu riêng từng cấu hình", nhưng code (`notebook.ipynb`, `notebook_v2.ipynb`, `visualization.py`) chiếu chung ba cấu hình trên cùng trục. Cần SV1 xác nhận cách vẽ Hình 4.7, 4.8.
  - Bảng 4.18 ghi "ngưỡng T\*" nhưng tính theo ngưỡng FPR_val = 10%; tính lại theo T\*: phân vị đổi tối đa khoảng 0,001, p = 0,020 / 0,044 / 0,040; kết luận không đổi.
- Xác nhận thêm: Bảng 4.13, 4.14 lấy từ lượt GK_02 (mô hình chính, 30 vòng); bộ giải mã LSTM-AE nhận ký tự thật ở vị trí trước cả khi chấm điểm (`models.py`).

---

### 5. Kiểm tra Deep Isolation Forest (26/11)

Ứng viên phương pháp đối chứng mới (log tuần 13):
- Bài: Xu, Pang, Wang, Wang, *Deep Isolation Forest for Anomaly Detection*, IEEE TKDE 35(12), 12591–12604, 2023, DOI 10.1109/TKDE.2023.3270293 (đối chiếu Crossref).
- Mã nguồn: repo chính thức `xuhongzuo/deep-iforest` (Apache-2.0); có trong DeepOD (`deepod/models/tabular/dif.py`) và PyOD (`pyod/models/dif.py`).
- Đầu vào dạng véc-tơ (MLP), hợp chạy trên đặc trưng của nhánh học máy. Chưa cài đặt, chưa chạy; chờ ý kiến GVHD.

---

### 6. Góp ý của GVHD (qua SV1) và nội dung đề tài trên elit (29/11)

SV1 báo cáo trực tiếp với GVHD (SV2 vắng). Các ý chính:
- GVHD đã xem bài ICCIES và nộp lên khoa; bản ICCIES chưa cập nhật số liệu mới.
- Sơ đồ kiến trúc chưa rõ luồng đầu vào → đầu ra, nhánh "corrupted view" không rõ thuộc giai đoạn nào, cổng có hai mũi tên khó hiểu. SV2 phác ba hình: luồng phát hiện (luồng chính), giai đoạn huấn luyện trong khung riêng, bên trong cổng (nhánh dữ liệu và nhánh tính hệ số), để SV1 vẽ lại.
- Bảng kết quả: có thể bỏ F2, bỏ ± std vì đã có kiểm định; bỏ đường gạch tách Deep SVDD, MemAE; xếp mô hình theo thời gian hoặc từ yếu đến mạnh.
- GVHD sẽ tìm thêm bộ dữ liệu.
- Hạn nhập nội dung đề tài trên elit: 30/11.

Nội dung đề tài: SV2 soạn bản v2 (thêm bài toán cụ thể, tách huấn luyện và phát hiện, phạm vi dữ liệu mở) → SV1 rút gọn thành v2.2 (bỏ số liệu và mục kết quả) → v2.3 → chốt bản của SV1 (`Nội dung đề tài_mới_v2.3_bỏF2.docx`, bỏ F2, không nêu kết quả để không khẳng định quá mức và chừa hướng mở rộng).

---

### 7. Việc tuần tới

- Theo kế hoạch dòng Tuần 19, phần SV2: rà toàn quyển (chính tả, trích dẫn, đối chiếu số liệu với log code).
- Sửa theo kiểm chứng: 0,9293 → 0,9292; ngưỡng ở Bảng 4.18; mô tả t-SNE (sau khi SV1 xác nhận); bổ sung câu nhắc cho 10 bảng, hình.
- Chốt với SV1: bỏ F2 trong báo cáo và bài ICCIES; kiểu trích dẫn; file kết quả độ trễ của Bảng 4.16; bản Overleaf mới nhất để kiểm số liệu.
- Commit thư mục `src/python/week17/` làm minh chứng đối chiếu số liệu.
