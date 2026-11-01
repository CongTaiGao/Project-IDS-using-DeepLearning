---
## *Tuần 13 (26/10 - 01/11/2026): demo.py, rà bản báo cáo giữa kỳ đã gộp, tài liệu mới về nhãn SR-BH*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 26/10 - 01/11/2026, nội dung là **Tuần 13 của nhóm**, tương ứng dòng **Tuần 14** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9).*

Mã nguồn: bản nháp `demo.py` trên nhánh `test`, thư mục `src/snapshots/week13/sv2/`

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 14), phần SV2:** *"Lập trình script suy luận nhanh CLI/Jupyter Notebook (demo.py) load checkpoint best_model.pth để test trực tiếp chuỗi URL ngẫu nhiên trên Terminal. Sản phẩm: Script demo.py, File README.md hướng dẫn chạy code."* SV1 refactor mã nguồn và đóng gói GitHub.

**Thực tế:** `demo.py` và README đã xong ở dạng bản nháp, kiểm tra tái lập trên toàn bộ tập Test của split 1 (mục 1). Ngoài ra SV2 rà bản báo cáo giữa kỳ mà SV1 đã gộp (mục 2), đọc một bài mới về lỗi nhãn của SR-BH (mục 3) và xem hướng thử nghiệm SV1 gửi (mục 4).

---

### 1. `demo.py`: chấm nhanh một request bằng MSLG-CAE

File: `src/snapshots/week13/sv2/demo.py`, hướng dẫn chạy và kết quả chi tiết ở `README.md` cùng thư mục (nhánh `test`).

- **Nạp mô hình:** checkpoint MSLG-CAE cấu hình C3 của split 1 (`ab_C3_L_con_split_986923_seed_986923.pth`). Điểm thô MSLG-CAE trong bảng RQ1 chính thức (GK_02) trùng tuyệt đối điểm thô của checkpoint này (log tuần 12, mục 2.2), nên đây chính là mô hình trong báo cáo. Từ điển và độ dài 216 lấy từ checkpoint.
- **Ngưỡng:** T\* = 0,056552, chọn trên Validation của split 1 (F1 lớn nhất với FPR ≤ 10%), đọc từ `five_seed_results.csv`.
- **Chấm điểm:** chép nguyên văn mạng và hàm `ce_scores` từ notebook. Tiền xử lý giống `prep_web`. Nếu chỉ gõ đường dẫn, script tự thêm `GET … HTTP/1.1`.
- **Giải thích:** tô màu từng ký tự theo lỗi tái tạo (nền vàng khi lỗi ≥ 0,5, nền đỏ khi ≥ 2) và liệt kê các ký tự có lỗi cao nhất. Ý tưởng tô màu tương tự heatmap của bài X-WAD (mục 3).
- **Chế độ chạy:** một request truyền qua tham số, hỏi đáp gõ từng dòng, đọc từ file, hoặc `--mau` với 7 ví dụ thật lấy từ Test.

**Kiểm tra tái lập** (chạy lại 52.512 request Test của split 1, dựng bằng chính `prep_web` và `split_web` của notebook):

| Hạng mục | Kết quả |
| :--- | :--- |
| Từ điển, ID mẫu Test | khớp tuyệt đối |
| Tiền xử lý của demo áp lên 164.555 chuỗi đã làm sạch (Train, Val, Test) | 0 chuỗi bị đổi |
| Điểm demo so với điểm thô GK_02 | lệch tuyệt đối lớn nhất 0,0013, trung bình 0,0001 |
| Request đổi phía so với ngưỡng | 2 / 52.512 |
| Recall / FPR Test tại T\* | 0,956325 / 0,101222 (bảng chính thức: 0,956375 / 0,101222) |

Phần lệch nhỏ nhiều khả năng do lượt chính thức chạy trên GPU còn demo chạy trên CPU. Đây là giả thuyết, chưa kiểm chứng.

Lần kiểm tra đầu tiên phát hiện một lỗi: demo đã tự thêm `GET` vào 523 request dùng phương thức lạ (`copy`, `lock`, `track`…). Lỗi đã sửa: giờ demo coi từ đầu tiên toàn chữ cái là phương thức.

**Hai quan sát từ ví dụ thật:**
- Request SQL Injection bị bỏ sót `…/wp-includes/js%27/shortcode.min.js?ver=4.9.5` chỉ khác request bình thường đúng một ký tự mã hoá `%27`, nên điểm chỉ bằng 0,65 lần ngưỡng. Đây là khuôn mẫu bỏ sót đã ghi ở mục 4.4.3 của báo cáo.
- Request **nhãn Normal** `/blog%7c%7ccat+%2fetc%2fpasswd/…` vượt ngưỡng 1,48 lần, nhưng các ký tự có lỗi cao nhất **không** nằm ở payload. Mô hình đã học payload này như dữ liệu bình thường, đúng hiện tượng nhãn ở mục 4.4.4.

**Giới hạn:** mô hình chỉ học request của một máy chủ WordPress. Một URL bình thường nhưng tự gõ (`/blog/index.php/2020/04/04/hello-world/`) cũng có điểm 9,8 lần ngưỡng. Demo minh hoạ mô hình, không phải bộ lọc dùng chung cho website khác.

---

### 2. Rà bản báo cáo giữa kỳ đã gộp (SV1, commit `8f5fd73`, 27/10)

SV1 đã gộp `Baocao_SV2_bo_sung.docx` vào `docs/report/Baocao.docx` (77 trang). SV2 so tự động hai file theo từng đoạn:

- Toàn bộ nội dung SV2 bổ sung còn nguyên: 4.2.3, 4.4, 4.5, 5.3, các dòng Deep SVDD/MemAE, hiệu chỉnh Holm.
- SV1 thêm **mục 4.6 t-SNE** (Hình 4.7, 4.8): hai lớp còn xen lẫn ở cả ba cấu hình; hình chỉ dùng để quan sát định tính.
- SV1 đổi tên cấu hình cắt bỏ ("MS-CAE + cổng", "MSLG-CAE + L_con + L_sparse") và viết lại Tóm tắt, Abstract, có nêu p = 0,086 sau Holm.
- **Còn treo:** mục 3.6.3 (đo độ trễ "có lượt khởi động, trung vị") vẫn mâu thuẫn với 4.4.5 (chấm theo lô 256); mục 3.5.1 chưa xác nhận tham số chấm điểm được chọn trên Validation.

Từ nay `Baocao.docx` là bản chung. `Baocao_SV2_bo_sung.docx` không cập nhật thêm.

---

### 3. Tài liệu mới: X-WAD (Bitussi & Doriguzzi-Corin, arXiv 2608.27172, 27/08/2026)

Bài dùng mô hình ngôn ngữ (ModernBERT, SmolLM2) học trên request bình thường của SR-BH 2020. Điểm bất thường là cross-entropy trung bình theo token, kèm heatmap giải thích. Phát hiện chính của bài: các payload như `%7C%7Ccat+%2Fetc%2Fpasswd` có điểm gần 0, vì xuất hiện nhiều trong lớp Normal. Tác giả ước tính khoảng **13,8% dữ liệu bị gán nhãn sai**. Sau khi gán lại nhãn, F1 tăng từ 86–91% lên 98–99%.

- **Giá trị cho đề tài:** nguồn độc lập xác nhận phát hiện của nhóm ở mục 4.4.4 (12,0% request Normal trong CSV gốc có payload, 50,3% sau khử trùng). Có thể trích dẫn ở 4.4.4 và 5.2.
- **Cần thận trọng:** đây là preprint, chưa phản biện. Bài dùng thêm header và body, đưa toàn bộ mẫu tấn công vào Test, không nêu khử trùng, nên không so số trực tiếp được. Mẫu số của con số 13,8% không rõ. Các chuỗi dùng để gán lại nhãn lấy từ FN trên tập Test, nên kết quả sau khi sửa có thể lạc quan.
- Code (`mattebit/x-wad`, Apache-2.0) có hàm `fix_srbh` với hơn 150 chuỗi tấn công. Danh sách này có thể dùng làm tiêu chí thứ hai để đối chiếu bộ regex của nhóm. Việc đối chiếu chưa làm.

---

### 4. Hướng thử nghiệm SV1 gửi: C3 + PCA–RealNVP + dấu hiệu cấu trúc

SV1 ghép điểm C3 với điểm mật độ RealNVP (trên tần suất 2–3 gram sau PCA) và khoảng 8 dấu hiệu cấu trúc HTTP tự thiết kế. Theo SV1 báo, F1 Test đạt khoảng 0,991 tại ngưỡng FPR 3,5% trên Validation. Code ở nhánh `test` (`src/snapshots/week12/sv1/realnvp_tail.py`).

Chính SV1 đã ghi các lưu ý sau: kết quả nằm ngoài đề tài đã chốt; số nhánh và đặc trưng được chọn sau khi xem nhãn Validation; quy tắc ngưỡng khác bảng chính (3,5% so với F1 lớn nhất ở FPR ≤ 10%).

Nhận xét của SV2:
- Phần lớn mức tăng (C3 đơn 0,905, thêm PCA được 0,975, thêm dấu hiệu cấu trúc được 0,989) đến từ đặc trưng tự thiết kế.
- Cần kiểm tra cách hệ thống ghép xử lý nhóm Normal có payload, vì các dấu hiệu `..` và dấu câu mã hoá chính là đặc điểm của nhóm này.
- SV2 chưa kiểm chứng con số nào vì chưa có điểm thô.
- Thống nhất: chỉ để tham khảo, có thể nêu trong mục Hướng phát triển.

---

### 5. Việc tuần tới

- Theo kế hoạch (dòng Tuần 15): rà và hoàn thiện Chương 2 cùng phần Composite Loss ở Chương 3 trên `Baocao.docx`.
- Chuyển `demo.py` sang `main` sau khi SV1 refactor xong cấu trúc thư mục.
- Thêm trích dẫn X-WAD vào 4.4.4 và 5.2. Nếu kịp, đối chiếu danh sách chuỗi của X-WAD với bộ regex của nhóm.
- Related work và phương pháp đối chứng gần đây: tìm repo của UTCDetector (IEEE TNSM 2025) và ARCADE (IEEE TNSM 2023), xem Deep Isolation Forest (IEEE TKDE 2023).
- Chờ SV1: thống nhất 3.6.3 với 4.4.5, xác nhận 3.5.1, gửi điểm thô của hướng ghép.
