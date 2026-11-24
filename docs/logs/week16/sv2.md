---
## *Tuần 16 (16/11 - 22/11/2026): hoàn thiện báo cáo cho bản final, phát hiện trọng số thích nghi bão hòa, chuyển demo vào src/python*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 16/11 - 22/11/2026, nội dung là **Tuần 16 của nhóm**, tương ứng dòng **Tuần 17** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9).*

Sản phẩm: `docs/report/Baocao.docx` (commit `998b99b`, `cee9306` và bản final), `src/python/demo.py`, `src/python/week16/`

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 17), phần SV2:** *"Chỉnh sửa các đoạn phân tích thực nghiệm và làm rõ các bảng biểu theo phản hồi của GVHD."* SV1 chỉnh nội dung mô hình và phương pháp luận.

**Thực tế:** GVHD yêu cầu nhóm hoàn thiện toàn bộ báo cáo rồi gửi một lần, nên tuần này chưa có phản hồi trên bản thảo. SV2 chỉnh báo cáo theo các góp ý trước đó của GVHD (mail 15/10: Related work ba mục) và theo các điểm chưa khớp đã rà ở tuần 15, phối hợp với SV1 qua hai lượt commit.

---

### 1. Chương 2 và Composite Loss (commit `998b99b`, 17/11)

- **2.7.2** viết lại theo ba hướng (phát hiện bất thường trên yêu cầu web; đa tỉ lệ và điều tiết thông tin; nhất quán và cân bằng mất mát), thêm 14 tài liệu [26]–[39], đều đã qua phản biện (kiểm chứng ở log tuần 15, mục 2).
- **2.7.3** viết lại thành ba khoảng trống, mỗi khoảng trống gắn với một RQ.
- **Bỏ lặp giữa Chương 2 và Chương 3:** 2.2.2, 2.2.3, 2.3.1, 2.4.1–2.4.4 chỉ giữ nguyên lý và trỏ sang Chương 3; cấu hình cụ thể để ở Chương 3.
- **3.4.2–3.4.4 (Composite Loss):** ghi hệ số λ của từng cấu hình cắt bỏ và việc λ được lưu theo từng bước.

---

### 2. Trọng số thích nghi bị bão hòa ngay từ bước đầu (17/11)

Code mới lưu lịch sử từng bước (`traces`) trong checkpoint. SV2 đọc ba checkpoint `ab_C4_Adaptive` của lượt week14 (`models/week14/SHARED_SPLITS_20261108_174729_560657/ablation/`).

Script: [lambda_thich_nghi.py](../../../src/python/week16/lambda_thich_nghi.py) · kết quả: [lambda_thich_nghi.json](../../../src/python/week16/ket_qua/lambda_thich_nghi.json)

| Lần chia | Số bước λ = 1,0 | Trung vị G_rec/G_con | Nhỏ nhất G_rec/G_con |
| :--- | :--- | :--- | :--- |
| 217872 | 6.990 / 6.990 | 9,5341 | 1,7005 |
| 553058 | 6.990 / 6.990 | 10,1385 | 1,8319 |
| 986923 | 6.990 / 6.990 | 10,3456 | 1,8739 |

- Tỷ số chưa bước nào nhỏ hơn 1, trong khi trần của λ là 1,0 (cấu hình `lambda_max`), nên ngay bước đầu λ đã chạm trần và giữ nguyên.
- **Ý nghĩa:** biến thể thích nghi thực chất là λ_con cố định bằng 1,0, gấp 10 lần cấu hình chính (0,1). Bảng 4.8 so trọng số nhất quán 1,0 với 0,1, chưa đánh giá được lợi ích của điều chỉnh động.
- SV1 đã đưa phát hiện này vào 4.3.3, 5.1, 5.2 (commit `17ab926`, 18/11). SV2 đối chiếu lại số trong báo cáo (20.970 bước, trung vị 9,53–10,35): khớp.

---

### 3. Rà ba commit của SV1 ngày 18/11 (`17ab926`, `bfa69ff`, `5cbd7bd`)

So `Baocao.docx` từng đoạn với bản `998b99b`:
- Phần SV2 viết (2.2–2.4, 2.7.2, 2.7.3, 3.4.2, 3.4.4) giữ nguyên; 3.4.3 được SV1 viết lại để ghi rõ hệ số chọn qua đối chiếu thăm dò trên tập xác thực của một lần chia.
- Đã giải quyết: RQ1 thêm các phương pháp học sâu một lớp; mâu thuẫn độ trễ giữa 3.6.3 và 4.4.5 (thêm Bảng 4.16 đo ở lô 1 và lô 256); 4.4.4 gắn với RQ1; nhánh tinh chỉnh chuyển sang 4.4.6; thêm 4.7 Thảo luận; thống nhất thuật ngữ (Recall, SR-BH 2020, cắt bỏ).
- `papers.md`: [11] đổi sang OpenReview, thêm [26]–[39]; 14 link khớp bản Word.
- Còn lại: Bảng 4.16 chưa có file kết quả đo trên repo (đã nhắn SV1).

---

### 4. Sửa sau khi rà (commit `cee9306`, 18/11)

- **4.1.3:** thêm căn cứ chọn giới hạn 30 vòng, lấy từ lượt thăm dò 50 vòng ([so_30_50_epoch.json](../../../src/python/week12/ket_qua/so_30_50_epoch.json)). Trên tập xác thực (5 lần chia), mất mát vẫn giảm tới vòng 42–50 nhưng AUROC đạt đỉnh ở vòng 26–33; trạng thái giữ theo mất mát có AUROC xác thực thấp hơn trung bình 0,0090. Trên tập kiểm thử (3 lần chia), AUROC 0,9787 → 0,9714, Recall 0,9492 → 0,9293, giảm ở cả 3 lần chia, p ≈ 0,18. Ý "Thứ tư" ở 5.3 trỏ về 4.1.3.
- **4.4.1:** câu "hai giả thuyết đặt ra trong kế hoạch" đổi thành "hai giả thuyết thuộc RQ2".
- **Bảng 4.17:** Recall 0,8841 và 0,8896 đổi thành 0,8840 và 0,8895 cho khớp Bảng 4.8.
- **README:** thêm dòng tên đề tài chính thức trên elit dưới tiêu đề.

---

### 5. Hoàn thiện cho bản final (20/11)

- **4.7 Thảo luận** thêm ba đoạn:
  - LSTM-AE nhận ký tự thật ở vị trí trước (mục 3.6.1), có thể góp phần vào Recall cao hơn (ghi rõ là chưa kiểm chứng); hai mô hình bỏ sót khác nhau (1.362/2.053, mục 4.4.3), đặt cạnh [30].
  - Biến thể thích nghi thấp hơn vì λ bão hòa (mục 2 ở trên), chưa phải bằng chứng chống lại cân bằng theo đạo hàm; đặt cạnh GradNorm [12] và Kendall [39].
  - Giới hạn của các đối chiếu: một bộ dữ liệu, nhãn lớp thường (mục 4.4.4).
- **5.1:** thêm đoạn nêu bốn đóng góp chính.
- **Tên mục Chương 4:** 4.2 (RQ1), 4.3 (RQ2), 4.5 và 4.6 (RQ3); chờ SV1 đồng ý.
- **Thuật ngữ:** 3.4.5, 3.7.1 "loại bỏ thành phần" thành "cắt bỏ"; 3.1 bỏ "trong mã nguồn".
- **Mục lục:** mục lục của báo cáo là bản gõ tay, chỉ số trang là trường PAGEREF. Đổi tên mục phải sửa tay dòng mục lục. Khi Word chạy ngầm cập nhật trường, mọi số trang thành 1; SV2 ghi số trang lấy từ vị trí bookmark, rồi đối chiếu với bản PDF: 94/94 dòng mục và 30/30 dòng bảng, hình khớp. Báo cáo 83 trang.

---

### 6. Chuyển demo vào src/python

`src/python/demo.py` thay bản nháp tuần 13 (`src/snapshots/week13/sv2/demo.py`, nhánh `test`): không còn chép code từ notebook, dùng chung `models.build_conv_ae`, `losses.char_ce_tokens`, `data.encode_char_level`, `scoring.ce_scores`. Hướng dẫn chạy ở `src/python/README.md`, mục 6.

**Kiểm tra tái lập** trên toàn bộ tập kiểm thử của lần chia 1 (seed 986923), tập dựng lại bằng `data.prep_web` và `data.split_web`:

Script: [kiem_tra_demo.py](../../../src/python/week16/kiem_tra_demo.py) · kết quả: [kiem_tra_demo.json](../../../src/python/week16/ket_qua/kiem_tra_demo.json)

| Chỉ tiêu | Kết quả |
| :--- | :--- |
| Từ điển, chỉ số mẫu Test | khớp checkpoint và file điểm thô GK_02 |
| Chuỗi bị `chuan_hoa` đổi | 0 / 164.555 |
| Lệch điểm so với điểm thô GK_02 | tối đa 1,33 × 10⁻³, trung bình 1,03 × 10⁻⁴ (CPU so với GPU) |
| Mẫu đổi phía ngưỡng | 2 / 52.512 |
| Recall, FPR tại T* = 0,056552 | 0,956325 và 0,101222 (GK_02: 0,956375 và 0,101222) |

Kết quả trùng lần kiểm tra bản nháp tuần 13.

---

### 7. Lỗi import trong main.py

Chạy `python src/python/main.py` theo README báo `ModuleNotFoundError: No module named 'package'`: `main.py` và `view_results.py` import `package.*`, nhưng thư mục trên repo là `src/python`. `notebook_v2.ipynb` không bị ảnh hưởng vì không import các file này. Lỗi thuộc phần mã nguồn của SV1, SV2 chuyển cho SV1 sửa.

---

### 8. SV1 chuyển ký hiệu sang công thức (commit `2dc6111`, `72358f9`, 21/11)

SV1 chuyển các ký hiệu trong bài (L_con, L_sparse, T\*, ℓ_i, G_rec/G_con, giá trị p...) sang dạng Equation, kể cả trong danh mục hình, bảng, và xuất lại `Baocao.pdf`. Bản này làm trên `cee9306`, song song với phần SV2 sửa ngày 20/11 trên cùng tệp Word, nên hai bản phải gộp tay; vì vậy bản final chưa gửi GVHD trong tuần như dự kiến (hạn nội bộ 22/11). Việc gộp và rà bản của SV1 ghi ở log tuần 17.

---

### 9. Việc tuần tới

- Gộp phần sửa ngày 20/11 vào bản `72358f9` của SV1, xuất PDF bằng Microsoft Word và gửi GVHD bản final, nhận góp ý.
- Theo kế hoạch dòng Tuần 18, phần SV2: chuẩn hóa định dạng quyển theo quy định của Khoa. Hiện chú thích bảng, hình là chữ gõ tay, chưa đánh số tự động (trong file chỉ có trường PAGEREF), và mục lục cũng gõ tay; cần chuyển sang chú thích và mục lục tự động.
- SV1: chạy Turnitin, sửa import `main.py`, push file kết quả đo độ trễ của Bảng 4.16.
