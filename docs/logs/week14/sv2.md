---
## *Tuần 14 (02/11 - 08/11/2026): rà soát tài liệu tham khảo, bỏ trích dẫn X-WAD*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 02/11 - 08/11/2026, nội dung là **Tuần 14 của nhóm**, tương ứng dòng **Tuần 15** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9).*

Sản phẩm: `docs/report/Baocao.docx` (commit `3cacd88`, nhánh `main`, 07/11/2026)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 15), phần SV2:** *"Viết Chương 2 và phần Composite Loss ở Chương 3."* SV1 viết Chương 1 và Chương 3 (mô hình, Latent Gate). Chương 2 đã có bản giữa kỳ trong `Baocao.docx`, nên việc thực tế là rà và hoàn thiện.

**Thực tế:** phần Chương 2 và Composite Loss chưa hoàn thành, chuyển sang tuần 15. Tuần này SV2 rà soát danh mục tài liệu tham khảo (mục 1), xem lại việc trích dẫn X-WAD (mục 2) và trao đổi với SV1 (mục 3).

---

### 1. Rà soát danh mục tài liệu tham khảo

**Nguyên tắc:** chỉ trích bài đã đăng ở tạp chí hoặc hội nghị có phản biện, không trích preprint. Nếu bài có bản hội nghị hoặc tạp chí thì dẫn bản đó, kể cả khi link đang trỏ tới arXiv.

**Cách kiểm tra:** tra nơi đăng của cả 25 tài liệu bằng nguồn chính thức: Crossref API (DOI, trang), proceedings.neurips.cc, proceedings.mlr.press, OpenReview, iclr.cc/archive. dblp chặn truy cập tự động nên không dùng. Trang OpenReview hiện CAPTCHA, nên SV2 tự mở bằng tay và chụp màn hình để xác nhận [11].

| Tài liệu | Trước | Sau |
| :--- | :--- | :--- |
| [8] Srivastava, Greff, Schmidhuber (2015) | *Highway networks*, arXiv:1505.00387 (preprint) | *Training very deep networks*, NeurIPS 28 (2015): bản đã phản biện của cùng nhóm tác giả về mạng highway. Không ghi trang vì BibTeX chính thức để trống trường pages. |
| [6] MemAE (Gong và cộng sự, 2019) | link `arxiv.org/abs/1904.02639` | `doi.org/10.1109/ICCV.2019.00179` (Crossref: ICCV 2019, tr. 1705–1714) |
| [7] GoogLeNet (Szegedy và cộng sự, 2015) | link `arxiv.org/abs/1409.4842` | `doi.org/10.1109/CVPR.2015.7298594` (Crossref: CVPR 2015, tr. 1–9) |
| [11] Temporal ensembling (Laine, Aila, 2017) | link `arxiv.org/abs/1610.02242` | `openreview.net/forum?id=BJ6oOfqge` (ICLR 2017, Accept, Poster) |
| [24] Deep SVDD, [25] NeuTraL AD | tên hội nghị chưa in nghiêng, link chưa bấm được | in nghiêng tên hội nghị, link thành trường HYPERLINK như các mục khác |

- **[17] Adam (ICLR 2015) giữ link arXiv:** danh sách bài được nhận của ICLR 2015 trên iclr.cc dẫn thẳng tới `arxiv.org/abs/1412.6980`, nên đây là bản chính thức của hội nghị.
- **Lỗi phát sinh và đã sửa:** sau khi tách run ở [24], [25], Word mất khoảng trắng ("classification.Proceedings"). Nguyên nhân là các `w:t` có khoảng trắng đầu hoặc cuối nhưng thiếu `xml:space="preserve"`; đã thêm cho 4 run.
- **Kiểm tra sau khi sửa:** Word mở được file, vẫn 77 trang, 153 link. So với bản trước, chỉ các mục tài liệu trên thay đổi. Trong danh mục chỉ còn [17] dùng link arXiv.
- `docs/report/Baocao.pdf` trên repo giờ là bản cũ, cần xuất lại.

---

### 2. Không trích dẫn X-WAD

Log tuần 13 (mục 3 và 5) dự kiến trích X-WAD (Bitussi & Doriguzzi-Corin, arXiv 2608.27172) ở mục 4.4.4 và 5.2. **Quyết định mới:** không đưa vào tài liệu tham khảo, vì bài mới là preprint, chưa qua phản biện. Bài chỉ được giữ trong log như tài liệu đọc thêm. Nếu bài được đăng chính thức thì nhóm sẽ xem lại.

Phát hiện về nhãn ở mục 4.4.4 (12,0% Normal trong CSV gốc có payload, 50,3% sau khử trùng) là số nhóm tự đo, không phụ thuộc bài này. Việc đối chiếu danh sách chuỗi `fix_srbh` của X-WAD với bộ regex của nhóm cũng tạm dừng.

---

### 3. Phối hợp với SV1

- Tin nhắn cho SV1: `Temp/gui_thai_tuan14_01.md`, thay cho `gui_thai_tuan13_01`. Nội dung gồm danh sách thay đổi tài liệu tham khảo, nhờ pull trước khi sửa và xuất lại PDF, bỏ ý trích X-WAD, và hai chỗ còn treo.
- **Còn treo:** mục 3.6.3 và 4.4.5 mô tả hai cách đo độ trễ khác nhau; mục 3.5.1 chưa xác nhận tham số chấm điểm được chọn trên Validation; SV1 chưa gửi điểm thô của hướng ghép C3 + PCA–RealNVP.
- **SV1 tuần này (commit `dd8b4d3`…`6eeb174`, 09–10/11):** tách notebook thành `src/notebook_v2.ipynb` và các module trong `src/python/` (`main.py`, `view_results.py`…), chạy lại toàn bộ mô hình ngày 08/11. Checkpoint mới ở `models/week14/SHARED_SPLITS_20261108_174729_560657`.

---

### 4. Việc tuần tới

- Rà và hoàn thiện Chương 2 cùng phần Composite Loss ở Chương 3 (chuyển từ tuần này). Bổ sung mục 2.7.2 (hiện có 4 bài) bằng bài đã đăng chính thức.
- Chuyển `demo.py` vào `src/python` trên `main` và gộp README. Demo tạm giữ checkpoint tuần 11. Chỉ đổi sang checkpoint tuần 14 sau khi kiểm tra hai checkpoint cho cùng điểm.
- Ghi vào log tuần 15 kết quả so `notebook_v2` với lượt chính thức GK_02, làm ngày 10/11, ngoài khung tuần này. Recall và F1 Test trung bình của 6 mô hình khớp đến 6 chữ số thập phân. Split 1 của MSLG-CAE: T\* 0,056552, Recall 0,956375, FPR 0,101222, trùng bảng chính thức.
- Related work và phương pháp đối chứng gần đây đã đăng chính thức: UTCDetector (IEEE TNSM 2025), ARCADE (IEEE TNSM 2023), Deep Isolation Forest (IEEE TKDE 2023).
