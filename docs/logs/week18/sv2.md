---
## *Tuần 18 (30/11 - 06/12/2026): rà soát toàn quyển (số liệu, trích dẫn, chính tả), sửa các điểm còn lại sau kiểm chứng, cập nhật bài ICCIES*

*Ghi chú mốc thời gian: theo lịch của nhóm đây là **Tuần 18** (30/11 - 06/12/2026), tương ứng dòng **Tuần 19** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9). Các việc dưới đây làm xong ngày **08/12/2026**, trễ hai ngày so với cuối tuần.*

Sản phẩm: `docs/report/Baocao.docx` (sửa 16 đoạn/ô, chỉ thay `word/document.xml`), `src/python/week17/kiem_chung_bao_cao.py` và `kiem_chung_doi_chung.py` (cập nhật), `src/python/week17/ket_qua/kiem_chung_bao_cao.json` (chạy lại), bản Overleaf ICCIES

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 19), phần SV2:** *"Đọc rà soát toàn bộ quyển báo cáo để sửa lỗi chính tả, lỗi trích dẫn tài liệu tham khảo và đối chiếu số liệu khớp với log code."* SV1 chạy lại toàn bộ luồng code để kiểm tra tái hiện (SV1 đã chạy trên Kaggle, commit `ac82682`).

**Thực tế:** làm đủ ba phần của kế hoạch (mục 2–4) và sửa các điểm còn tồn từ kiểm chứng tuần 17 (mục 3). Ngoài kế hoạch: cập nhật bài ICCIES theo góp ý của GVHD (mục 6).

---

### 1. Đồng bộ repo (08/12)

- Pull 5 commit của SV1 (`5b255c8` đến `ac82682`) trước khi sửa `Baocao.docx`, để không ghi đè bản SV1 đã định dạng lại (APA, Hình 3.1, Hình 3.2).
- Commit `ed6381d`: log tuần 17 và thư mục `src/python/week17/` (minh chứng kiểm chứng số liệu tuần 17).

---

### 2. Đối chiếu số liệu với log code

Chạy lại `src/python/week17/kiem_chung_bao_cao.py` trên bản báo cáo sau khi SV1 sửa (`93458e4`, `8b04a2e`). Script đọc trực tiếp các bảng trong Word và tính lại từ điểm thô, checkpoint, CSV gốc.

| Lượt | Bản báo cáo | Khớp | Lệch | Chưa có nguồn |
| :--- | :--- | ---: | ---: | ---: |
| Trước khi sửa | sau commit SV1 ngày 03–06/12 | 935 | 1 | 3 |
| Sau khi sửa | bản 08/12 | 939 | 0 | 0 |

- Bản định dạng lại của SV1 không làm đổi số nào: kết quả trước khi sửa trùng với lượt 26/11.
- 3 ô "chưa có nguồn" (VRAM lô 1, Bảng 4.16) nay đối chiếu được với file tổng hợp SV1 bổ sung ngày 01/12 (`docs/logs/week16/results/latency_vram_summary.csv`): 69,0386 / 68,8032 / 75,4957 MiB, khớp bảng. File từng lần chia (`latency_vram_split_log.csv`) chỉ có VRAM lô 256, nên VRAM lô 1 mới có số tổng hợp, chưa có số từng lần chia.
- Phiên bản PyTorch: báo cáo ghi `2.13.0+cu13`, file cấu hình của các lượt chạy trên RTX 4060 ghi `2.13.0+cu130` (`docs/logs/week12/results/sv1_results/SOTA_SV2_*/run_config*.json`). Đã sửa.

---

### 3. Sửa các điểm còn tồn sau kiểm chứng

**3.1. Mục 4.1.3:** Recall trần 50 vòng 0,9293 → **0,9292** (tính theo T\*, thống nhất với các bảng; 0,9293 là theo ngưỡng FPR_val = 10% trong `so_30_50_epoch.json`).

**3.2. Bảng 4.18 đổi sang đúng ngưỡng T\* như tiêu đề.** Tính lại từ điểm thô GK_01, 3 lần chia (T\* và ngưỡng FPR_val = 10% chênh 0,0002–0,0017 trên thang log):

| Phân vị | Chỉ L_rec | Tổ hợp | p (cũ → mới) |
| :--- | ---: | ---: | :--- |
| 5% lớp tấn công | −0,6620 (−0,66) | −0,0046 (−0,00) | 0,020 → 0,020 |
| 10% lớp tấn công | −0,1060 (−0,11) | +0,3981 (+0,40) | 0,045 → **0,044** |
| 95% lớp thường | +0,8189 (+0,82) | +0,6144 (**+0,61**, cũ +0,62) | 0,041 → **0,040** |

Kết luận không đổi (3/3 lần chia, p < 0,05). Vì phân vị 5% của lớp tấn công chỉ chạm ngưỡng (−0,005) còn phân vị 10% vượt hẳn (+0,40), câu "đuôi dưới của lớp tấn công dịch qua ngưỡng" ở mục 4.5 và 5.1 được sửa thành "dịch lên sát hoặc vượt ngưỡng". Hình 4.5, 4.6 vẽ đường ngưỡng theo FPR_val = 10%; chênh với T\* tối đa 0,0017 trên thang log, không thấy được trên hình nên không vẽ lại. Script kiểm chứng đã đổi sang T\* cho Bảng 4.18.

**3.3. Mô tả t-SNE (mục 3.7.2, 4.6): đính chính kết luận tuần 17, không sửa lời văn.** Tuần 17 ghi "báo cáo viết chiếu riêng, code chiếu chung, cần sửa mô tả". Lần này trích ảnh Hình 4.7, 4.8 từ file Word ra xem: mỗi ô có trục riêng (ô a: trục ngang khoảng −70 đến 45; ô b: −75 đến 50; ô c: −60 đến 45) và nhãn tiếng Việt ("Mẫu thường (n = 486)"). Code chiếu chung trong repo (`src/python/visualization.py` hàm `plot_ablation_tsne`, `src/notebook.ipynb` cell 85, `src/notebook_v2.ipynb`) dùng `sharex/sharey` và nhãn tiếng Anh, nên **không** sinh ra hình này. Hình trong báo cáo khớp với mô tả "chiếu riêng"; cái thiếu là script đã vẽ hình (SV1 thêm mục 4.6 ở tuần 13) chưa có trong repo. Cần SV1 bổ sung script.

**3.4. Câu nhắc cho bảng, hình chưa được nhắc trong thân bài:** 11/31 (tuần 17 đếm 10; Hình 3.2 mới thêm ngày 06/12). Thêm một câu cho mỗi chỗ:

| Mục | Bảng/hình | Câu thêm |
| :--- | :--- | :--- |
| 3.1 | Hình 3.1, 3.2 | Hình 3.1 trình bày kiến trúc cùng luồng huấn luyện và phát hiện của MSLG-CAE; Hình 3.2 tóm tắt quy trình huấn luyện và đánh giá. |
| 3.3.3 | Bảng 3.1 | Bảng 3.1 tóm tắt kích thước đầu ra và thiết lập chính của từng khối. |
| 3.6.1 | Bảng 3.2 | Bảng 3.2 liệt kê tham số tổng hợp điểm của từng mô hình học sâu. |
| 3.7.1 | Bảng 3.3 | Bảng 3.3 tóm tắt thành phần của từng cấu hình. |
| 4.1.3 | Bảng 4.3 | Bảng 4.3 tóm tắt thiết lập chính của ba mô hình học sâu. |
| 4.3.1 | Bảng 4.7 | Bảng 4.7 và Bảng 4.8 lần lượt trình bày kết quả trên tập xác thực và tập kiểm thử. |
| 4.4.1 | Bảng 4.11 | thêm "(Bảng 4.10)" và "(Bảng 4.11)" vào câu nêu số cặp kiểm định |
| 4.4.2 | Bảng 4.12 | Bảng 4.12 trình bày Recall kiểm thử ở ba mức giới hạn này. |
| 4.4.4 | Bảng 4.14 | Bảng 4.14 tách tập kiểm thử theo nhãn và theo việc đích yêu cầu có chứa chuỗi tấn công hay không. |
| 4.5 | Hình 4.5 | Bảng 4.17 tổng hợp kết quả trên ba lần chia, còn Hình 4.5 minh họa mật độ điểm ở lần chia đầu. |

Sau khi sửa: 31/31 bảng, hình được nhắc trong thân bài.

---

### 4. Trích dẫn và chính tả

- **Trích dẫn (APA, bản SV1 chuyển ngày 03/12):** 39 tác giả–năm được trích trong thân bài, 39 mục trong danh mục; không có trích dẫn thiếu mục, không có mục thừa.
- **Chính tả, dấu câu:** đọc hết Chương 1–5, Tóm tắt, Abstract, kèm script dò khoảng trắng thừa, khoảng trắng trước dấu câu, lặp từ, dấu thập phân kiểu Anh trong phần tiếng Việt, ngoặc lệch. Không tìm thấy lỗi thật: các chỗ script báo là vị trí công thức Equation bị mất khi trích chữ, hoặc từ ghép đúng ("tổng kết kết quả", "quy mô mô hình", "kế thừa").
- **Cách sửa file Word:** script sửa theo từng run (giữ định dạng của câu bên cạnh), rồi ghép lại để chỉ `word/document.xml` khác bản trước; ảnh, header, footer, style giữ nguyên từng byte. Số đoạn (599), bảng (34), ảnh (12) không đổi.

---

### 5. Cần SV1 xác nhận

- Script đã vẽ Hình 4.7, 4.8 (chiếu riêng), để đưa vào repo.
- **Mục lục gõ tay:** các câu mới làm dài thêm khoảng 11 dòng ở Chương 3–4, cần xuất lại PDF và đối chiếu số trang mục lục, danh mục bảng, hình.
- Bỏ F2 trong báo cáo hay không (báo cáo còn 11 chỗ nhắc F2, có Hình 4.2 "F1 và F2"); bài ICCIES không có F2.

---

### 6. Bài ICCIES (08/12)

Tải mã nguồn Overleaf mới nhất (`2027___ICCIES___...zip`), soạn bản sửa, đóng gói thành một file zip đủ cả project để tải lên Overleaf thành bản sao mới (không sửa đè bản đang dùng):
- Thêm dòng NeuTraL AD (đánh dấu †, suy biến) vào bảng kết quả test (file bảng validation cũng sửa nhưng không được `\input` vào bài), lấy từ `docs/logs/week12/results/sv1_results/SOTA_SV2_NeuTraLAD_5seeds/sota_results.csv` (test: Precision 0,9373, Recall 0,4790, F1 0,6318, AUROC 0,7535, AP 0,9119); thêm câu giải thích precision/AP cao do tấn công chiếm khoảng 76% tập test.
- Viết lại abstract theo 5 phần (bối cảnh, khoảng trống, mục tiêu và phương pháp, kết quả, đóng góp), 247 từ.
- Theo góp ý GVHD (29/11): bỏ đường kẻ tách nhóm đối chứng một lớp, bỏ ± std ở các bảng kết quả chính (giữ ở bảng ablation), xếp mô hình từ yếu đến mạnh theo AUROC test, MSLG-CAE ở dòng cuối; bảng kiểm định và bảng FPR xếp cùng thứ tự.

Rà bản PDF sau khi biên dịch (15 trang):
- **Tham chiếu `??`:** câu NeuTraL AD trỏ tới `tab:validation`, nhưng bảng validation không được `\input` vào bài (bản gốc cũng vậy). Sửa câu chỉ trỏ tới Table 2. Kiểm lại bằng script: 15/15 `\ref` đều có nhãn trong bài; 32/32 tài liệu tham khảo được trích; 6/6 bảng, 2/2 hình được nhắc.
- **Bảng 6 (phân bố điểm) đổi sang T\* như chú thích**, cùng 3 ô đã sửa ở Bảng 4.18 của báo cáo: dòng phân vị 10% lớp tấn công p 0.045 → **0.044**; dòng phân vị 95% lớp thường MS+G+R 0.62 → **0.61**, p 0.041 → **0.040**. Các ô còn lại khớp (cột MS tính thêm: −0.7305, −0.1808, +0.7014).
- Thiếu dấu cách "adaptation;its" (trang 9), đã sửa.
- Bảng 2 đổi vị trí `[t]` → `[!b]` để câu cuối trang 7 không bị bảng chen giữa; vẫn 15 trang.
- **Tài liệu tham khảo:** tra metadata qua Crossref, trang PMLR, NeurIPS.
  - Thêm số trang còn thiếu: Dauphin 933–941, Kendall 7482–7491, Kim 1746–1751, Park (MNAD) 14360–14369, Vartouni 131–134; E-WebGuard thêm tập 148, mã bài 104127.
  - Đổi 2 bản arXiv sang bản có phản biện: WAMM → IEEE Access 14, 61512–61527 (2026), DOI 10.1109/ACCESS.2026.3685450; Highway Networks → "Training Very Deep Networks", NeurIPS 28 (2015).
  - HTTP2vec (arXiv 2108.01763) chưa có bản đăng chính thức. Cùng nhóm tác giả có Sec2vec (ACM SAC 2023, tr. 1154–1162) nhưng là bài khác (so sánh BoW, fastText, RoBERTa cho phân loại), nên chưa thay, chờ nhóm quyết.

---

### 7. Việc tuần tới

- Theo kế hoạch dòng Tuần 20, phần SV2: kiểm tra link GitHub mã nguồn, quyền truy cập cho giảng viên.
- Xuất lại PDF sau khi SV1 xác nhận mục 5, cập nhật số trang mục lục.
- ICCIES: quyết cách xử lý HTTP2vec (đổi sang Sec2vec và viết lại câu, giữ bản arXiv, hoặc bỏ).
