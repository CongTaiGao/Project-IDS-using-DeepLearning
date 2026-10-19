# Quy trình chốt cho lượt chạy chính thức

*Bản nháp ngày 16/10/2026, cập nhật 17/10 theo mô tả đề tài chính thức trên elit — SV2 soạn, chờ SV1 góp ý. Khi cả hai đồng ý, đổi trạng thái thành "ĐÃ CHỐT" và ghi commit của notebook dùng để chạy.*

**Căn cứ:** tên và mô tả đề tài chính thức trên elit — *Phát triển hệ thống phát hiện truy vấn Web bất thường bằng Mạng tự mã hóa Nhất quán Biểu diễn Ẩn* (*Development of Web Query Anomaly Detection System Using Latent-Consistent Autoencoder*). Mục nào dẫn "mô tả chính thức" là trích từ đó.

**Ký hiệu trạng thái:** ✅ đã thống nhất · 🟡 đề xuất, cần SV1 đồng ý · ⏳ chờ GVHD (không chặn lượt chạy)

---

## Nguyên tắc chung

1. **Khoá mọi thứ trước khi chạy.** Sau khi chốt, không đổi cấu hình nào. Nếu phát hiện lỗi thì sửa, chạy lại **toàn bộ** vào một thư mục kết quả mới, và ghi lý do.
2. **Không chọn gì dựa trên tập Test**: siêu tham số, ngưỡng, checkpoint, cách chấm điểm đều chọn trên Validation hoặc theo nguyên tắc định trước.
3. **Chỉ một lượt chạy cho mỗi bảng.** Bảng RQ1 và bảng Ablation lấy từ cùng một lượt, cùng một commit notebook.
4. **Mọi bảng và hình trong Chương 4 đều tính lại được từ điểm thô** đã push lên git.

---

## A. Dữ liệu

| Mục | Quy định | Trạng thái |
|---|---|---|
| Bộ dữ liệu chính | SR-BH 2020 | ✅ |
| CSIC 2010 | Không chạy trong lượt chốt. Mô tả chính thức giới hạn phạm vi ở SR-BH 2020; chỉ đưa vào nếu thầy đồng ý (ví dụ để so với các kết quả đã công bố) | ⏳ |
| Làm sạch | Khử trùng lặp theo request đã chuẩn hoá; bỏ các nhóm xung đột nhãn | ✅ |
| Bộ ký tự | Chỉ lấy từ ký tự có trong Train benign; ký tự lạ ở Validation/Test thành `<UNK>` (như kịch bản 2 của SV1) | ✅ |
| Chia dữ liệu | 70% / 15% / 15% theo nhóm request giống nhau; Train chỉ giữ mẫu benign | ✅ |
| Shared split | 5 seed: 986923, 553058, 217872, 778667, 175094 — dùng chung cho mọi mô hình | ✅ |
| Kiểm tra sau tiền xử lý | In ra và ghi lại: số mẫu (kỳ vọng 349.925), số mẫu Train benign (kỳ vọng 59.563), kích thước bộ ký tự (kịch bản 2 cho 57), độ dài mã hoá (216) | ✅ |
| Nhãn Normal chứa payload | Không lọc trong lượt chốt; ghi vào phần giới hạn. Nếu thầy yêu cầu, chạy thêm **một lượt riêng** với Train đã lọc | ⏳ |

## B. Mô hình và huấn luyện

| Mục | Quy định | Trạng thái |
|---|---|---|
| Mô hình đề xuất trong RQ1 | MSLG-CAE với **loss cố định** (L_rec + L_con + L_sparse, tức cấu hình C3). Đúng mô tả chính thức: *"kết hợp mất mát tái tạo, Latent Consistency Loss và thành phần điều chuẩn gate; Adaptive Gradient Weighting được thử nghiệm"* — Adaptive chỉ nằm trong Ablation | ✅ |
| RQ1 và RQ2 dùng chung cấu hình | Mô hình trong bảng RQ1 **chính là** cấu hình C3 của bảng Ablation, nên dùng lại kết quả, không chạy hai lần | ✅ (SV1 đề xuất) |
| Trần số epoch | **30** cho cả ba mô hình học sâu, cùng trần với Ablation (nên MSLG-CAE trong RQ1 trùng đúng cấu hình C3). Cập nhật 19/10 theo lượt GK_01: ở trần 50, MSLG-CAE bị chọn checkpoint ở epoch 42–50 (loss benign vẫn giảm) trong khi Val AUROC đạt đỉnh quanh epoch 26–33; trần 50 kém trần 30 ở 5/5 split (−0,0090 Val AUROC; Test: Recall 0,929 so với 0,949). LSTM-AE chỉ lợi +0,0010 Val AUROC, CNN-AE không đổi. Chi tiết: `src/python/week12/so_30_50_epoch.py` | ✅ (SV1 đề xuất, số liệu ủng hộ) |
| Dừng sớm | Chờ **10 epoch** không cải thiện mới dừng, giống nhau cho cả ba mô hình. Lý do: lượt trước, CNN-AE với patience 6 bị dừng ở epoch 12 ở hai seed và đó là hai seed tệ nhất | 🟡 |
| Chọn checkpoint | Theo loss của chính mô hình trên **mẫu benign** của Validation: MSLG-CAE theo loss tổng, LSTM-AE và CNN-AE theo CE. **Không dùng nhãn tấn công** | ✅ (SV1 đã chuyển) |
| Fine-tune (huấn luyện hai giai đoạn) | **Không thuộc mô tả chính thức** nên không đưa vào mô hình chính. Nếu còn thời gian, giữ **một dòng bổ sung trong bảng Ablation** ("C3 + fine-tune") để ghi nhận tác dụng | ✅ / 🟡 |
| Baseline bắt buộc (mô tả chính thức) | LSTM-AE, Isolation Forest, One-Class SVM, LOF | ✅ |
| CNN-AE | Không bắt buộc trong RQ1; giữ trong Ablation để trả lời câu hỏi về biểu diễn đa tỉ lệ (mô tả chính thức: *"kiểm tra liệu biểu diễn đa tỉ lệ ... có cải thiện"*) | ✅ |
| Siêu tham số baseline học sâu | LSTM-AE, CNN-AE giữ như notebook tại commit chốt | ✅ |
| Baseline cổ điển | Isolation Forest, LOF giữ như hiện tại; **One-Class SVM học trên toàn bộ** Train (không lấy mẫu 32.000) | ✅ |
| Cách chấm điểm (anomaly score) | Giữ nguyên theo từng mô hình tại commit chốt. Không đổi sau khi đã xem kết quả | ✅ |
| Ghi lại cấu hình | Dùng `kiem_tra_cau_hinh` trong `src/python/week10/chay_tiep.py` để lưu dấu vân tay cấu hình vào thư mục kết quả | 🟡 |

## C. Đánh giá

| Mục | Quy định | Trạng thái |
|---|---|---|
| Chốt ngưỡng T* | F1 lớn nhất với ràng buộc **FPR ≤ 10%**, chọn trên Validation, áp nguyên cho Test cùng split | ✅ |
| Chỉ số | Precision, Recall, F1, F2, AUROC, AUPRC, FPR; mean ± std qua 5 split; báo cáo **trên cả Validation và Test** (mô tả chính thức yêu cầu) | ✅ |
| Kiểm định | Paired t-test theo split, kèm **số split thắng**. Ghi rõ: Wilcoxon với n = 5 có p nhỏ nhất là 0,0625 nên không dùng làm tiêu chí chính | ✅ |
| Cách gọi kết quả | p < 0,05 mới gọi là "hơn" hay "kém"; ngược lại gọi là **"hoà"**, dù trung bình lệch về phía nào | 🟡 |
| Các cấu hình Ablation | CNN-AE · CNN-AE + Gate + L_con · C1 (đa tỉ lệ) · C2 (+ Gate) · C3 (+ L_con) · C4 (+ Adaptive) · C3 + fine-tune | 🟡 |
| Số split cho Ablation | Tối thiểu 3 (đúng kế hoạch); **nên dùng đủ 5** cho đồng bộ với RQ1 nếu thời gian cho phép | 🟡 |
| RQ3 (mô tả chính thức) | Biểu đồ giảm chiều không gian ẩn (SV1) **và** biểu đồ mật độ anomaly score (SV2) | ✅ |
| Phân tích bổ sung | Theo nhãn tấn công; chi phí suy luận (độ trễ và VRAM ở batch 1 và 256, ghi loại GPU) | ✅ |

## D. Đầu ra bắt buộc của lượt chạy

Đẩy **cả thư mục kết quả** lên nhánh `main`, gồm:

- [ ] `five_seed_results.csv`, `ablation_results.csv`, `mslg_stage_results.csv`, `attack_results.csv`
- [ ] Điểm thô `raw_scores_split*_*.npz` của **mọi** mô hình và **mọi** cấu hình Ablation (có `s_val`, `s_test`, `y_val`, `y_test`, `val_ids`, `test_ids`)
- [ ] Lịch sử từng epoch của mô hình học sâu (loss huấn luyện, loss Validation, Val AUROC để tham khảo) dạng CSV
- [ ] File cấu hình (dấu vân tay) và **mã commit** của notebook đã chạy
- [ ] Loại GPU, ngày chạy, các số kiểm tra ở mục A

## E. Trước khi bấm chạy

- [ ] SV1 và SV2 cùng đánh dấu các mục 🟡 là đồng ý (hoặc sửa)
- [ ] Notebook đã dọn gọn, đẩy lên `main`, ghi commit vào đầu file này
- [ ] Chạy thử nhanh 1 split, 2 epoch để chắc không lỗi
- [ ] Kiểm tra các số ở mục A khớp kỳ vọng

## F. Sau khi chạy

- SV2 chạy lại toàn bộ phân tích từ điểm thô (bảng RQ1 kèm kiểm định, bảng Ablation và bản LaTeX, phân tích mẫu đoán sai, kiểm tra nhãn, biểu đồ mật độ), rồi gửi SV1 đối chiếu.
- Mọi con số đưa vào Chương 4 lấy từ các file kết quả của lượt này, không lấy từ các lượt chạy thử trước.

## G. Các câu hỏi đang chờ thầy (đã gửi trong báo cáo tuần 10)

Lượt chạy chốt được thiết kế để **không phải chạy lại** dù thầy trả lời thế nào:

| Câu hỏi | Lượt chốt xử lý ra sao |
|---|---|
| Cách định vị mô hình | **Đã có câu trả lời** qua tên và mô tả đề tài chính thức trên elit |
| Có đưa CSIC 2010 vào không | Không chạy CSIC trong lượt chốt; nếu thầy muốn thì chạy riêng sau, cùng quy trình này |
| Fine-tune có được tính vào phương pháp không | Mô tả chính thức không có fine-tune → mô hình chính không dùng; dòng "C3 + fine-tune" là thí nghiệm bổ sung |
| Mức FPR và cách chọn checkpoint | Đã chọn FPR 10% và checkpoint theo loss trên mẫu benign; nếu thầy muốn khác thì chấm lại từ điểm thô (ngưỡng) hoặc chạy lại (checkpoint) |
| Vấn đề nhãn Normal | Ghi vào giới hạn; nếu thầy yêu cầu thì chạy thêm một lượt riêng với Train đã lọc |
