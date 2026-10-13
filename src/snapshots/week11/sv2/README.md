# Tuần 11 (SV2) — Bảng Ablation cho RQ2 và độ vững của bảng RQ1 · BẢN LÀM TRƯỚC

> **Trạng thái: bản nháp trên nhánh `test`, chưa phải bản chốt.** Làm trước một tuần so với kế hoạch.
> Số liệu trích từ output notebook của SV1 (lượt chạy 9/10, commit `2e50be7`) vì thư mục kết quả chưa có trên git. Khi có file kết quả thật, trỏ script sang đó rồi chạy lại.

**Kế hoạch Tuần 11, phần SV2:** bảng Ablation có cột riêng Precision, Recall, F1, F2 cho từng cấu hình, kèm một hai câu kết luận rõ ràng về H1/H2 *"dù kết quả đúng hay không đúng như giả thuyết"*.

| File | Nội dung |
| :--- | :--- |
| `sv2_bang_ablation.py` | Dựng bảng Ablation, kiểm định từng thành phần, tự rút kết luận H1/H2 theo quy tắc viết sẵn |
| `bang_ablation.md` | Bảng đầy đủ cho Validation và Test |
| `bang_ablation.tex` | Bảng LaTeX (tập Test) để đưa thẳng vào Chương 4 |
| `sv2_rq1_du_kien.py` | Bảng RQ1 qua ba kịch bản cấu hình baseline |
| `rq1_du_kien.md` | Bảng RQ1 dự kiến sau khi sửa hai điểm đã nêu ở log Tuần 10 |
| `ket_qua/*.json`, `images/` | Số liệu thô và hình |

Cách chạy: cần checkout nhánh `main` (script đọc `src/python/week10/ket_qua/` và `docs/logs/week8/results/`) — chép thư mục này vào `src/snapshots/week11/sv2/` của checkout đó, hoặc đặt biến môi trường `IDS_ROOT`.

---

## 1. Bảng Ablation (RQ2)

SR-BH 2020, tập Test, mean ± std qua 3 split, 30 epoch, T\* = F1 lớn nhất với FPR ≤ 10%. Tổng cộng 6 cấu hình × 3 split = 18 lượt huấn luyện (kế hoạch yêu cầu 12).

| Cấu hình | Precision | Recall | F1 | F2 | AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CNN-AE (một tỉ lệ) | 0,9642 ± 0,0007 | 0,8948 ± 0,0168 | 0,9282 ± 0,0088 | 0,9079 ± 0,0138 | 0,9608 ± 0,0050 |
| CNN-AE + Gate + L_con | 0,9664 ± 0,0010 | 0,9386 ± 0,0034 | 0,9523 ± 0,0014 | 0,9440 ± 0,0026 | 0,9777 ± 0,0010 |
| C1 Baseline (đa tỉ lệ) | 0,9644 ± 0,0007 | 0,8887 ± 0,0080 | 0,9250 ± 0,0040 | 0,9029 ± 0,0065 | 0,9586 ± 0,0015 |
| C2 + Gate | 0,9650 ± 0,0014 | 0,8919 ± 0,0166 | 0,9269 ± 0,0083 | 0,9056 ± 0,0135 | 0,9606 ± 0,0014 |
| **C3 + L_con** | **0,9670 ± 0,0009** | **0,9420 ± 0,0127** | **0,9543 ± 0,0069** | **0,9469 ± 0,0104** | **0,9782 ± 0,0015** |
| C4 + Adaptive | 0,9668 ± 0,0010 | 0,9293 ± 0,0078 | 0,9477 ± 0,0045 | 0,9366 ± 0,0065 | 0,9726 ± 0,0027 |

![Ablation](images/sv2_week11_ablation.png)

Bảng đầy đủ (cả Validation, AUPRC, FPR, số tham số, kiểm định từng thành phần) ở [bang_ablation.md](bang_ablation.md).

**Kết luận hai giả thuyết** (quy tắc kết luận viết thành code trong script, không chọn theo cảm tính):

- **H1 — Gate tạo trade-off, Recall giảm dù Precision có thể tăng: dữ liệu KHÔNG ủng hộ.** Thêm Gate, Recall đổi +0,0032 (2/3 split tăng, p = 0,639) và Precision đổi +0,0006 (p = 0,375).
- **H2 — L_con bù lại trade-off ở H1: phát biểu gốc không còn đối tượng vì H1 không xảy ra.** Tác dụng đo được của L_con là tăng Recall ở cùng mức báo động giả: +0,0501 (3/3 split, p = 0,003), Precision +0,0020 (p = 0,225), AUROC +0,0176 (p = 0,001).

Cấu hình tốt nhất ở mọi chỉ số là **C3 (đa tỉ lệ + Gate + L_con, trọng số cố định)**, không phải C4 có Adaptive.

---

## 2. Bảng RQ1 có đứng vững không khi sửa cấu hình baseline?

Log Tuần 10 đề nghị hai sửa đổi trước lượt chốt: LSTM-AE về 50 epoch, One-Class SVM học trên toàn bộ dữ liệu. Không cần chờ chạy lại mới biết kết quả, vì số của hai cấu hình đó **đã có**: LSTM-AE 50 epoch là lượt trước của SV1; One-Class SVM toàn bộ là phép đo của SV2 trên laptop. Ghép theo split (cùng bộ seed) cho ba kịch bản:

![RQ1 qua ba kịch bản](images/sv2_week11_rq1_ba_kich_ban.png)

ΔRecall của MSLG-CAE so với từng baseline, tại FPR ≤ 10%:

| So với | A. Lượt trước | B. Lượt 9/10 | C. Dự kiến sau khi sửa | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| LSTM-AE | +0,0074 (3/5), p = 0,27 | +0,0141 (5/5), p = 0,12 | **+0,0073 (4/5), p = 0,26** | ✅ hoà ở cả ba |
| Isolation Forest | +0,0212, p = 0,001 | +0,0211, p = 0,001 | **+0,0211, p = 0,001** | ✅ MSLG-CAE hơn ở cả ba |
| One-Class SVM | +0,0322, p < 0,001 | +0,0524, p < 0,001 | **+0,0322, p < 0,001** | ✅ MSLG-CAE hơn ở cả ba |
| LOF | +0,0597, p < 0,001 | +0,0596, p < 0,001 | **+0,0596, p < 0,001** | ✅ MSLG-CAE hơn ở cả ba |
| CNN-AE | +0,1108, p < 0,001 | +0,0851, p < 0,001 | **+0,0851, p < 0,001** | ✅ MSLG-CAE hơn ở cả ba |

**Cả năm kết luận của RQ1 cùng dấu và cùng mức ý nghĩa ở cả ba kịch bản.** Việc sửa hai điểm chỉ làm *độ lớn* của hai khoảng cách co lại (LSTM-AE từ 1,4 về 0,7 điểm; One-Class SVM từ 5,2 về 3,2 điểm), không lật kết luận nào. Bảng chốt nhiều khả năng sẽ rất gần kịch bản C — xem [rq1_du_kien.md](rq1_du_kien.md).

Về AUROC (không phụ thuộc ngưỡng), ở kịch bản C LSTM-AE nhỉnh hơn MSLG-CAE 0,0008 (p = 0,21), tức vẫn hoà.

**Giới hạn:** kịch bản C ghép mô hình từ hai lượt chạy. Việc ghép hợp lệ vì cùng cách chia và cùng seed (Isolation Forest và LOF trùng khít giữa hai lượt; One-Class SVM toàn bộ trên laptop lệch lượt trước tối đa 0,0003 Recall do bản code mới đổi bước SVD đặc trưng). Số chính thức vẫn phải lấy từ một lượt chạy duy nhất.
