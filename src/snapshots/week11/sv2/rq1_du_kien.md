# Bảng RQ1 dự kiến sau khi sửa hai điểm — bản làm trước Tuần 11 (SV2)

> Bản nháp trên nhánh `test`. Kịch bản C ghép số đã có từ hai lượt chạy; số chính thức phải lấy từ một lượt duy nhất.

## Bảng dự kiến (kịch bản C) — SR-BH, Test, mean ± std qua 5 split

| Mô hình | Precision | Recall | F1 | AUROC | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MSLG-CAE | 0,9680 ± 0,0013 | 0,9681 ± 0,0049 | 0,9680 ± 0,0024 | 0,9837 ± 0,0008 | 0,0997 ± 0,0046 |
| LSTM-AE | 0,9673 ± 0,0013 | 0,9609 ± 0,0093 | 0,9640 ± 0,0046 | 0,9846 ± 0,0015 | 0,1012 ± 0,0045 |
| Isolation Forest | 0,9673 ± 0,0014 | 0,9470 ± 0,0017 | 0,9570 ± 0,0015 | 0,9797 ± 0,0014 | 0,0997 ± 0,0042 |
| One-Class SVM | 0,9669 ± 0,0016 | 0,9360 ± 0,0022 | 0,9512 ± 0,0007 | 0,9647 ± 0,0007 | 0,0998 ± 0,0051 |
| LOF | 0,9663 ± 0,0010 | 0,9086 ± 0,0048 | 0,9365 ± 0,0021 | 0,9399 ± 0,0006 | 0,0987 ± 0,0035 |
| CNN-AE | 0,9643 ± 0,0007 | 0,8831 ± 0,0079 | 0,9219 ± 0,0043 | 0,9558 ± 0,0045 | 0,1016 ± 0,0025 |

## ΔRecall của MSLG-CAE so với từng baseline, qua ba kịch bản

| So với | A. Lượt trước | B. Lượt 9/10 | C. Dự kiến sau khi sửa | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| LSTM-AE | +0,0074 (3/5), p = 0,2707 | +0,0141 (5/5), p = 0,1244 | +0,0073 (4/5), p = 0,2578 | ✅ hoà (chưa có ý nghĩa) ở cả ba kịch bản |
| Isolation Forest | +0,0212 (5/5), p = 0,0011 | +0,0211 (5/5), p = 0,0012 | +0,0211 (5/5), p = 0,0012 | ✅ MSLG-CAE hơn, có ý nghĩa ở cả ba kịch bản |
| One-Class SVM | +0,0322 (5/5), p = 0,0001 | +0,0524 (5/5), p = < 0,0001 | +0,0322 (5/5), p = < 0,0001 | ✅ MSLG-CAE hơn, có ý nghĩa ở cả ba kịch bản |
| LOF | +0,0597 (5/5), p = < 0,0001 | +0,0596 (5/5), p = < 0,0001 | +0,0596 (5/5), p = < 0,0001 | ✅ MSLG-CAE hơn, có ý nghĩa ở cả ba kịch bản |
| CNN-AE | +0,1108 (5/5), p = 0,0002 | +0,0851 (5/5), p = < 0,0001 | +0,0851 (5/5), p = < 0,0001 | ✅ MSLG-CAE hơn, có ý nghĩa ở cả ba kịch bản |
