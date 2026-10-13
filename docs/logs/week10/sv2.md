---
## *Tuần 10 (5/10 - 11/10/2026): Bảng RQ1 kèm kiểm định thống kê và rà soát lượt chạy đầy đủ*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 5/10 - 11/10/2026, nội dung là **Tuần 10 của kế hoạch** (lùi một tuần do nghỉ lễ 2/9).*

> ⚠️ **Nguồn số liệu:** lượt chạy đầy đủ ngày **9/10/2026** của SV1 trên GPU RTX 4060 (huấn luyện mới cả 15 mô hình học sâu, không nạp checkpoint). Thư mục kết quả của lượt này chưa có trên git, nên số được **trích từ output in sẵn trong `src/notebook.ipynb` (commit `2e50be7`)**, 6 chữ số thập phân. Đây là lượt đầu tiên chạy đúng quy trình đã thống nhất (T* = F1 lớn nhất với FPR ≤ 10%), nhưng **chưa nên coi là bản chốt**: Mục 2 nêu hai điểm cần sửa trước (LSTM-AE bị cắt epoch, One-Class SVM học trên ít dữ liệu).

Mã nguồn: [src/python/week10/](../../../src/python/week10/) — 6 script

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch Tuần 10 — phần SV2:** *"Tính chỉ số Mean ± Std cho tất cả các mô hình và thực hiện kiểm định thống kê phù hợp (Paired t-test hoặc Wilcoxon Signed-rank test tùy điều kiện dữ liệu) để đánh giá sự khác biệt giữa MS-1D-CNN-AE và các baseline."* Sản phẩm: bảng kết quả RQ1 hoàn chỉnh kèm p-value.

**Thực tế:** làm đúng phần đó trên lượt chạy 9/10 (Mục 1), và thêm bốn việc phát sinh từ code SV1 đẩy lên trong tuần:

1. So lượt chạy mới với lượt trước để biết từng thay đổi cấu hình tác động thế nào (Mục 2, 3).
2. Kiểm tra Ablation và trả lời H1/H2 sớm một tuần, kèm bộ dữ liệu thứ hai SV1 vừa thử (Mục 5).
3. Rà soát ba đợt code của SV1 (Mục 6).
4. Viết module để vòng 5 split chạy tiếp được khi Colab bị ngắt (Mục 8).

---

## DANH MỤC

### 1. [Bảng RQ1 kèm kiểm định thống kê](#rq1)
### 2. [Lượt chạy 9/10 khác lượt trước ở đâu](#moicu)
### 3. [One-Class SVM học trên 32.000 mẫu và phép đối chiếu hai máy](#ocsvm)
### 4. [Hai cách chốt ngưỡng cho cùng kết quả](#nguong)
### 5. [Ablation, H1/H2 và bộ dữ liệu thứ hai](#ablation)
### 6. [Rà soát code của SV1](#rasoat)
### 7. [Độ trễ và VRAM trên RTX 4060](#dotre)
### 8. [Chạy tiếp trên Colab và tốc độ trên CPU](#chaytiep)
### 9. [Tiến độ và rủi ro](#ruiro)
### 10. [Đính chính](#dinhchinh)
### 11. [Việc tuần tới](#tuantoi)

---

<a id="rq1"></a>
### 1. Bảng RQ1 kèm kiểm định thống kê

Script: [trich_ket_qua_notebook.py](../../../src/python/week10/trich_ket_qua_notebook.py) (trích số từ notebook) → [rq1_va_ablation.py](../../../src/python/week10/rq1_va_ablation.py) (tính bảng và kiểm định).

SR-BH 2020, tập Test, mean ± std qua 5 shared split. Ngưỡng T* chốt trên Validation: F1 lớn nhất với ràng buộc FPR ≤ 10%.

| Mô hình | Precision | Recall | F1 | AUROC | AUPRC | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MSLG-CAE** | 0,9680 ± 0,0013 | **0,9681 ± 0,0049** | **0,9680 ± 0,0024** | 0,9837 ± 0,0008 | 0,9944 ± 0,0003 | 0,0997 ± 0,0046 |
| LSTM-AE | 0,9673 ± 0,0012 | 0,9541 ± 0,0123 | 0,9606 ± 0,0060 | 0,9831 ± 0,0018 | 0,9942 ± 0,0006 | 0,1005 ± 0,0046 |
| Isolation Forest | 0,9673 ± 0,0014 | 0,9470 ± 0,0017 | 0,9570 ± 0,0015 | 0,9797 ± 0,0014 | 0,9930 ± 0,0006 | 0,0997 ± 0,0042 |
| CNN-AE | 0,9643 ± 0,0007 | 0,8831 ± 0,0079 | 0,9219 ± 0,0043 | 0,9558 ± 0,0045 | 0,9843 ± 0,0016 | 0,1016 ± 0,0025 |
| One-Class SVM | 0,9653 ± 0,0018 | 0,9157 ± 0,0024 | 0,9399 ± 0,0008 | 0,9598 ± 0,0009 | 0,9879 ± 0,0003 | 0,1024 ± 0,0057 |
| LOF | 0,9663 ± 0,0010 | 0,9086 ± 0,0048 | 0,9365 ± 0,0021 | 0,9399 ± 0,0006 | 0,9730 ± 0,0003 | 0,0987 ± 0,0035 |

Vì mọi mô hình bị buộc về cùng mức báo động giả (FPR ≈ 10%, Precision gần như bằng nhau), **Recall là cột để so**. Kiểm định ghép cặp theo split, MSLG-CAE trừ baseline:

![RQ1](images/sv2_week10_rq1.png)

| MSLG-CAE so với | ΔRecall | Số split thắng | p (paired t) | ΔAUROC | p (paired t) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CNN-AE | **+0,0851** | 5/5 | < 0,0001 | +0,0279 | < 0,0001 |
| LOF | **+0,0596** | 5/5 | < 0,0001 | +0,0438 | < 0,0001 |
| One-Class SVM | **+0,0524** | 5/5 | < 0,0001 | +0,0240 | < 0,0001 |
| Isolation Forest | **+0,0211** | 5/5 | 0,0012 | +0,0041 | 0,0006 |
| **LSTM-AE** | +0,0141 | 5/5 | **0,12 — chưa có ý nghĩa** | +0,0006 (2/5) | 0,55 |

**Kết luận RQ1:** MSLG-CAE hơn có ý nghĩa thống kê bốn trong năm baseline. Với **LSTM-AE thì hoà**: MSLG-CAE cao hơn ở cả 5/5 split nhưng độ lệch giữa các split của LSTM-AE lớn (std Recall 0,0123) nên p = 0,12; về AUROC hai mô hình ngang nhau (+0,0006, p = 0,55).

**Vì sao chọn paired t-test:** kế hoạch cho phép t-test hoặc Wilcoxon "tuỳ điều kiện dữ liệu". Với n = 5 split, Wilcoxon signed-rank có p hai phía **nhỏ nhất có thể là 2/2⁵ = 0,0625**, tức không bao giờ đạt mức 0,05 dù cả 5 split cùng chiều. Script vẫn in p của Wilcoxon để minh bạch: cả năm phép so sánh Recall (đều thắng 5/5) ra đúng 0,0625, kể cả LSTM-AE, nơi t-test cho p = 0,12. Ở n = 5, Wilcoxon không phân biệt được "thắng sát nút" với "thắng cách biệt". Paired t-test giả định hiệu số xấp xỉ chuẩn, với n = 5 không kiểm chứng được giả định này; vì vậy trong báo cáo nên trình bày kèm **số split thắng** bên cạnh p-value, như bảng trên.

---

<a id="moicu"></a>
### 2. Lượt chạy 9/10 khác lượt trước ở đâu

Giữa lượt trước (bản `v0.2`, cuối tháng 9) và lượt 9/10, SV1 đổi bốn thứ: chính sách ngưỡng, thêm denoising cho CNN-AE, giảm giới hạn epoch 50 → 30, và cho One-Class SVM học trên 32.000 mẫu. Để tách riêng tác động của **huấn luyện**, lượt trước được **chấm lại từ điểm thô bằng đúng chính sách ngưỡng mới**, rồi so ghép cặp theo split:

![Lượt mới so với lượt cũ](images/sv2_week10_luot_moi_cu.png)

| Mô hình | Thay đổi cấu hình | AUROC trước → sau | Recall trước → sau | p (Recall) |
| :--- | :--- | :---: | :---: | :---: |
| MSLG-CAE | giới hạn 50 → 30 epoch | 0,9838 → 0,9837 | 0,9682 → 0,9681 | 0,90 |
| **CNN-AE** | thêm denoising 0,05 | 0,9429 → **0,9558** | 0,8574 → **0,8831** | **0,037** |
| **LSTM-AE** | giới hạn 50 → 30 epoch | 0,9846 → 0,9831 | 0,9609 → **0,9541** | 0,076 |
| Isolation Forest | không đổi | 0,9797 → 0,9797 | 0,9470 → 0,9470 | — |
| **One-Class SVM** | học trên 32.000 mẫu | 0,9647 → **0,9598** | 0,9360 → **0,9157** | **< 0,001** |
| LOF | không đổi | 0,9399 → 0,9399 | 0,9086 → 0,9086 | — |

Ba điều rút ra:

1. **Denoising giúp CNN-AE ở quy mô đầy đủ** (+0,0129 AUROC, p = 0,021). Câu hỏi mở từ Tuần 8–9 đã có lời đáp, và nó **ngược với thí nghiệm rút gọn của SV2 ở Tuần 8** (khi đó denoising làm giảm 0,008). Đây là lần thứ ba một kết quả rút gọn không đứng vững ở quy mô đầy đủ.
2. **LSTM-AE đang bị cắt giữa chừng.** Ở cả 5 seed nó chạy hết đúng 30/30 epoch mà chưa dừng sớm (lượt trước cũng chạy hết 50/50), tức vẫn đang cải thiện khi bị dừng. Recall giảm 0,0068 (p = 0,076) trong khi MSLG-CAE không đổi. Khoảng cách MSLG-CAE – LSTM-AE tăng từ +0,0074 (lượt trước) lên +0,0141, tức tăng 0,0067 — **gần đúng bằng mức LSTM-AE giảm (0,0068)**. Gần như toàn bộ phần tăng thêm (gần một nửa khoảng cách hiện tại) đến từ việc đối thủ mạnh nhất được huấn luyện ít hơn, không phải từ MSLG-CAE tốt lên. Đề nghị trả LSTM-AE về 50 epoch (hoặc hơn, tới khi dừng sớm thật sự).
3. **One-Class SVM mất 2 điểm Recall** vì học trên ít dữ liệu — xem Mục 3.

Hai mô hình không đổi cấu hình (Isolation Forest, LOF) cho kết quả **trùng khít** giữa hai lượt, xác nhận phần chia dữ liệu và tạo đặc trưng ổn định.

---

<a id="ocsvm"></a>
### 3. One-Class SVM học trên 32.000 mẫu và phép đối chiếu hai máy

Script: [ocsvm_32k.py](../../../src/python/week10/ocsvm_32k.py). Commit `eb56f3e` cho One-Class SVM chỉ học trên 32.000 trong 59.563 mẫu Train để giảm thời gian fit. SV2 đo riêng cái giá của việc này trên laptop (CPU), dùng đúng code tạo đặc trưng và cách lấy mẫu của notebook, cả 5 split:

![OCSVM](images/sv2_week10_ocsvm.png)

| Chỉ số (Test) | Toàn bộ | 32.000 mẫu | Chênh | Số split giảm | p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Recall tại FPR ≤ 10% | 0,9360 | 0,9157 | **−0,0203** | 5/5 | 6 × 10⁻⁷ |
| AUROC | 0,9647 | 0,9598 | −0,0049 | 5/5 | 4 × 10⁻⁶ |
| F1 | 0,9512 | 0,9399 | −0,0113 | 5/5 | 3 × 10⁻⁸ |
| Thời gian fit (laptop) | 688 s | 185 s | nhanh hơn 3,7 lần | | |

**Hệ quả với RQ1:** khoảng cách MSLG-CAE – One-Class SVM là +0,0524 Recall khi OCSVM học trên 32.000 mẫu, nhưng chỉ còn **+0,032** khi nó học trên toàn bộ. Tức khoảng **39% khoảng cách trong bảng Mục 1 đến từ việc baseline bị cho học ít dữ liệu hơn**, không phải từ mô hình đề xuất. MSLG-CAE vẫn thắng trong cả hai trường hợp, nhưng con số nên báo cáo là con số công bằng. Trên GPU của SV1, bản đầy đủ chỉ tốn thêm vài phút mỗi split.

**Phép đối chiếu hai máy.** Nhánh 32.000 mẫu chính là cấu hình SV1 đã chạy trên máy SV1, nên số đo trên laptop của SV2 phải trùng với dòng One-Class SVM trong notebook. Kết quả: lệch **tối đa 5 × 10⁻⁷** trên cả 5 split và 5 chỉ số (AUROC, AUPRC, Recall, Precision, FPR) — tức trùng tới chữ số cuối cùng mà notebook in ra. Nhánh "toàn bộ" thì khớp lượt chạy trước của SV1 về trung bình (Recall 0,9360, AUROC 0,9647) nhưng không trùng tuyệt đối: từng split lệch tối đa 0,0003 Recall và 0,00007 AUROC, vì bản code mới đổi bước giảm chiều đặc trưng của OCSVM (SVD 64 thành phần rồi lấy 16 → thẳng 16 thành phần). **Phần chia dữ liệu, tạo đặc trưng và mô hình cổ điển tái hiện được chính xác giữa hai máy**; đây là mốc kiểm tra dùng lại được khi chạy song song CPU và Colab.

Số trong bảng đo ngày 6/10. Ngày 13/10 script trong repo được chạy lại riêng split 5 để xác nhận: cả 6 chỉ số trùng tuyệt đối với lần đo trước; chỉ thời gian fit khác (283 so với 219 giây) vì lần sau máy chạy bằng pin, nên bảng giữ bộ thời gian của cùng một phiên đo.

---

<a id="nguong"></a>
### 4. Hai cách chốt ngưỡng cho cùng kết quả

SV1 cài chính sách *"F1 lớn nhất với FPR ≤ 10%"* trong `eval_t`. Bảng RQ1 ở log Tuần 9 của SV2 dùng chính sách *"ngưỡng thấp nhất mà FPR ≤ 10%"* (tức Recall lớn nhất). Hai quy tắc khác nhau về chữ, nên cần kiểm tra chúng có khác nhau về số không. Chạy cả hai trên cùng điểm thô (6 mô hình × 5 split):

| | Kết quả |
| :--- | :--- |
| Số lần hai cách chọn đúng cùng một ngưỡng | 13 / 30 |
| Lệch Recall trên Test, tối đa | 0,0008 |
| Lệch FPR trên Test, tối đa | 0,0042 (LOF); các mô hình khác ≤ 0,0011 |

Hai cách không phải lúc nào cũng chọn cùng một giá trị ngưỡng, nhưng **luôn rơi vào sát biên FPR = 10%** nên kết quả gần như trùng. Lý do: ở vùng này F1 vẫn tăng theo Recall, nên "F1 lớn nhất" cũng đẩy ngưỡng xuống tới biên. Bảng RQ1 ở log Tuần 9 vì vậy vẫn đúng với chính sách của SV1.

Hàm mới của SV1 còn sửa được một trường hợp biên của bản cũ: khi không ngưỡng nào thoả điều kiện, bản cũ lặng lẽ chọn ngưỡng thấp nhất (báo mọi thứ là tấn công); bản mới thêm một ngưỡng nằm trên điểm cao nhất nên luôn có lựa chọn hợp lệ.

---

<a id="ablation"></a>
### 5. Ablation, H1/H2 và bộ dữ liệu thứ hai

**SR-BH 2020** (3 split, 30 epoch, cùng chính sách ngưỡng như Mục 1). AUROC của cả 36 dòng **trùng với lượt chạy trước tới 5 × 10⁻⁷**: Ablation tái hiện được chính xác trên máy SV1.

| Thành phần | ΔPrecision | ΔRecall | ΔAUROC | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| Multi-Scale (mức nền) | +0,0002 | −0,0061 (p = 0,36) | −0,0022 (p = 0,39) | không đóng góp |
| Multi-Scale (mức đầy đủ) | +0,0006 | +0,0034 (p = 0,75) | +0,0005 (p = 0,74) | không đóng góp |
| Gate **[H1]** | +0,0006 | +0,0032 (p = 0,64) | +0,0020 (3/3, p = 0,052) | rất nhỏ, chưa có ý nghĩa |
| L_con **[H2]** | +0,0020 | **+0,0501 (3/3, p = 0,003)** | **+0,0176 (3/3, p = 0,001)** | **đóng góp chính** |
| Gate + L_con trên một tỉ lệ | +0,0022 (p = 0,033) | +0,0437 (3/3, p = 0,061) | **+0,0169 (3/3, p = 0,039)** | có tác dụng cả khi không đa tỉ lệ |
| Adaptive | −0,0002 | −0,0127 (0/3, p = 0,24) | −0,0057 (0/3, p = 0,064) | giảm ở cả 3 split, chưa đủ ý nghĩa |

Kế hoạch yêu cầu kết luận rõ về hai giả thuyết, dù đúng hay sai:

- **H1** — *"Gate tạo trade-off: Recall giảm dù Precision có thể tăng"*: **dữ liệu không ủng hộ.** Thêm Gate thì Recall đổi +0,0032 (p = 0,64) và Precision đổi +0,0006 (p = 0,37); không có trade-off nào đo được.
- **H2** — *"L_con bù lại trade-off ở H1"*: phát biểu gốc không còn đối tượng vì H1 không xảy ra. Điều đo được là: **L_con tăng Recall 5,0 điểm ở cùng mức báo động giả** (3/3 split, p = 0,003), không đánh đổi Precision.

So với log Tuần 9: ở đó (ngưỡng theo F2) tác dụng của L_con hiện ra ở cột Precision; ở đây (ngưỡng theo ràng buộc FPR) nó hiện ra ở cột Recall. Hai cách nhìn cùng một hiện tượng — AUROC tăng 0,0176 trong cả hai — chỉ khác ở chỗ ngưỡng đặt lợi ích vào cột nào.

**CSIC 2010** — bộ dữ liệu thứ hai SV1 thử trong tuần (notebook trên nhánh `test`, commit `5fd02f9`; 3 split, 30 epoch, mọi cấu hình dùng chung một cách chấm điểm). Notebook đó còn chốt ngưỡng kiểu cũ nên chỉ so **AUROC**, vốn không phụ thuộc ngưỡng:

![Ablation trên hai bộ dữ liệu](images/sv2_week10_ablation_hai_bo.png)

| Thành phần | SR-BH 2020 | CSIC 2010 | Nhất quán? |
| :--- | :---: | :---: | :--- |
| Multi-Scale (mức nền) | −0,0022 | +0,0096 (p = 0,38) | cả hai chưa có ý nghĩa |
| Gate | +0,0020 | +0,0018 (p = 0,83) | ✅ không đóng góp ở cả hai |
| **L_con** | **+0,0176** | **+0,0675 (3/3, p = 0,059)** | ✅ **đóng góp chính ở cả hai** |
| Gate + L_con trên một tỉ lệ | +0,0169 | **+0,0743 (3/3, p = 0,004)** | ✅ |
| Adaptive | −0,0057 (0/3) | **+0,0066 (3/3, p = 0,087)** | ❌ **đổi chiều** |

Kết luận "L_con là thành phần tạo ra cải thiện, Gate thì không" **lặp lại trên bộ dữ liệu thứ hai**. Riêng Adaptive đổi chiều giữa hai bộ nên không nên kết luận chung là có hại hay có lợi.

---

<a id="rasoat"></a>
### 6. Rà soát code của SV1

Tuần này SV1 đẩy ba đợt: `eb56f3e` (6/10, `main`), `5fd02f9` (6/10, nhánh `test`, bộ CSIC 2010) và `2e50be7` (11/10, `main`, lượt chạy 9/10). Kiểm tra tĩnh (pyflakes) cả ba: không có lỗi cú pháp hay tên chưa khai báo. Các điểm logic đã kiểm:

| Mức | Vấn đề | Trạng thái |
| :---: | :--- | :--- |
| ✅ | Chia dữ liệu khử trùng lặp theo nhóm, mọi bộ biến đổi chỉ fit trên Train, T* chốt trên Validation | đúng |
| ✅ | `cnn_cfg["score_length_power"]` giữ −0,8 như đã thống nhất | đúng |
| ✅ | Chính sách ngưỡng mới cài đúng (Mục 4); MSLG-CAE báo cáo ba trạng thái, tách riêng tác động của cách chấm điểm và của fine-tune | đúng |
| ✅ | Ablation trở lại 30 epoch ở `2e50be7` (bản `eb56f3e` tạm để 10) | đã sửa |
| ✅ | Module đo độ trễ/VRAM của SV2 đã được cắm vào notebook và chạy ra số (Mục 7) | xong |
| 🔴 | LSTM-AE bị giới hạn 30 epoch, chạy hết 30/30 ở cả 5 seed (Mục 2) | cần sửa |
| 🔴 | One-Class SVM học trên 32.000 mẫu, mất 2 điểm Recall (Mục 3) | cần sửa |
| 🟡 | Hàm dùng lại checkpoint (`load_saved_dl`) đọc hai file CSV không có trên git; ở `2e50be7` đường dẫn đã bị vô hiệu hoá nên thực tế luôn huấn luyện mới. Checkpoint CNN-AE và LSTM-AE không lưu kèm cấu hình nên không kiểm chứng được chúng khớp code nào | nên dọn |
| 🟡 | `train_pipeline` (warmup, cosine, clipping — sản phẩm Tuần 7) được định nghĩa nhưng không được gọi; lượt chạy chính dùng learning rate cố định. Báo cáo LaTeX không nhắc warmup/cosine nên không sai, nhưng nên xoá hoặc ghi chú | nên dọn |
| 🟢 | 25 file `.pth` (khoảng 60 MB) được commit vào `main`; `.gitignore` chỉ chặn `models/*.pth`, không chặn thư mục con | lưu ý |

**Riêng notebook CSIC 2010.** Tên đúng của bộ dữ liệu là *HTTP DATASET CSIC 2010* (file đang đặt là "CISC2010"). Phần xử lý dữ liệu cẩn thận: Train chỉ lấy từ `normalTrafficTraining`, bộ ký tự và `MAX_LEN` chỉ tính trên Train. Bộ này trùng lặp rất nhiều — 97.065 request còn **34.170** sau khi khử trùng — nên báo cáo phải ghi rõ kích thước sau xử lý. Ba vấn đề cần sửa trước khi đưa vào Chương 4:

1. 🔴 **So sánh RQ1 chưa công bằng:** chỉ MSLG-CAE được dùng cách chấm điểm mới theo từng trường HTTP (thêm 6 tham số), CNN-AE và LSTM-AE dùng cách cũ. Trong Ablation, nơi CNN-AE được chấm cùng kiểu, AUROC của nó là 0,905 thay vì 0,878 ở bảng RQ1 (hai bản còn khác đường huấn luyện, nên đây là dấu hiệu chứ chưa phải phép đo sạch). MSLG-CAE (0,989) nhiều khả năng vẫn thắng, nhưng phải chấm cả ba mô hình cùng một kiểu thì mới kết luận được.
2. 🔴 **Notebook tách từ bản code cũ** nên chốt ngưỡng không có ràng buộc FPR: LOF có FPR = 100%, One-Class SVM 92%. Cần chốt lại theo FPR ≤ 10%; nếu có điểm thô thì không phải huấn luyện lại.
3. 🟡 Kích thước mô hình và giới hạn epoch khác bên SR-BH (ví dụ MSLG-CAE 224 kênh thay vì 256; 50 epoch thay vì 30). Nên gộp về một notebook có biến chọn bộ dữ liệu để hai bên cùng một quy trình.

---

<a id="dotre"></a>
### 7. Độ trễ và VRAM trên RTX 4060

SV1 đã đưa module đo của SV2 (Tuần 9) vào notebook. Kết quả trên RTX 4060, mean ± std qua 5 split, đặt cạnh số SV2 đo riêng trên Tesla T4 ở Tuần 8:

| Mô hình | Batch 1, RTX 4060 (ms/request) | Batch 1, T4 | Batch 256, RTX 4060 (ms/mẫu) | Batch 256, T4 | VRAM đỉnh batch 256 (4060 / T4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MSLG-CAE | 1,43 ± 0,63 | 1,77 | 0,0420 | 0,084 | 263 / 186 MB |
| CNN-AE | 0,88 ± 0,22 | 0,77 | 0,0418 | 0,081 | 263 / 181 MB |
| LSTM-AE | 1,10 ± 0,11 | 1,37 | 0,0568 | 0,051 | 724 / 669 MB |

- **Thứ hạng tốc độ ở batch lớn phụ thuộc GPU.** Trên T4, LSTM-AE nhanh nhất ở batch 256; trên RTX 4060, MSLG-CAE lại nhanh hơn LSTM-AE (0,042 so với 0,057 ms/mẫu). Không nên đưa ra kết luận chung về tốc độ.
- **Lợi thế bộ nhớ thì nhất quán:** LSTM-AE cần gấp 2,8 lần (4060) đến 3,6 lần (T4) VRAM của MSLG-CAE ở batch 256. Đây vẫn là luận cứ triển khai vững nhất.
- **Số đo batch 1 của MSLG-CAE trên RTX 4060 còn nhiễu:** dao động từ 0,66 đến 2,41 ms giữa các split (std bằng 44% trung bình), trong khi LSTM-AE chỉ dao động 10%. Chưa nên dùng con số này để xếp hạng.
- VRAM đo trong notebook cao hơn bản đo riêng trên T4 khoảng 55–80 MB ở cả hai cỡ batch và cả ba mô hình. Khả năng là do tensor còn tồn trong phiên notebook được tính chung vào đỉnh bộ nhớ; chưa kiểm chứng.

---

<a id="chaytiep"></a>
### 8. Chạy tiếp trên Colab và tốc độ trên CPU

**Chạy tiếp khi Colab bị ngắt.** Vòng 5 split trên T4 mất hơn 6 tiếng và hay bị ngắt; notebook cũ đặt thư mục kết quả theo giờ chạy nên không chạy tiếp được. Module [chay_tiep.py](../../../src/python/week10/chay_tiep.py) lưu trọn kết quả từng split, chạy lại thì nạp và bỏ qua phần đã xong, và chặn chạy tiếp nếu cấu hình đã đổi. Hướng dẫn bốn chỗ sửa notebook: [huong_dan_chay_tiep_colab.md](huong_dan_chay_tiep_colab.md). Đã kiểm chứng trên bản sao của cả hai phiên bản notebook: bị ngắt hai lần rồi chạy tiếp cho 9/9 đầu ra khớp tuyệt đối với chạy liền mạch.

**Tốc độ trên CPU** ([toc_do_cpu.py](../../../src/python/week10/toc_do_cpu.py), laptop i7-8550U, đang chạy pin):

| Mô hình | Một epoch | Số epoch thực chạy | Một split |
| :--- | :---: | :---: | :---: |
| MSLG-CAE | 15 phút | 42 | ≈ 11 giờ |
| CNN-AE | 9 phút | 15 | ≈ 2 giờ |
| LSTM-AE | 34 phút | 30 | ≈ 17 giờ |

Tổng khoảng **30 giờ một split**, tức hơn 6 ngày cho 5 split. Con số dao động ±20% giữa các lần đo và phụ thuộc nguồn điện (chạy pin chậm hơn), nhưng kết luận không đổi: **laptop chỉ nên chạy phần nhẹ để đối chiếu** — chia dữ liệu và ba baseline cổ điển, đúng phần đã cho kết quả trùng khít ở Mục 3 — còn mô hình học sâu chạy trên GPU.

---

<a id="ruiro"></a>
### 9. Tiến độ và rủi ro

**Tiến độ.** Chấm theo tám giai đoạn của kế hoạch, lấy số tuần làm trọng số, đồ án đang ở khoảng **60–65%** khi thời gian đi được một nửa. Thực nghiệm đúng tiến độ (Ablation và phân tích theo loại tấn công làm trước), phần viết đi trước khoảng năm tuần (đã có nháp Chương 1–4). Đây là ước lượng, không phải số đo.

**Ba rủi ro lớn**, đều thuộc về quy trình chứ không thuộc về kết quả:

1. **Quy trình thí nghiệm chưa đóng băng.** Hai bộ dữ liệu đang chạy hai bản code khác nhau; giới hạn epoch, dữ liệu huấn luyện của baseline và cách chấm điểm còn thay đổi giữa các lượt. Nguy cơ là bảng cuối trong Chương 4 trộn số của nhiều quy trình.
2. **So sánh với baseline dễ bị chất vấn.** Mô hình đề xuất được tinh chỉnh ở nhiều khâu hơn baseline (cách chấm điểm, số epoch, dữ liệu huấn luyện). Mục 2, 3 và 6 đã đo được ba trường hợp cụ thể.
3. **Câu chuyện lệch khỏi tên mô hình.** Trên cả hai bộ dữ liệu, Multi-Scale và Gate không đóng góp đo được; thứ tạo ra cải thiện là L_con. Cần GVHD định hướng cách trình bày trước khi viết bản cuối.

---

<a id="dinhchinh"></a>
### 10. Đính chính

Các nhận định SV2 đưa ra trong tuần đã sai và đã được sửa:

1. **Fine-tune "gộp" cả việc đổi cách chấm điểm** (log và báo cáo Tuần 9, bản nháp): sai. Ở bản code khi đó, mô hình nền vốn đã được chấm bằng công thức của giai đoạn fine-tune. Đã sửa trong log Tuần 9 trước khi nộp báo cáo.
2. **"Code trên máy SV1 khác code trên git vì còn QuantileTransformer"**: sai. SV1 bỏ QuantileTransformer ở Isolation Forest và bản trên git đã bỏ; phần còn lại thuộc One-Class SVM, một chỗ dùng khác.
3. **"Denoising không giúp CNN-AE"** (thí nghiệm rút gọn Tuần 8): không đứng vững ở quy mô đầy đủ — xem Mục 2.
4. **Hai cách diễn giải sai khi trao đổi trong tuần**, đã viết lại đúng ở Mục 2 và 3: (a) nói "một nửa mức tăng khoảng cách với LSTM-AE là do nó bị cắt epoch" — đúng ra là *gần như toàn bộ* mức tăng; (b) nói "2/3 khoảng cách 3,2 điểm với One-Class SVM là do baseline học ít dữ liệu" — sai, vì 3,2 điểm là số đo khi OCSVM còn học trên toàn bộ; đúng ra là khoảng cách phình từ 3,2 lên 5,2 điểm, và khoảng 39% của con số 5,2 là do thiếu dữ liệu.

Bài học lặp lại lần thứ ba: kết quả rút gọn chỉ dùng để loại trừ hoặc chọn hướng thử, không dùng để kết luận.

---

<a id="tuantoi"></a>
### 11. Việc tuần tới

- Xin SV1 **thư mục kết quả của lượt 9/10** (CSV và điểm thô) để thay cho số trích từ notebook, và điểm thô của lượt CSIC 2010 để chốt lại ngưỡng theo FPR ≤ 10%.
- Đề nghị SV1 hai sửa đổi trước lượt chốt: LSTM-AE về 50 epoch, One-Class SVM học trên toàn bộ dữ liệu. Khi có lượt mới, chạy lại `rq1_va_ablation.py` là mọi bảng tự cập nhật.
- Cùng SV1 viết một trang **quy trình chốt** dùng chung cho hai bộ dữ liệu.
- Theo kế hoạch Tuần 11: Ablation và H1/H2 đã xong sớm ở Mục 5; chuyển sang chuẩn bị phần Tuần 12 của SV2 (trích mẫu False Positive / False Negative và phân tích nguyên nhân).
- Hỏi GVHD về cách định vị mô hình.
