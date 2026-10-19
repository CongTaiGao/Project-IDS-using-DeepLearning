---
## *Tuần 11 (12/10 - 18/10/2026): Chuẩn bị lượt chạy chốt, biểu đồ mật độ cho RQ3 và bổ sung nghiên cứu liên quan*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 12/10 - 18/10/2026, nội dung là **Tuần 11 của kế hoạch** (lùi một tuần do nghỉ lễ 2/9).*

Mã nguồn: [src/python/week11/](../../../src/python/week11/)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch Tuần 11 — phần SV2:** chạy 3 seed cho Cấu hình 3 (+Consistency Loss) và Cấu hình 4 (+Adaptive), lập bảng Ablation đủ Precision/Recall/F1/F2 và kết luận rõ về hai giả thuyết H1/H2.

**Thực tế:** bảng Ablation và kết luận H1/H2 đã làm **sớm từ tuần 10** (bản nháp trên nhánh `test`, mục 7 bên dưới). Tuần này có ba việc phát sinh làm thay đổi trọng tâm:

1. SV1 thử ba kịch bản cấu hình mới, đổi nhiều thứ cùng lúc (bỏ fine-tune, đổi mức FPR, đổi cách chọn checkpoint, giảm dữ liệu Train).
2. GVHD đổi **tên và mô tả đề tài chính thức** trên elit, và gửi mail chung (15/10) yêu cầu so sánh với baseline và SOTA, bổ sung nghiên cứu liên quan, viết paper hội nghị.
3. Vì vậy cần **chốt quy trình** trước khi chạy lượt chính thức.

Phần việc SV2 trong tuần, theo đó: chấm lại các kịch bản của SV1 trên cùng thước đo; chẩn đoán cách chọn checkpoint; soạn quy trình chốt; làm trước **biểu đồ mật độ anomaly score** (kế hoạch Tuần 13, nay là yêu cầu chính thức của RQ3); bổ sung **nghiên cứu liên quan** theo mail GVHD.

---

## DANH MỤC

### 1. [Đề tài chính thức và những gì nó chốt hộ nhóm](#detai)
### 2. [Chấm lại ba kịch bản của SV1 trên cùng một thước đo](#bakichban)
### 3. [Chọn checkpoint: dừng sớm theo CE có giữ lại bản tệ không](#checkpoint)
### 4. [Quy trình chốt cho lượt chạy chính thức](#quytrinh)
### 5. [RQ3: biểu đồ mật độ anomaly score](#kde)
### 6. [Bổ sung nghiên cứu liên quan](#relatedwork)
### 7. [Bảng Ablation và H1/H2 (đã làm trước)](#ablation)
### 8. [Đính chính](#dinhchinh)
### 9. [Việc tuần tới](#tuantoi)

---

<a id="detai"></a>
### 1. Đề tài chính thức và những gì nó chốt hộ nhóm

Tên chính thức trên elit: ***Phát triển hệ thống phát hiện truy vấn Web bất thường bằng Mạng tự mã hóa Nhất quán Biểu diễn Ẩn*** (*Development of Web Query Anomaly Detection System Using Latent-Consistent Autoencoder*).

Mô tả đặt đề tài là *"kiểm tra liệu biểu diễn đa tỉ lệ, cơ chế điều tiết đặc trưng ẩn và hàm mất mát kết hợp có cải thiện kết quả phát hiện hay không"*. Với cách đặt vấn đề này, kết quả "Multi-Scale và Gate không cải thiện, Latent Consistency Loss có cải thiện" là một câu trả lời hợp lệ.

| Câu hỏi đang vướng | Mô tả chính thức | Kết luận |
| :--- | :--- | :--- |
| Mô hình chính | Loss tái tạo + L_con + điều chuẩn gate; Adaptive *"được thử nghiệm"* | Mô hình chính là **C3**; Adaptive chỉ trong Ablation |
| Fine-tune | Không nhắc tới | Không thuộc phương pháp chính |
| Baseline | LSTM-AE, Isolation Forest, One-Class SVM, LOF | 4 baseline bắt buộc; CNN-AE giữ trong Ablation |
| Phạm vi dữ liệu | SR-BH 2020 | CSIC 2010 nằm ngoài phạm vi |
| Chỉ số | Trên **Validation và Test** | Bảng chính cần thêm cột Validation |
| RQ3 | Biểu đồ giảm chiều **và** biểu đồ mật độ | Biểu đồ mật độ là phần của SV2 (mục 5) |

---

<a id="bakichban"></a>
### 2. Chấm lại ba kịch bản của SV1 trên cùng một thước đo

Script: [so_ba_kich_ban_sv1.py](../../../src/python/week11/so_ba_kich_ban_sv1.py), đọc điểm thô SV1 đẩy ở `docs/logs/week10/results/sv1_results/`, chấm cả ba kịch bản bằng đúng hàm `eval_t` của notebook.

SV1 báo cáo kịch bản 1 ở FPR ≤ 10%, kịch bản 2–3 ở FPR ≤ 12,2%, nên không so thẳng được. Chấm lại cả ba ở **FPR ≤ 10%**, ΔRecall của MSLG-CAE so với từng baseline trên Test (5 split, ghép cặp):

| So với | KB1: có fine-tune, chọn theo Val CE | KB2: bỏ fine-tune, chọn theo Val AUROC | KB3: như KB2, Train 25% |
| :--- | :---: | :---: | :---: |
| LSTM-AE | +0,0141 (5/5), p = 0,12 | −0,0108 (1/5), p = 0,09 | **−0,0294 (0/5), p = 0,0015** |
| Isolation Forest | **+0,0211**, p = 0,001 | +0,0037 (4/5), p = 0,46 | **−0,0429 (0/5), p < 0,001** |
| One-Class SVM | **+0,0524**, p < 0,001 | **+0,0148**, p = 0,014 | +0,0060, p = 0,22 |
| LOF | **+0,0596**, p < 0,001 | **+0,0422**, p < 0,001 | **+0,1856**, p < 0,001 |
| CNN-AE | **+0,0851**, p < 0,001 | **+0,0459**, p = 0,004 | **+0,0424**, p = 0,005 |

Ba điều rút ra:

1. **So với LSTM-AE thì hoà ở cả KB1 lẫn KB2**, chỉ đổi chiều. KB2 khác KB1 không chỉ ở fine-tune mà còn ở cách chọn checkpoint và cách dựng bộ ký tự, nên không gán toàn bộ chênh lệch cho fine-tune được.
2. **Mức FPR 12,2% không làm kết quả đẹp hơn**: ở KB2, so với LSTM-AE thì từ "hoà, nghiêng về kém" (p = 0,09) thành "kém có ý nghĩa" (p = 0,015). Xem đính chính ở mục 8.
3. **KB3 (Train 25%) lẫn hai nguyên nhân.** Trong log của KB3, cả 15/15 lần huấn luyện đạt đỉnh Val AUROC ở epoch 27–30 trên trần 30, tức chưa học xong. Ít dữ liệu đồng nghĩa ít bước cập nhật hơn khoảng 2,8 lần, nên chưa tách được "mô hình cần nhiều dữ liệu" với "mô hình chưa được huấn luyện đủ".

Hai sửa đổi của SV1 trong KB2 đúng hướng: **One-Class SVM học lại trên toàn bộ dữ liệu**, và **bộ ký tự chỉ lấy từ Train** (bộ ký tự còn 57, không còn rò rỉ ký tự từ Validation/Test). Điểm thô của cả ba kịch bản khớp nhãn theo id với dữ liệu trên máy SV2 (0 mẫu lệch), nên thứ tự dòng không đổi giữa các bản tiền xử lý.

---

<a id="checkpoint"></a>
### 3. Chọn checkpoint: dừng sớm theo CE có giữ lại bản tệ không

SV1 nêu nghi ngờ: dừng sớm theo Val CE có thể giữ lại một epoch tệ. Đối chiếu log huấn luyện:

**Có thật, nhưng nguyên nhân là kiên nhẫn quá ngắn.** Ở lượt trước, CNN-AE (patience 6):

| Split | Dừng ở epoch | Checkpoint giữ lại | AUROC Test |
| :---: | :---: | :---: | :---: |
| 1 | 12 | 6 | 0,938 |
| 2 | 12 | 6 | 0,935 |
| 3 | 32 | 26 | 0,944 |
| 4 | 45 | 39 | 0,947 |
| 5 | 50 | 49 | 0,951 |

Hai seed dừng sớm nhất là hai seed tệ nhất. Val CE vọt lên sau epoch 6 rồi hồi lại chậm, nhưng patience 6 không đủ chờ. Còn ở lượt 9/10, MSLG-CAE và LSTM-AE được CE chọn ở epoch 25–30, gần như epoch cuối.

~~**Trần 30 epoch đang cắt các mô hình mạnh nhất.**~~ Log KB2 cho thấy Val AUROC của MSLG-CAE đạt đỉnh ở epoch 29, 19, 29, 30, 26 và của LSTM-AE ở 30, 22, 27, 29, 30.

> **Đính chính 19/10:** đọc "đỉnh sát epoch 30" thành "đang bị cắt" là **sai**. Lượt chạy GK_01 của SV1 (trần 50 epoch, có lịch sử từng epoch) cho thấy với MSLG-CAE, loss benign vẫn giảm tới epoch 42–50 nhưng Val AUROC đạt đỉnh quanh epoch 26–33 rồi đi xuống; chọn checkpoint ở trần 50 làm Val AUROC kém trần 30 ở 5/5 split (trung bình −0,0090), và trên Test C3 trần 30 đạt Recall 0,949 so với 0,929 ở trần 50. LSTM-AE chỉ hơn +0,0010 Val AUROC khi cho 50 epoch; CNN-AE luôn dừng trước epoch 25. Xem log Tuần 12 và `src/python/week12/so_30_50_epoch.py`.

SV2 đã viết sẵn công cụ đo đầy đủ ([cell_chan_doan_epoch.py](../../../src/python/week11/cell_chan_doan_epoch.py) và [doc_chan_doan_epoch.py](../../../src/python/week11/doc_chan_doan_epoch.py)): chạy đủ 50 epoch, ghi Val CE và Val AUROC từng epoch, rồi so 7 quy tắc chọn checkpoint. Hàm mô phỏng dừng sớm khớp 30/30 lần huấn luyện thật trong log. Sau đó mới thấy code KB2 của SV1 **đã lưu sẵn** lịch sử từng epoch trong file checkpoint, nên chỉ cần SV1 xuất lịch sử đó ra là đủ, không cần chạy công cụ này.

Kết quả: SV1 đã chuyển sang chọn checkpoint **theo loss trên mẫu benign** (không dùng nhãn tấn công), khớp với mô tả chính thức.

---

<a id="quytrinh"></a>
### 4. Quy trình chốt cho lượt chạy chính thức

Tài liệu: [docs/notes/2026-10-16_quy_trinh_chot.md](../../notes/2026-10-16_quy_trinh_chot.md), căn cứ mô tả đề tài chính thức. Mỗi mục có trạng thái: đã thống nhất / đề xuất chờ SV1 / chờ thầy.

Đã thống nhất: FPR ≤ 10%; chọn checkpoint theo loss trên mẫu benign; mô hình chính C3; One-Class SVM học toàn bộ; bộ ký tự chỉ từ Train; cùng cấu hình cho RQ1 và RQ2; báo cáo chỉ số trên cả Validation và Test.

Đề xuất chờ SV1: ~~trần **50** epoch cho mọi mô hình học sâu~~ (đính chính 19/10: nên là **30**, xem mục 3); chờ **10** epoch trước khi dừng sớm; Ablation chạy đủ **5** split; quy ước *p ≥ 0,05 thì gọi là hoà*; lưu **điểm thô của mọi cấu hình Ablation** (để mục 5 làm được đúng như kế hoạch).

---

<a id="kde"></a>
### 5. RQ3: biểu đồ mật độ anomaly score

Script: [kde_anomaly_score.py](../../../src/python/week11/kde_anomaly_score.py). Dữ liệu: điểm thô KB2 của SV1 (bỏ fine-tune, gần mô tả chính thức nhất), split 1. Khi có lượt chạy chốt chỉ cần truyền thư mục mới vào.

Mỗi mô hình có thang điểm riêng và đuôi rất dài (LOF có điểm tới 10¹³), nên điểm được chuẩn hoá theo mẫu benign của Validation rồi đưa về thang log có dấu. Hai bước đều đơn điệu nên không đổi AUROC hay Recall. Mức tách được đo bằng **hệ số chồng lấn OVL** (0 là tách hẳn, 1 là trùng hoàn toàn).

![KDE theo mô hình](images/sv2_week11_kde_theo_mo_hinh.png)

| Mô hình | AUROC | OVL | Recall tại FPR ≤ 10% |
| :--- | :---: | :---: | :---: |
| LSTM-AE | 0,9849 | **0,131** | 0,972 |
| One-Class SVM | 0,9655 | 0,143 | 0,938 |
| Isolation Forest | 0,9809 | 0,145 | 0,947 |
| MSLG-CAE | 0,9807 | 0,146 | 0,957 |
| CNN-AE | 0,9653 | 0,188 | 0,912 |
| LOF | 0,9392 | 0,205 | 0,909 |

Sau khi đưa về thang log, OVL xếp hạng gần khớp AUROC: LSTM-AE chồng lấn ít nhất, LOF nhiều nhất. Với MSLG-CAE, phần lớn mẫu tấn công tách hẳn khỏi benign (đỉnh mật độ ở xa ngưỡng), phần chồng lấn tập trung ở một "vai" nhỏ của lớp tấn công nằm sát ngưỡng.

**Tách lớp Normal theo payload** (bộ chữ ký thận trọng từ phân tích nhãn ở nhánh `test`):

![KDE MSLG-CAE theo nhóm](images/sv2_week11_kde_mslg_theo_nhom.png)

| Nhóm (Test, split 1) | Số mẫu | Trung vị điểm (chuẩn hoá) | Tỉ lệ vượt ngưỡng |
| :--- | ---: | :---: | :---: |
| Normal, URL sạch | 6.373 | +0,27 | 16,1% |
| **Normal, URL có payload** | 6.391 | **−0,14** | **4,1%** |
| Attack | 39.748 | +53,32 | 95,7% |

Nhóm Normal có payload tấn công được mô hình chấm **còn "bình thường" hơn** nhóm Normal sạch. Điều này khớp với việc khoảng một nửa tập Train "chỉ gồm benign" là các request mang payload: mô hình đã học coi chúng là bình thường. Đây là bằng chứng trực quan cho phần giới hạn về nhãn, và cũng giải thích một phần vì sao biểu đồ giảm chiều của SV1 vẫn chồng lấn.

**Giới hạn:** kế hoạch muốn so "loss thuần" với "loss kết hợp" (C1 và C3 của Ablation), nhưng điểm thô Ablation chưa được lưu. Tạm thời CNN-AE (chỉ loss tái tạo) được đặt cạnh MSLG-CAE (loss kết hợp). Quy trình chốt đã yêu cầu lưu điểm thô Ablation để làm đúng phép so sánh này.

---

<a id="relatedwork"></a>
### 6. Bổ sung nghiên cứu liên quan

Theo mail GVHD: *"mỗi đề tài chọn 3 mục cho Related work, mỗi mục ít nhất 5–7 bài"*. Bản LaTeX hiện có đủ 3 mục nhưng mới có 3, 4 và 2 bài.

Tài liệu đề xuất: [docs/report/related_work_de_xuat.md](../../report/related_work_de_xuat.md), BibTeX: [docs/report/tai_lieu_bo_sung.bib](../../report/tai_lieu_bo_sung.bib) (23 mục, không trùng khoá với 21 mục đã có).

| Mục | Đang có | Đề xuất thêm | Sau khi thêm |
| :--- | :---: | :---: | :---: |
| Phát hiện bất thường trên truy vấn Web | 3 | 10 | 13 |
| Biểu diễn đa tỉ lệ và điều tiết không gian ẩn | 4 | 5 | 9 |
| Tính nhất quán và cân bằng hàm mất mát | 2 | 8 | 10 |

Mọi bài đều được đối chiếu tên và tác giả với Crossref, arXiv, trang ICML hoặc trang đầu bản PDF; bài nào nơi đăng chưa đối chiếu được có ghi chú trong file `.bib`. Ba bài đáng chú ý:

- **Rifai và cộng sự (ICML 2011), Contractive Auto-Encoders**: tiền thân gần nhất của Latent Consistency Loss — phạt độ nhạy của biểu diễn ẩn theo đầu vào.
- **Mac và cộng sự (SoICT 2018)**: autoencoder trên HTTP thô, có kết quả công bố trên CSIC 2010 — mốc so sánh SOTA khả dĩ.
- **Osama và cộng sự (arXiv 2025), WAMM**: một nhóm độc lập cũng phải khử trùng lặp và gán nhãn lại SR-BH 2020 — hỗ trợ phát hiện của nhóm về nhãn Normal.

Về **so sánh với SOTA**: các kết quả đã công bố trên SR-BH 2020 đều là học có giám sát, phân loại nhiều lớp, nên không xếp hạng chung với đề tài (học chỉ từ truy vấn bình thường) được. Đề xuất trình bày thành một bảng "kết quả đã công bố" có cột thiết lập riêng.

---

<a id="ablation"></a>
### 7. Bảng Ablation và H1/H2 (đã làm trước)

Bản nháp trên nhánh `test`, [src/snapshots/week11/sv2/](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/tree/test/src/snapshots/week11/sv2), số liệu lượt 9/10, có sẵn bảng LaTeX. Kết luận:

- **H1** (Gate làm Recall giảm dù Precision có thể tăng): **dữ liệu không ủng hộ**. Thêm Gate, Recall +0,0032 (p = 0,64), Precision +0,0006 (p = 0,37).
- **H2** (L_con bù lại trade-off ở H1): phát biểu gốc không còn đối tượng vì H1 không xảy ra. Tác dụng đo được của L_con: Recall **+0,0501** ở cùng mức báo động giả (3/3 split, p = 0,003), AUROC +0,0176 (p = 0,001).

Bảng chính thức sẽ chạy lại từ lượt chốt.

---

<a id="dinhchinh"></a>
### 8. Đính chính

1. **Về mức FPR 12,2%.** Khi SV1 mới báo đổi mức FPR (chưa có số liệu kịch bản 2), SV2 tính trên điểm thô lượt cũ và cho rằng đổi sang 12,2% "biến trận thua Isolation Forest thành hoà", tức có vẻ như chọn ngưỡng cho đẹp số. **Sai**: trên số liệu thật của KB2, so với Isolation Forest thì hoà ở cả hai mức, còn so với LSTM-AE thì mức 12,2% còn làm kết quả xấu hơn (mục 2). SV2 vẫn đề xuất giữ 10% vì là số tròn, đã thống nhất từ trước và dễ giải thích.
2. **Công cụ chẩn đoán checkpoint** (mục 3) được viết trước khi biết code KB2 của SV1 đã lưu sẵn lịch sử từng epoch. Công cụ vẫn dùng được nếu muốn xem quá epoch 30, nhưng không cần cho câu hỏi hiện tại.

---

<a id="tuantoi"></a>
### 9. Việc tuần tới

- Cùng SV1 duyệt xong các mục 🟡 của quy trình chốt, rồi chạy lượt chính thức đúng một lần; SV1 đẩy toàn bộ thư mục kết quả, gồm cả điểm thô Ablation.
- Chạy lại toàn bộ phân tích từ điểm thô lượt chốt: bảng RQ1 (thêm cột Validation), bảng Ablation và LaTeX, phân tích mẫu đoán sai (Tuần 12), biểu đồ mật độ C1 với C3 (Tuần 13).
- Viết các mục nghiên cứu liên quan vào Chương 2 theo tài liệu đề xuất; đọc kỹ từng bài trước khi viết câu khẳng định.
- Chuẩn bị dàn ý paper hội nghị khoa khi GVHD gửi template Overleaf.
- Đổi tên đề tài ở báo cáo tuần và trang bìa LaTeX theo tên chính thức.
