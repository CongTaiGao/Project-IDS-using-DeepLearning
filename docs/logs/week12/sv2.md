---
## *Tuần 12 (19/10 - 25/10/2026): RQ3 mật độ anomaly score theo hàm mất mát, bảng RQ1 chính thức ở trần 30 epoch, và chuẩn bị so sánh SOTA*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 19/10 - 25/10/2026, nội dung là **Tuần 12 của nhóm**, tương ứng dòng **Tuần 13** trong file kế hoạch (lùi một tuần do nghỉ lễ 2/9).*

Mã nguồn: [src/python/week12/](../../../src/python/week12/) · bản nháp mô hình SOTA trên nhánh `test`: `src/snapshots/week12/sv2/`

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch (dòng Tuần 13), phần SV2:** *"Vẽ đồ thị phân bố Loss (KDE Plot) so sánh khả năng phân tách Anomaly Score giữa MSE Loss thuần vs Composite Loss."* SV1 làm t-SNE trên không gian ẩn.

**Thực tế:** đã làm đúng việc kế hoạch (mục 3) trên điểm thô Ablation của lượt GK_01 mà SV1 đẩy lên ngày 19/10. Ngoài ra có hai việc phát sinh:

1. SV1 hỏi nên chạy baseline với trần 30 hay 50 epoch (mục 2).
2. Mail mới nhất của GVHD (sau mail 15/10; viết paper trên Overleaf, 12–15 trang) nêu *"cái thiếu lớn nhất là so sánh với baseline/SOTA, các em chạy bổ sung thí nghiệm"*. SV2 khảo sát, chọn phương pháp, tái lập và viết code (mục 6).

Hai lượt chạy của SV1 dùng trong log:
- **GK_01** (19/10, `docs/logs/week11/results/sv1_results/results_w11_GK_01/`): RQ1 trần 50 epoch, Ablation trần 30 epoch (3 split). Dùng cho câu hỏi trần epoch (mục 2) và Ablation/KDE (mục 3).
- **GK_02** (20/10, `docs/logs/week11/results/sv1_results/results_w11_GK_02/`): RQ1 chạy lại ở **trần 30** cho cả ba mô hình học sâu theo quy trình chốt. Đây là bảng RQ1 chính thức (mục 2.2, 4, 5).

---

## DANH MỤC

### 1. [Tóm tắt](#tomtat)
### 2. [Trần epoch 30 và bảng RQ1 chính thức (GK_02)](#epoch)
### 3. [RQ3: mật độ anomaly score, loss thuần với loss kết hợp](#kde)
### 4. [Recall ở nhiều mức báo động giả](#nhieufpr)
### 5. [Phân tích mẫu đoán sai trên lượt GK_02](#fpfn)
### 6. [So sánh với các phương pháp đối chứng: Deep SVDD, MemAE, NeuTraL AD](#sota)
### 7. [Bổ sung báo cáo giữa kỳ](#baocao)
### 8. [Đính chính](#dinhchinh)
### 9. [Việc tuần tới](#tuantoi)

---

<a id="tomtat"></a>
### 1. Tóm tắt

| Việc | Kết quả chính |
|---|---|
| Trần epoch | Trần 50 kém trần 30 ở 5/5 split với MSLG-CAE; chốt **30** cho cả ba mô hình học sâu |
| RQ1 chính thức (GK_02) | MSLG-CAE Recall Test 0,948: **hơn** One-Class SVM, LOF, CNN-AE; **hoà** Isolation Forest và LSTM-AE về Recall/F1; **kém** LSTM-AE về AUROC (−0,005, p = 0,003). Điểm thô MSLG-CAE trùng tuyệt đối C3 của Ablation |
| RQ3 (kế hoạch) | Loss kết hợp làm hai lớp **chồng lấn ít hơn**: OVL 0,208 → 0,154 (3/3 split, p = 0,027). Lợi ích nằm ở các mẫu sát ngưỡng |
| Nhiều mức FPR | Thứ hạng đổi theo mức FPR: ở FPR 1% MSLG-CAE vượt Isolation Forest rõ (0,774 so với 0,736), ở 5% thì thua |
| Mẫu đoán sai | MSLG-CAE vẫn tốt nhất ở Path Traversal; vấn đề nhãn Normal-có-payload vẫn nguyên |
| Đối chứng | Không bài phát hiện tấn công Web nào công bố code; chọn **Deep SVDD**, **MemAE** và **NeuTraL AD** (có code chính thức). Tái lập: Deep SVDD đạt ở 2/3 lớp MNIST; NeuTraL AD đạt (NATOPS 95,08 so với 94,5; Racket Sports 87,92 so với 86,5). Lượt GPU 5 split (mục 6.5): MSLG-CAE **hơn** Deep SVDD (Recall +0,155, Holm p = 0,003); **hoà** MemAE (+0,226 ở 5/5 split nhưng split 4 không học, Holm p = 0,315); NeuTraL AD **suy biến** (loss chạm đáy lý thuyết DCL) ở cả cấu hình residual lẫn mul |
| Báo cáo giữa kỳ | Bổ sung 4.4 (kiểm định, mức báo nhầm, loại tấn công, nhãn lớp thường, chi phí) và 4.5 (RQ3); rồi 2.5, 3.6.4, 4.2.3 (đối chứng), 5.3 vào bản `Baocao_SV2_bo_sung.docx` (76 trang) |

---

<a id="epoch"></a>
### 2. Trần epoch 30 và bảng RQ1 chính thức (GK_02)

#### 2.1. Vì sao 30 chứ không phải 50

SV1 hỏi (19/10): baseline nên chạy trần 30 hay 50 epoch. Lượt GK_01 có bảng RQ1 ở trần 50 và Ablation ở trần 30, cùng seed, cùng patience 10, cùng cách chọn checkpoint. Cấu hình C3 của Ablation khác MSLG-CAE của RQ1 **đúng một điểm** là trần epoch, và 30 epoch đầu của hai lượt trùng khít (Val Total lệch 0).

Script: [so_30_50_epoch.py](../../../src/python/week12/so_30_50_epoch.py) · kết quả: [so_30_50_epoch.json](../../../src/python/week12/ket_qua/so_30_50_epoch.json)

**Mô phỏng trần 30 trên lịch sử lượt 50 epoch** (chọn checkpoint theo loss benign, patience 10):

| Mô hình | Số split giữ checkpoint sau epoch 30 | ΔVal AUROC (trần 50 trừ trần 30) |
|---|:---:|:---:|
| MSLG-CAE | 5/5 | **−0,0090** (từ −0,0140 tới −0,0017) |
| LSTM-AE | 4/5 | +0,0010 |
| CNN-AE | 0/5 | 0 (luôn dừng trước epoch 25) |

**Trên Test** (3 split chung): AUROC 0,9787 → 0,9714 và Recall tại FPR ≤ 10% 0,9492 → 0,9293 khi tăng trần từ 30 lên 50 (0/3 split tăng).

Với MSLG-CAE, loss benign vẫn giảm tới epoch 42–50 nên checkpoint bị giữ ở cuối, trong khi Val AUROC đạt đỉnh ở epoch 26–33 rồi giảm: dấu hiệu autoencoder tái tạo tốt lên cả request tấn công (over-generalization, đúng vấn đề MemAE đặt ra). **Chốt trần 30 cho cả ba mô hình học sâu**; MSLG-CAE trong RQ1 khi đó trùng cấu hình C3 của Ablation. Bản quy trình chốt đã cập nhật (`docs/notes/2026-10-16_quy_trinh_chot.md`).

#### 2.2. Bảng RQ1 chính thức: lượt GK_02, trần 30 epoch

SV1 chạy lại RQ1 ngày 20/10 (GPU RTX 4060, trần 30, patience 10, checkpoint theo loss benign, FPR ≤ 10%). Script: [bang_rq1.py](../../../src/python/week12/bang_rq1.py) · kết quả: [bang_rq1.json](../../../src/python/week12/ket_qua/bang_rq1.json)

**Kiểm tra tái lập:** ở 3 split chung, điểm thô MSLG-CAE của GK_02 **trùng tuyệt đối** điểm thô cấu hình C3 Ablation của GK_01 (cùng id, lệch tối đa 0,0). Tức bảng RQ1 và bảng Ablation dùng đúng một mô hình, và lượt chạy tái lập được chính xác. Recall Test 0,9483 cũng khớp ước lượng 0,949 ở mục 2.1.

| Mô hình (mean ± std, 5 split) | Recall Val | Recall Test | F1 Test | AUROC Test |
|---|:---:|:---:|:---:|:---:|
| LSTM-AE | 0,9575 ± 0,0081 | 0,9579 ± 0,0070 | 0,9624 | 0,9839 |
| **MSLG-CAE** | **0,9483 ± 0,0099** | **0,9483 ± 0,0091** | **0,9576** | **0,9788** |
| Isolation Forest | 0,9465 ± 0,0015 | 0,9470 ± 0,0017 | 0,9570 | 0,9797 |
| One-Class SVM | 0,9354 ± 0,0008 | 0,9360 ± 0,0022 | 0,9512 | 0,9647 |
| LOF | 0,9073 ± 0,0057 | 0,9085 ± 0,0048 | 0,9365 | 0,9403 |
| CNN-AE | 0,8774 ± 0,0059 | 0,8792 ± 0,0070 | 0,9197 | 0,9558 |

**MSLG-CAE so với từng baseline trên Test** (paired t-test 5 split; p < 0,05 mới gọi là hơn/kém):

| So với | Recall | AUROC |
|---|:---:|:---:|
| LSTM-AE | −0,0096 (1/5), p = 0,105 → hoà | −0,0050 (0/5), p = 0,003 → **kém** |
| Isolation Forest | +0,0013 (3/5), p = 0,782 → hoà | −0,0008 (2/5), p = 0,410 → hoà |
| One-Class SVM | +0,0123 (5/5), p = 0,027 → **hơn** | +0,0141 (5/5), p < 0,001 → **hơn** |
| LOF | +0,0398 (5/5), p < 0,001 → **hơn** | +0,0386 (5/5), p < 0,001 → **hơn** |
| CNN-AE | +0,0691 (5/5), p < 0,001 → **hơn** | +0,0230 (5/5), p = 0,001 → **hơn** |

Validation và Test gần như trùng nhau ở mọi mô hình (chênh Recall ≤ 0,0018), tức ngưỡng chọn trên Validation đem sang Test ổn định. So với GK_01 (trần 50), MSLG-CAE từ "kém LSTM-AE và Isolation Forest về Recall" thành "hoà" cả hai.

---

<a id="kde"></a>
### 3. RQ3: mật độ anomaly score, loss thuần với loss kết hợp

Script: [kde_loss_thuan_va_ket_hop.py](../../../src/python/week12/kde_loss_thuan_va_ket_hop.py) · kết quả: [kde_loss_thuan_va_ket_hop.json](../../../src/python/week12/ket_qua/kde_loss_thuan_va_ket_hop.json)

**Chọn cặp so sánh.** Loss tái tạo của nhóm là cross-entropy theo ký tự (không phải MSE), nên "loss thuần" là L_rec một mình. Cặp sạch nhất là **C2** (đa tỉ lệ + Gate, chỉ L_rec) với **C3** (cùng kiến trúc, L_rec + L_con + L_sparse): hai cấu hình chỉ khác nhau ở hàm mất mát. C1 vẽ kèm để tham khảo. Tuần 11 dự định so C1 với C3; C2 với C3 tốt hơn vì không lẫn tác dụng của Gate.

Điểm được chuẩn hoá theo benign Validation rồi đưa về thang log có dấu, đúng như script tuần 11 (hai bước đơn điệu, không đổi AUROC hay Recall). Độ chồng lấn đo bằng **OVL** = diện tích phần chung của hai đường mật độ (0 là tách hẳn, 1 là trùng hoàn toàn).

![KDE loss thuần và loss kết hợp](images/sv2_week12_kde_loss_thuan_ket_hop.png)

**Trung bình 3 split, tập Test:**

| Cấu hình | AUROC | OVL | Recall tại FPR ≤ 10% |
|---|:---:|:---:|:---:|
| C1 · đa tỉ lệ, L_rec | 0,9580 | 0,211 | 0,8841 |
| C2 · + Gate, L_rec (loss thuần) | 0,9597 | 0,208 | 0,8896 |
| **C3 · + Gate, L_rec + L_con + L_sparse (loss kết hợp)** | **0,9787** | **0,154** | **0,9492** |

**C3 so với C2:** OVL −0,054 (C3 tốt hơn 3/3 split, p = 0,027), AUROC +0,019 (3/3, p = 0,050), Recall +0,060 (3/3, p = 0,029).

**Lợi ích nằm ở đâu.** Khoảng cách giữa trung vị hai lớp lại *giảm nhẹ* (4,43 → 4,07 trên thang log, 0/3 split tăng). Tức loss kết hợp không đẩy cả khối tấn công ra xa hơn, mà kéo **đuôi dưới** của lớp tấn công qua ngưỡng và **thu gọn đuôi trên** của lớp benign. So với ngưỡng T* (thang log, trung bình 3 split):

| | C2 | C3 |
|---|:---:|:---:|
| Phân vị 5% của Attack | −0,66 | 0,00 |
| Phân vị 10% của Attack | −0,11 | +0,40 |
| Phân vị 95% của Benign | +0,82 | +0,62 |

Cả ba thay đổi đều theo hướng tốt ở 3/3 split (paired t-test p = 0,020; 0,045; 0,041).

Hình trên cho thấy cùng điều đó: ở C2 có một dải tấn công trải dài dưới ngưỡng; ở C3 dải này dồn lại thành một gò nhỏ ngay sau ngưỡng. Nói cách khác, L_con giúp nhiều nhất cho **các request tấn công khó**, nằm sát ranh giới.

**Tách lớp Normal theo payload** (split 1):

![C2 và C3 theo nhóm](images/sv2_week12_kde_c2_c3_theo_nhom.png)

| Nhóm (split 1) | n | C2: vượt ngưỡng | C3: vượt ngưỡng |
|---|---:|:---:|:---:|
| Normal, URL sạch | 6.373 | 17,3% | 16,5% |
| Normal, URL có payload | 6.391 | 3,8% | 3,8% |
| Attack | 39.748 | 91,0% | 95,6% |

Cả hai cấu hình đều coi nhóm Normal-có-payload là bình thường **hơn** Normal sạch. Loss kết hợp không đổi điều đó, vì đây là đặc điểm nhãn của bộ dữ liệu (log tuần 11, mục 5), không phải của hàm mất mát.

---

<a id="nhieufpr"></a>
### 4. Recall ở nhiều mức báo động giả

FPR ≤ 10% nghĩa là khoảng 1.276 báo động giả trên 12.764 request benign mỗi tập, cao nếu triển khai thật. Script tính thêm hai mức chặt hơn, cùng cách chọn ngưỡng trên Validation.

Script: [recall_nhieu_muc_fpr.py](../../../src/python/week12/recall_nhieu_muc_fpr.py) · kết quả: [GK_02](../../../src/python/week12/ket_qua/recall_nhieu_muc_fpr_results_w11_GK_02.json), [GK_01](../../../src/python/week12/ket_qua/recall_nhieu_muc_fpr_results_w11_GK_01.json) (Ablation)

| Mô hình (Test, 5 split, GK_02) | FPR ≤ 1% | FPR ≤ 5% | FPR ≤ 10% |
|---|:---:|:---:|:---:|
| One-Class SVM | 0,795 | 0,903 | 0,936 |
| LSTM-AE | 0,789 | 0,884 | 0,958 |
| **MSLG-CAE** | **0,774** | **0,878** | **0,948** |
| Isolation Forest | 0,736 | 0,896 | 0,947 |
| CNN-AE | 0,676 | 0,824 | 0,879 |
| LOF | 0,311 | 0,768 | 0,909 |

- **Thứ hạng đổi theo mức FPR.** Ở 1%, MSLG-CAE vượt Isolation Forest rõ (0,774 so với 0,736) và LOF sụp còn 0,311; ở 5% Isolation Forest và One-Class SVM lại vượt MSLG-CAE; ở 10% MSLG-CAE ngang Isolation Forest. Chỉ báo một mức FPR sẽ cho bức tranh lệch, nên bảng chính trong Chương 4 nên có cả ba cột.
- Trong Ablation (GK_01, 3 split), ở FPR 1% C4 (Adaptive) đạt 0,774, ngang C3 (0,772), dù ở 10% thua rõ (0,917 so với 0,949).
- Mấy con số trên chỉ là trung bình; chưa kiểm định ở mức 1% và 5%.

---

<a id="fpfn"></a>
### 5. Phân tích mẫu đoán sai trên lượt GK_02

Script phân tích FP/FN (nhánh `test`, `src/snapshots/week12/sv2/sv2_phan_tich_fp_fn.py`) trước đây chạy trên điểm thô lượt v0.2 (có fine-tune). Tuần này thêm tham số dòng lệnh để chạy trên lượt khác, rồi chạy trên GK_02 (bảng RQ1 chính thức). Kiểm tra khớp nhãn theo id giữa điểm thô và dữ liệu trên máy: khớp hoàn toàn. Kết quả: `src/snapshots/week12/sv2/ket_qua/phan_tich_fp_fn_results_w11_GK_02.json` (nhánh `test`).

MSLG-CAE mỗi split trung bình **1.279 ± 32 FP** và **2.053 ± 361 FN** trên khoảng 52.500 mẫu Test.

**Recall theo loại tấn công (Test, trung bình 5 split):**

| Loại (CAPEC) | n | MSLG-CAE | LSTM-AE | CNN-AE | Isolation Forest |
|---|---:|:---:|:---:|:---:|:---:|
| 88 - OS Command Injection | ≈ 493 | 0,749 | 0,803 | 0,548 | 0,697 |
| 272 - Protocol Manipulation | ≈ 583 | 0,753 | 0,812 | 0,690 | 0,631 |
| 66 - SQL Injection | ≈ 26.685 | 0,939 | 0,960 | 0,866 | 0,967 |
| **126 - Path Traversal** | ≈ 1.847 | **0,887** | 0,754 | 0,511 | 0,480 |
| Bảy loại còn lại | | ≥ 0,850 | | | |

- **MSLG-CAE vẫn tốt nhất ở Path Traversal**, hơn LSTM-AE 0,13 và hơn hai mô hình còn lại gần gấp đôi (như ở lượt v0.2). Nhưng khuôn FN gặp nhiều nhất của nó lại chính là Path Traversal **mã hoá URL** (`/blog/%2f..%2f..%2f..`; split 1: 107 trong 1.734 FN có dạng này, cả 107 mang nhãn Path Traversal): mô hình bắt tốt `../` dạng thường, còn dạng mã hoá thì sót nhiều hơn. Gợi ý một bước tiền xử lý giải mã URL trước khi mã hoá ký tự (chưa thử).
- Yếu nhất là OS Command Injection và Protocol Manipulation (≈ 0,75, thấp hơn LSTM-AE khoảng 0,06). OS Command Injection cũng là loại payload xuất hiện nhiều nhất trong lớp Normal của bộ dữ liệu.
- **Vấn đề nhãn vẫn nguyên:** Normal-có-payload bị báo 3,7%, Normal sạch 16,3%. AUROC MSLG-CAE 0,979 theo nhãn gốc, **0,884** nếu coi Normal-có-payload là tấn công.
- FN là request ngắn hơn (trung vị 86 ký tự so với 113 của TP).
- MSLG-CAE và LSTM-AE **bù nhau**: mỗi split, LSTM-AE bắt được 1.362 trong 2.053 mẫu MSLG-CAE bỏ sót; ngược lại MSLG-CAE bắt được 980 mẫu LSTM-AE bỏ sót. Kết hợp hai mô hình là hướng có cơ sở cho Chương 5.

<a id="sota"></a>
### 6. So sánh với các phương pháp đối chứng: Deep SVDD, MemAE, NeuTraL AD

*Ghi chú tên gọi:* Deep SVDD (2018), MemAE (2019) và NeuTraL AD (2021) không phải SOTA của năm 2026. Trong báo cáo gọi là *các phương pháp phát hiện bất thường một lớp tiêu biểu, có mã nguồn chính thức và đã kiểm tra tái lập*. Thiết lập của đề tài là học một lớp (chỉ từ mẫu thường), không gọi là "không giám sát" theo nghĩa đầy đủ.

#### 6.1. Khảo sát: không tái lập được SOTA riêng của mảng tấn công Web

Đọc trực tiếp PDF (4 bài trong thư mục tài liệu của nhóm) và tìm repo GitHub:

| Bài | Code chính thức | Vấn đề khi đem so |
|---|---|---|
| Yamada & Kawahara 2024 (fastText + CAE, CSIC 2010, AUC ≈ 0,94) | Không | Phần chữ không có số epoch, optimizer; code mô hình chỉ in dạng ảnh |
| Babaey & Faragardi 2025 (LSTM + GRU + SAE, CSIC 2012) | Không; dữ liệu "cung cấp khi có yêu cầu" | Ngưỡng chọn thủ công (khoảng 4) |
| Bu & Cho 2021 (CAE ký tự, URL phishing) | Không | Bộ phân loại phụ học **có nhãn** (cross-entropy) |
| Truong và cộng sự 2019 (SDAE + XGBoost) | Không | XGBoost có nhãn; dữ liệu DVWA và dữ liệu riêng |
| HTTP2vec 2021 (RoBERTa, CSIC 2010) | Không; SOTAVerified ghi "chưa ai tái lập" | — |
| WAMM 2025 (SR-BH) | Không | Học có giám sát nhiều lớp |

Các repo "CSIC 2010" trên GitHub là đồ án sinh viên, đa số học có giám sát, không gắn với bài báo nào.

**Hướng chọn:** dùng hai phương pháp phát hiện bất thường sâu **có code chính thức của tác giả**, chạy trên SR-BH theo đúng quy trình chốt:

| | Deep SVDD (Ruff 2018, ICML) | MemAE (Gong 2019, ICCV) |
|---|---|---|
| Code | `lukasruff/Deep-SVDD-PyTorch` (MIT), có MNIST/CIFAR | `donggong1/memae-anomaly-detection` (MIT), **chỉ có video** |
| Paper mô tả đủ? | Đủ: không bias, tâm c, AE pretrain, lr, epoch, batch, weight decay | Có α = 0,0002, λ ∈ [1/N, 3/N], lr 1e-4, N; **thiếu** epoch, batch cho ảnh/KDD |
| Có số để đối chiếu | Bảng 1 (AUC theo từng lớp MNIST) | Không tái lập được ngoài video |
| Lý do chọn | Chuẩn mực của phát hiện bất thường một lớp | Sinh ra để chống AE tái tạo tốt cả bất thường — đúng hiện tượng ở mục 2 |

Trong bài viết sẽ gọi đây là *các phương pháp phát hiện bất thường sâu tiêu biểu*, không gọi là "SOTA 2026".

#### 6.2. Bước 1: tái lập Deep SVDD trên MNIST bằng code gốc

Code commit `1901612`, **không sửa dòng nào**; torch 2.13 trên CPU (tác giả dùng torch 0.4.1). Số epoch theo paper (AE 250 + 100, Deep SVDD 150 + 100), weight decay theo lệnh mẫu trong README của tác giả. Kết quả: [tai_lap_deep_svdd_mnist.json](../../../src/python/week12/ket_qua/tai_lap_deep_svdd_mnist.json)

| Lớp bình thường | Paper (10 seed) | Đo được | Trong mean ± 2·std? |
|---|:---:|:---:|:---:|
| 0 | 98,0 ± 0,7 | 97,25 | ✅ |
| 6 | 98,3 ± 0,5 | 98,60 | ✅ |
| 2 | 91,7 ± 0,8 | 87,72 · 91,85 · 89,78 (3 seed) = **89,78 ± 2,07** | 1/3 seed |

- Bước pretrain AE đạt 98,79 / 89,65 / 96,95, bằng hoặc cao hơn số DCAE paper báo (97,6 / 85,4 / 94,6).
- Lớp 2 lệch do **dao động theo seed** lớn hơn paper báo khoảng 2,5 lần. Trùng với issue #17, #29 trên repo (kết quả phụ thuộc mạnh vào seed, bước pretrain không tất định kể cả khi cố định seed).
- Thử nghi vấn weight decay của AE (0,5e-6 thay vì 0,5e-3): 88,18, không cải thiện, loại nghi vấn.
- **Kết luận:** tái lập *gần đúng*; code tin được để làm nền. Bài học: Deep SVDD dao động theo seed mạnh, phải báo mean ± std qua 5 split.

#### 6.3. Bước 2: chuyển sang chuỗi ký tự (bản nháp, nhánh `test`)

`src/snapshots/week12/sv2/sv2_sota_mo_hinh.py` — hàm `chay_sota(ten, train_loader, val_loader, test_loader, vocab_size, device, seed)` trả về điểm thô cùng định dạng các mô hình khác, chèn được thẳng vào vòng lặp 5 split của notebook.

**Nguyên tắc:** giữ nguyên hàm mất mát, cách huấn luyện, cách chấm điểm của từng bài; chỉ thay đầu vào và khung mạng bằng **khung tích chập của CNN-AE trong nhóm** (embedding 32, một nhánh kernel 17 × 576 kênh, biểu diễn ẩn 69 × 54). Chạy đúng quy trình chốt: Train chỉ benign, trần 30 epoch, patience 10, checkpoint theo loss benign Validation, ngưỡng FPR ≤ 10% trên Validation.

- **Deep SVDD:** encoder đúng ràng buộc của paper (không bias, BatchNorm affine=False, LeakyReLU 0,1, lớp cuối không bias; đã kiểm tra: mạng không còn tham số bias nào). Pretrain AE bằng CE theo ký tự → tâm c = trung bình biểu diễn trên Train (|c_i| < 0,1 đặt ±0,1 như code gốc) → tối thiểu ‖φ(x) − c‖². Điểm bất thường = ‖φ(x) − c‖².
- **MemAE:** bộ nhớ và entropy loss **chép nguyên văn** từ code chính thức (đã đối chiếu: 82/82 và 38/38 dòng trùng khớp), chèn giữa encoder và decoder của khung CNN-AE. Loss = CE tái tạo + 0,0002 · entropy. Điểm bất thường = sai số tái tạo.

**Phát hiện khi kiểm thử MemAE:** ngưỡng shrink mặc định của code gốc (0,0025 với N = 2000) làm **mọi** trọng số địa chỉ bộ nhớ về 0 ngay lúc khởi tạo, nên không có gradient vào bộ nhớ lẫn encoder:

| Ngưỡng λ | Softmax lớn nhất lúc khởi tạo | Tỉ lệ ô nhớ còn trọng số | Có gradient |
|---|:---:|:---:|:---:|
| 0,0025 (mặc định code gốc) | 0,00089 | 0 | Không |
| 0,0015 (3/N) | 0,00084 | 0 | Không |
| 0,001 | 0,00083 | 0 | Không |
| **0,0005 (1/N, cận dưới paper)** | 0,00080 | 0,487 | **Có** |

Chọn λ = 1/N theo cận dưới paper gợi ý. Mọi điểm khác với paper ghi trong biến `KHAC_VOI_PAPER` của file code.

**Chạy thử trên SR-BH** (`sv2_sota_chay_thu.py`, dùng nguyên hàm tiền xử lý đọc từ `src/notebook.ipynb`; số mẫu khớp đúng split 1 của GK_01: 59.563 / 52.480 / 52.512, bộ ký tự 55). Máy SV2 chỉ có CPU nên chạy rút gọn, **chỉ để kiểm tra code, không phải số liệu**:

Train 10.000 mẫu benign, Validation và Test mỗi tập 4.000 mẫu (phân tầng), 6 epoch mỗi giai đoạn. Kết quả: [sota_chay_thu.json](../../../src/snapshots/week12/sv2/ket_qua/sota_chay_thu.json) (nhánh `test`).

| Mô hình | Loss benign Val (epoch 1 → 6) | AUROC Val | AUROC Test | Recall Test (FPR ≤ 10%) | Thời gian (CPU) |
|---|---|:---:|:---:|:---:|:---:|
| Deep SVDD | AE: 2,949 → 1,748 · SVDD: 1,256 → 0,121 | 0,7141 | 0,7095 | 0,3937 | 1.193 s |
| MemAE | 3,960 → 3,275 | 0,6556 | 0,6669 | 0,2797 | 1.462 s |

- **Code chạy đúng:** loss giảm đều ở mọi epoch (cả Train lẫn Validation benign), checkpoint được giữ đúng, điểm thô và nhãn khớp thứ tự. Deep SVDD không bị sụp về một điểm (AUROC 0,71 > 0,5).
- **Con số chưa có ý nghĩa so sánh:** 10.000 mẫu × 6 epoch chỉ khoảng 240 bước cập nhật với lr 1e-4 (theo paper), trong khi lượt chính thức khoảng 7.000 bước. MemAE rõ ràng chưa học xong (CE tái tạo còn 3,3).
- **Điều cần theo dõi ở lượt chính thức:** nếu sau 30 epoch CE tái tạo của MemAE vẫn cao hơn hẳn CNN-AE (cùng khung mạng, lr 1e-3), lý do là lr 1e-4 của paper. Khi đó báo cáo đúng như vậy, hoặc chạy thêm một dòng với lr 1e-3 và ghi rõ là điều chỉnh so với paper; không lặng lẽ đổi.

---

#### 6.4. NeuTraL AD (ICML 2021): phương pháp gần đây hơn

Nhóm quyết định thêm NeuTraL AD (Qiu và cộng sự, ICML 2021) để bảng đối chứng không chỉ gồm các phương pháp 2018–2019. Lý do chọn: có code chính thức (`boschresearch/NeuTraL-AD`, AGPL-3.0), có sẵn mạng cho **dữ liệu chuỗi** (`SeqNets.py`), và paper có thí nghiệm trên KDDCUP (an ninh mạng).

**Bước 1: tái lập bằng code gốc trên dữ liệu chuỗi thời gian của paper.** Dữ liệu NATOPS và Racket Sports không còn ở nhánh mặc định (commit "light version" đã xoá thư mục `DATA`) nên được khôi phục từ commit `f91ace9` của cùng repo. Không sửa mã nguồn: cấu hình giữ nguyên, chỉ đổi `device` sang `cpu`; chạy qua lớp bọc gán `np.int = int` vì NumPy mới đã bỏ alias này. Kết quả: [tai_lap_neutral_ad.json](../../../src/python/week12/ket_qua/tai_lap_neutral_ad.json)

| Bộ dữ liệu (one-vs-rest) | AUC từng lớp | Trung bình | Paper (Bảng 1) | Nhận xét |
|---|---|:---:|:---:|---|
| NATOPS (6 lớp) | 93,27 · 86,22 · 91,02 · 100,0 · 99,98 · 99,98 | **95,08** | 94,5 ± 0,8 | ✅ trong khoảng ±2·std |
| Racket Sports (4 lớp) | 71,41 · 81,43 · 99,43 · 99,41 | **87,92** | 86,5 ± 0,6 | Cao hơn paper 1,4 điểm, ngoài ±2·std về phía tốt hơn |

Mỗi bộ chạy 1 lần (seed 41, đúng `num_repeat: 1` trong file cấu hình của tác giả), paper báo độ lệch qua nhiều lần chạy. Epilepsy không chạy hết vì chuỗi dài 206 cần khoảng 7 giờ trên CPU. **Kết luận: tái lập đạt**; cả hai bộ cho kết quả bằng hoặc cao hơn paper.

**Bước 2: chuyển sang chuỗi ký tự** — `src/snapshots/week12/sv2/sv2_neutral_ad.py` (nhánh `test`), gọi qua `chay_sota("NeuTraL AD", ...)`.
- Mạng (`SeqEncoder`, `SeqTransformNet`, `SeqNeutralAD`) và hàm mất mát `DCL` **chép nguyên văn** (đối chiếu: 122 + 23 + 24 dòng trùng khớp). Để riêng một file vì giấy phép AGPL-3.0, không trộn với phần MemAE (MIT).
- **Đầu vào: one-hot** của chuỗi 216 ký tự, tức một chuỗi nhiều kênh (số kênh = cỡ bộ ký tự). NeuTraL AD biến đổi trực tiếp đầu vào; nếu dùng embedding học được thì mạng có thể tìm lời giải suy biến.
- **Siêu tham số:** lấy nguyên cấu hình paper dùng cho Epilepsy, bộ có độ dài chuỗi gần nhất (206 so với 216): 8 lớp encoder, latent 128, 11 phép biến đổi `residual`, nhiệt độ 0,2, lr 1e-3, l2 1e-5. Không dò siêu tham số trên dữ liệu của đề tài.
- Huấn luyện theo quy trình chốt (trần 30 epoch, patience 10, checkpoint theo DCL trung bình trên benign Validation). Điểm bất thường = DCL của từng mẫu, đúng code gốc.
- Code gốc tạo 12 encoder nhưng chỉ dùng `enc[0]`; số tham số thực dùng khoảng 5,5 triệu (tổng tạo ra khoảng 57,8 triệu). Trên GPU vẫn vừa bộ nhớ.

**Chạy thử trên SR-BH** (CPU, chỉ kiểm tra code): Train 3.000, Validation và Test mỗi tập 2.000, 4 epoch → loss benign Validation 1,000 → 0,861; AUROC Test 0,642, Recall 0,329. Một lượt khác (vô tình để trần 30, dừng ở epoch 10) cho loss benign 0,613 và vẫn giảm đều. Mô hình học thật; AUROC thấp vì quá ít bước, chưa phải số liệu. Kết quả: `ket_qua/sota_chay_thu_NeuTraLAD.json` (nhánh `test`).

**Chi phí cần lưu ý cho lượt GPU:** mỗi mẫu tạo 12 view qua encoder 8 lớp (tối đa 1.024 kênh), nặng hơn rõ so với các mô hình khác; trên CPU mỗi epoch 3.000 mẫu mất khoảng 6 phút.

#### 6.5. Kết quả GPU đủ 5 split (SV1 chạy 23–24/10) và chẩn đoán NeuTraL AD

Kết quả gốc: `docs/logs/week12/results/sv1_results/SOTA_SV2_*_5seeds/`; tính bảng và kiểm định: [doi_chung_sota.py](../../../src/python/week12/doi_chung_sota.py) → [doi_chung_sota.json](../../../src/python/week12/ket_qua/doi_chung_sota.json). Cả ba mô hình dùng đúng ID và nhãn Validation/Test của nhau ở cả 5 split, không có NaN.

| Test (5 split) | Recall | F1 | AUROC | MSLG-CAE trừ (Recall), p gốc → Holm 8 |
|---|:---:|:---:|:---:|---|
| Deep SVDD | 0,7936 ± 0,0288 | 0,8694 | 0,9086 ± 0,0092 | +0,1547 (5/5), p < 0,001 → 0,003 |
| MemAE | 0,7222 ± 0,2575 | 0,7983 | 0,8767 ± 0,1203 | +0,2261 (5/5), p = 0,127 → 0,315 |
| NeuTraL AD (suy biến) | 0,4790 ± 0,0727 | 0,6318 | 0,7535 ± 0,0401 | +0,4693 (5/5), p < 0,001 → 0,001 |

- **MemAE:** split 1, 3, 5 hội tụ (loss benign Validation 0,10–0,15, AUROC 0,937–0,945); split 2 dừng ở 1,23; split 4 gần như không học (3,44 → 3,35, Recall 0,270). Không loại split nào sau khi xem Test.
- **Họ Holm mở rộng từ 5 lên 8 phép so sánh mỗi chỉ số:** kết luận cũ không đổi (OCSVM Recall 0,081 → 0,108, vẫn không có ý nghĩa; AUROC của LSTM-AE 0,006 → 0,008, vẫn có ý nghĩa).
- **NeuTraL AD "residual" (cấu hình Epilepsy):** loss benign Validation 0,4507 từ epoch 1–2, đúng đáy lý thuyết của DCL với 12 view, nhiệt độ 0,2 (0,450705, tối ưu trực tiếp 12 vector đơn vị bằng `day_ly_thuyet_dcl`, nhánh `test`). Trên Test, 99,9–100% benign và 82,7–86,8% tấn công có điểm cách đáy dưới 0,001.
- **Kiểm tra lại trên Colab** (T4, split 1, 2 epoch, `sv2_sota_colab.py` nhánh `test`; kết quả ở `docs/logs/week12/results/sv2_results/neutral_ad_colab_kiem_tra/`): cosine giữa hai request benign khác nhau là 0,623 ở đầu vào, 0,792–0,972 sau biến đổi "residual", phần cộng thêm lớn gấp 12,9–22,5 lần đầu vào, biểu diễn z của bản gốc và mọi view 0,991–1,000 → encoder cho gần như cùng một z với mọi request. Phù hợp giả thuyết "đóng dấu" (chưa chứng minh).
- **Thử cấu hình "mul"** (config_characters.yml của paper, nhiệt độ 0,1): loss đứng ở 1,0000 (12 view trùng nhau), z giống nhau giữa mọi request, AUROC 0,508; khoảng 8 phút/epoch trên T4 nên không chạy đủ 5 split. Quyết định: không dò thêm siêu tham số, báo cáo NeuTraL AD là chuyển đổi không thành công kèm chẩn đoán (mục 4.2.3 báo cáo giữa kỳ).

---

<a id="baocao"></a>
### 7. Bổ sung báo cáo giữa kỳ

SV1 đẩy báo cáo giữa kỳ (`docs/report/Baocao.docx`, commit `12e44ed`). Chương 4 đã có RQ1 (lượt GK_02) và cắt bỏ thành phần, nhưng thiếu các thí nghiệm theo kế hoạch của SV2. Script [bo_sung_bao_cao_giua_ky.py](../../../src/python/week12/bo_sung_bao_cao_giua_ky.py) đọc báo cáo của SV1 và ghi ra **file mới** `docs/report/Baocao_SV2_bo_sung.docx` (không ghi đè file của SV1); mọi con số đọc từ file kết quả, định dạng nhân bản từ chính các đoạn, bảng, hình có sẵn.

| Thêm vào | Nội dung | Nguồn số liệu |
|---|---|---|
| 4.4.1 Kiểm định ghép cặp (Bảng 4.10–4.11) | RQ1: MSLG-CAE với 5 đối chứng; cắt bỏ: 5 cặp của Bảng 4.9 và kết luận H1/H2 | `bang_rq1.json`, [kiem_dinh_ablation.py](../../../src/python/week12/kiem_dinh_ablation.py) |
| 4.4.2 Mức báo nhầm chặt hơn (Bảng 4.12) | Recall ở FPR ≤ 0,01 / 0,05 / 0,10 | `recall_nhieu_muc_fpr_results_w11_GK_02.json` |
| 4.4.3 Bỏ sót theo loại tấn công (Bảng 4.13) | Recall theo 11 nhãn CAPEC, Path Traversal mã hoá, độ dài FN, bù nhau với LSTM-AE | nhánh `test`: `phan_tich_fp_fn_results_w11_GK_02.json` |
| 4.4.4 Nhãn của lớp thường (Bảng 4.14) | Normal có payload, tỷ lệ bị báo theo nhóm, AUROC theo cách tính nhãn | nhánh `test`: `kiem_tra_nhan_csv_goc.json` |
| 4.4.5 Chi phí (Bảng 4.15) | Số tham số, thời gian huấn luyện, độ trễ, VRAM | GK_02 `five_seed_results.csv` |
| 4.5 Phân bố điểm bất thường (Hình 4.5–4.6, Bảng 4.16–4.17) | RQ3: KDE ba cấu hình, OVL, phân vị đuôi | `kde_loss_thuan_va_ket_hop.json` |
| 5.1, 5.2 | Một đoạn RQ3; hai đoạn giới hạn (nhãn lớp thường, mức báo nhầm chặt hơn) | như trên |
| Mục lục, danh mục hình/bảng, chữ viết tắt | Các mục mới; thêm KDE, OVL | — |

**Kiểm định cho cắt bỏ** (Test, 3 split, paired t-test): thêm Gate Recall +0,0054 (2/3), p = 0,348; thêm L_con + L_sparse Recall +0,0597 (3/3), p = 0,029; trọng số thích nghi Recall −0,0324 (0/3), p = 0,006; tinh chỉnh Recall +0,0193 (3/3), p = 0,075, AUROC p = 0,035. Kết luận: **H1 không được ủng hộ**; tổ hợp mất mát tăng Recall ở 3/3 split (p = 0,029), nhưng **sau hiệu chỉnh Holm cho 5 cặp thì p = 0,086**, chưa đạt ý nghĩa với 3 split; cùng tổ hợp trên CNN-AE một nhánh vẫn có ý nghĩa sau hiệu chỉnh (p = 0,029). RQ1 sau hiệu chỉnh Holm: so với One-Class SVM, Recall và F1 không còn ý nghĩa (p = 0,081), AUROC vẫn có (p < 0,001); AUROC kém LSTM-AE vẫn có ý nghĩa (p = 0,006). Số liệu: [hieu_chinh_holm.py](../../../src/python/week12/hieu_chinh_holm.py).

**Bổ sung hiệu chỉnh Holm** (22/10, [them_holm_bao_cao.py](../../../src/python/week12/them_holm_bao_cao.py)): thêm câu hiệu chỉnh vào 3 đoạn của 4.4.1 và sửa 3 câu trước đó viết "có ý nghĩa" ở 4.2.1, 5.1.

**Bổ sung lần 2** (23/10, [them_doi_chung_huong_phat_trien.py](../../../src/python/week12/them_doi_chung_huong_phat_trien.py)):
- Tóm tắt, Abstract: thay câu "các thí nghiệm … được thiết kế để …" bằng 1 câu kết quả chính (mỗi phần vẫn vừa 1 trang).
- 2.5: một đoạn mô tả Deep SVDD [24], MemAE [6], NeuTraL AD [25]; mục mới 3.6.4: lý do chọn, kết quả tái lập, cách chuyển sang chuỗi ký tự.
- Mục mới 4.2.3: chỗ chờ kết quả GPU (đoạn tô vàng, phải thay trước khi nộp).
- 4.4.5: "nhanh hơn" chỉ đúng khi chấm theo lô 256; ở lô 1 (cell 76 của notebook) MSLG-CAE chậm nhất (1,76 ms so với 1,03 ms của LSTM-AE), số đó chưa có nguồn lưu trong GK_02 nên chưa đưa vào báo cáo.
- Mục mới 5.3 Hướng phát triển; TLTK [24], [25] (đối chiếu trang PMLR); viết tắt SVDD, MemAE, NeuTraL AD. Báo cáo 72 trang.
- Phát hiện: mục 3.6.3 mô tả phép đo của cell 76, còn Bảng 4.15 lấy từ cell 72 → ghi chú cho SV1 (Temp).

**Sửa tối thiểu 4 câu của SV1** nói "chưa kèm kiểm định" (mục 4.1.4, 4.2.1, 4.3.2 và 5.1) để trỏ sang mục 4.4.1. Báo cáo từ 59 lên 66 trang. Chưa đưa Deep SVDD, MemAE, NeuTraL AD vào báo cáo vì chưa có số chạy đủ 5 split.

<a id="dinhchinh"></a>
### 8. Đính chính

1. **Trần epoch.** Tuần 11 SV2 đề xuất trần 50 epoch vì đọc "Val AUROC đạt đỉnh sát epoch 30" thành "trần 30 đang cắt mô hình". Số liệu GK_01 cho thấy ngược lại (mục 2). Log tuần 11 đã ghi đính chính; báo cáo tuần 11 đã sửa câu này trước khi nộp.
2. **Cặp so sánh cho RQ3.** Tuần 11 dự định so C1 với C3; tuần này dùng C2 với C3 vì hai cấu hình chỉ khác nhau ở hàm mất mát (C1 với C3 lẫn thêm tác dụng của Gate).
3. **NeuTraL AD "học thật".** Mục 6.4 kết luận từ lượt chạy thử CPU (loss 1,000 → 0,613 và vẫn giảm) rằng mô hình học thật. Lượt GPU đủ dữ liệu cho thấy loss giảm vì mô hình đi tới đáy lý thuyết của DCL bằng lời giải không phụ thuộc đầu vào (mục 6.5); loss giảm không đủ để kết luận mô hình học được đặc trưng có ích.

---

<a id="tuantoi"></a>
### 9. Việc tuần tới

- ~~Thống nhất với SV1 việc chạy Deep SVDD, MemAE, NeuTraL AD trên GPU đủ 5 split~~ — đã xong 23–24/10 (mục 6.5). Ablation 5 split: chưa.
- SV1 xem và gộp phần bổ sung trong `Baocao_SV2_bo_sung.docx` vào báo cáo giữa kỳ; làm phần t-SNE; chọn cách thống nhất mục 3.6.3 với 4.4.5 (đo độ trễ); xác nhận tham số chấm điểm ở 3.5.1.
- Theo kế hoạch (dòng Tuần 14): viết `demo.py` nạp checkpoint và chấm một request nhập từ bàn phím; có thể tô màu từng ký tự theo lỗi tái tạo.
- Bổ sung Related work và tìm thêm phương pháp đối chứng gần đây có công bố trên tạp chí (UTCDetector, ARCADE, Deep Isolation Forest).
- Viết paper trên Overleaf theo cấu trúc mẫu (12–15 trang); tự đọc và xác thực từng tài liệu tham khảo trước khi viết câu khẳng định (mail mới nhất của GVHD).
