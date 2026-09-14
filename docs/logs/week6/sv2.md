
---
## *Tuần 6 (7/9 - 13/9/2026): Fallback Loss và Pilot Check Latent Feature Gate (Phương án A / A' / B)*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 7/9 - 13/9/2026, nhưng nội dung là **Tuần 6 của kế hoạch** (31/8 - 6/9) — lùi một tuần do nghỉ lễ Quốc khánh 2/9.*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb) (các cell *Tuần 6 - SV2*, nguồn chính từ 14/9), [composite_loss.py](../../../src/python/week5/composite_loss.py), [test_composite_loss.py](../../../src/python/week5/test_composite_loss.py), [pilot_check.py](../../../src/python/week6/pilot_check.py), [ve_bieu_do.py](../../../src/python/week6/ve_bieu_do.py)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu (theo kế hoạch):

1. Viết module **Fallback Loss** `L = L_rec + λ·L_con` (λ cố định), sẵn sàng chuyển sang ngay nếu Adaptive Loss mất ổn định.
2. **PILOT CHECK (bắt buộc):** chạy nhanh Cấu hình 1 (không Gate) vs Cấu hình 2 (có Gate), quyết định theo F2:
   - F2(C2) ≥ F2(C1) → giữ **Phương án A** (multiplicative gate `z̃ = g ⊙ z`)
   - F2(C2) < F2(C1) → thử **Phương án A'** (Highway gate `z̃ = (1−g) ⊙ z + g ⊙ h(z)`)
   - A' vẫn không hơn → **Phương án B** (bỏ Gate, LFG thành phần phân tích ở Chương 4)

Sản phẩm bàn giao: module loss chính thức + kết quả Pilot Check và quyết định Phương án bằng văn bản.

---

## DANH MỤC

### 1. [Fallback Loss và bộ phát hiện mất ổn định](#fallback1)
### 2. [Unit test Nhóm 4](#unittest2)
### 3. [Pilot Check Gate — 5 seed, quy mô rút gọn](#pilot3)
### 4. [Lỗi logic trong quy tắc quyết định và giới hạn của F2](#loilogic4)
### 5. [Đối chiếu với code Tuần 6 + Ablation của SV1 (commit `e506872`)](#doichieu5)
### 6. [Đính chính kết luận Tuần 5 về Adaptive](#dinhchinh6)
### 7. [Quyết định Phương án](#quyetdinh7)
### 8. [Hai bản code song song — những chỗ đang lệch](#lech8)
### 9. [Việc tuần tới](#tuantoi9)

---

<a id="fallback1"></a>
### 1. Fallback Loss và bộ phát hiện mất ổn định

Thêm 2 hàm vào `composite_loss.py` (không sửa hàm cũ nào):

```python
fallback_loss(reconstruction, target, z_tilde, z_tilde_prime, lambda_con=1.0, reconstruction_loss=None)
# -> {"L_rec", "L_con", "L_total"}   với L_total = L_rec + lambda_con * L_con

is_adaptive_unstable(loss_history, window=5, blowup_ratio=5.0,
                     lambda_history=None, lambda_max=None, ty_le_cham_tran=0.9)
# -> (bat_on: bool, ly_do: str)
```

**`fallback_loss`** viết đúng nguyên văn công thức kế hoạch, nên **không có `L_sparse`**. Hệ quả: Gate mất động lực đóng → khi dùng Fallback vẫn phải bật `GateActivationMonitor` (Tuần 5); nếu `g` trôi về ~1 thì quay lại `fixed_composite_loss` (có `L_sparse`).

**`is_adaptive_unstable`** trả về cả lý do (không chỉ True/False) vì kế hoạch yêu cầu ghi quyết định chuyển Fallback bằng văn bản. Kiểm 3 dấu hiệu:

| # | Dấu hiệu | Vì sao cần |
| :---: | :--- | :--- |
| ① | `L_total` là NaN/Inf | Hỏng hẳn |
| ② | `L_total` > 5 × trung bình 5 bước trước | Nổ gradient |
| ③ | `λ_con` ≥ 90% `lambda_max` | **Âm thầm nhất**: loss vẫn giảm đẹp nhưng λ bị ép lên trần. Tuần 5 đã gặp đúng trường hợp này — λ leo tới ~926, loss không NaN, không nổ, nhưng AUROC tụt 0,9175 → 0,8898. Chỉ canh ① ② thì bỏ lọt. |

![Sơ đồ luồng Fallback](images/sv2_week6_so_do_fallback.png)

**Lưu ý khi dùng với cấu hình hiện tại của SV1 (`lambda_max = 1.0`):** dấu hiệu ③ sẽ bật gần như ngay từ đầu, vì `G_rec/G_con` luôn > 1 (xem Mục 6). Đây không phải báo nhầm: nó cho biết Adaptive **đã bị ghim ở trần**, tức thực chất là Fixed λ = 1.

---

<a id="unittest2"></a>
### 2. Unit test Nhóm 4

Thêm 16 test vào `test_composite_loss.py` → tổng **44/44 đạt** (28 test cũ vẫn đạt, không phá gì).

| Nhóm con | Số test | Kiểm tra |
| :--- | :---: | :--- |
| `fallback_loss` | 6 | Đúng 3 khóa, không `L_sparse`; đúng công thức; tuyến tính theo λ; `L_rec` khớp `fixed_composite_loss`; `backward()` chạy; nhận Cross-Entropy |
| `is_adaptive_unstable` | 10 | Loss giảm đều → không báo; bắt NaN, Inf, tăng đột biến; tăng dưới ngưỡng → không báo; chuỗi quá ngắn → không vội kết luận; bắt λ chạm trần (926/1000) dù loss bình thường; λ xa trần → không báo; không truyền `lambda_max` → bỏ qua ③, không crash; `lambda_max=1.0, λ=0.95` → báo |

![Unit test Nhóm 4](images/sv2_week6_unittest.png)

---

<a id="pilot3"></a>
### 3. Pilot Check Gate — 5 seed, quy mô rút gọn

**Thiết lập** (`pilot_check.py`): 15.000 mẫu Train, 3 epoch, đánh giá trên 15.000 mẫu Validation (lấy ngẫu nhiên, `rng(0)`), CPU. Chỉ dùng Reconstruction Loss thuần (không `L_con`, không `L_sparse`) để khác biệt chỉ đến từ Gate. Chấm điểm top-5% CE, nhiệt độ 2,0 — **giống hệt** `score_w6` trong pilot của SV1.

Kế hoạch ghi "1 seed". Đã chạy **5 seed** vì ở Tuần 4 kết luận 1 seed từng đổi dấu giữa hai lần chạy. Và đúng là vậy: chỉ với 2 seed đầu, C1 hơn C2 tới 0,0099 F2 và quy tắc phán "B" trông rất rõ ràng; thêm 3 seed thì chênh lệch co lại còn 0,0020 (xem Mục 4a).

| Cấu hình | Tham số | Precision | Recall | F1 | **F2** | AUROC | g cuối |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C1 — không Gate | 874.249 | 0,8897 | 0,9132 | 0,9008 | **0,90808 ± 0,01268** | 0,9121 ± 0,0032 | — |
| C2 — A: `g ⊙ z` | 879.079 | 0,8910 | 0,9100 | 0,9004 | **0,90612 ± 0,00462** (p = 0,76) | 0,9115 ± 0,0025 | 0,904 |
| C2' — A': Highway | 883.909 | 0,8921 | 0,9082 | 0,8999 | **0,90485 ± 0,00725** (p = 0,64) | 0,9107 ± 0,0029 | 0,111 |

*T\* chọn theo tối đa F1 (đúng quy tắc kế hoạch). p = Welch t-test so với C1, n = 5.*

![Pilot Check F2](images/sv2_week6_pilot_f2.png)

**Đọc hình:** ở (a) các chấm của 3 cấu hình chồng lên nhau hoàn toàn; độ lệch giữa các seed của C1 (±0,0127) lớn gấp **6 lần** chênh lệch trung bình C2−C1 (−0,0020). Kết quả máy trả về: `CHUA_KET_LUAN`.

![Độ mở Gate](images/sv2_week6_gate.png)

**Gate thực chất đang làm gì:** cả hai loại Gate đều **gần như để nguyên `z`**. Với A, g ≈ 0,90 nghĩa là chỉ nhân `z` với ~0,9. Với A', g ≈ 0,11 nghĩa là 89% vẫn là `z` gốc, chỉ 11% đi qua nhánh biến đổi. Không có Gate nào học được cách "lọc" thật sự trong 3 epoch — phù hợp với việc F2 không đổi.

---

<a id="loilogic4"></a>
### 4. Lỗi logic trong quy tắc quyết định và giới hạn của F2

**a) Quy tắc so hai số trung bình không đứng vững khi chênh lệch nằm trong nhiễu.** Cùng mã, cùng quy mô, chỉ khác bộ seed:

| Bộ seed | T\* | F2(C1) | F2(C2) | F2(C2') | Quy tắc phán |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 523, 42 | tối đa F1 | 0,91716 | 0,90728 | 0,90877 | **B** |
| 7, 99, 2024 | tối đa F1 | 0,90203 | 0,90535 | 0,90224 | **A** |
| 7, 99, 2024 | tối đa F2 | 0,93994 | 0,94022 | 0,94051 | **A** |
| Cả 5 seed | tối đa F1 | 0,90808 | 0,90612 | 0,90485 | **B** (p = 0,76 / 0,64) |

Đổi bộ seed là đổi phán quyết B ↔ A. Vì vậy `pilot_check.py` chặn trước bằng kiểm định: không cặp nào có p < 0,05 thì trả `CHUA_KET_LUAN` thay vì ép chọn.

**Một bất nhất về nguyên tắc:** kế hoạch chọn T\* tối đa **F1** rồi lại phán xử bằng **F2**. Hai tiêu chí khác nhau thì cấu hình có đường Precision–Recall thoải hơn có thể bị thiệt dù xếp hạng tốt ngang nhau. Trên dữ liệu pilot, đổi sang T\* tối đa F2 **không làm đổi phán quyết** (hàng 2 và 3 cùng ra A), nên đây là vấn đề nguyên tắc hơn là nguyên nhân của kết quả dao động. SV1 đã chuyển `pilot_metric` sang T\* tối đa F2.

**b) F2 rất gần mức "báo tất cả là tấn công".** Tập Validation có 75,7% Attack. Một bộ phân loại hằng số (dự đoán Attack cho mọi mẫu, không cần mô hình) đạt:

| Tập | Tỉ lệ Attack | F2 hằng số |
| :--- | :---: | :---: |
| Validation con 15.000 mẫu (pilot SV2) | 75,53% | **0,93916** |
| Validation đầy đủ 52.514 mẫu (SV1) | 75,69% | **0,93965** |

Ở T\* tối đa F2, cả 3 cấu hình pilot chỉ đạt 0,9399–0,9405 (Recall ≈ 0,993, Precision ≈ 0,77 ≈ tỉ lệ Attack) — tức ngưỡng tối đa F2 **gần như thoái hóa thành "báo hết"**. Trong Ablation của SV1, C1 (F2 = 0,9384) còn **thấp hơn** mức hằng số.

→ Với tỉ lệ Attack cao như tập này, **F2 không đủ nhạy để phân xử giữa các cấu hình**. Đề xuất: giữ F2 làm chỉ số báo cáo chính (đúng mục tiêu ưu tiên Recall của IDS), nhưng khi **so sánh cấu hình** thì dựa thêm vào AUROC/AUPRC (không phụ thuộc ngưỡng) và luôn ghi kèm F2 hằng số.

---

<a id="doichieu5"></a>
### 5. Đối chiếu với code Tuần 6 + Ablation của SV1 (commit `e506872`)

Ngày 14/9 SV1 đẩy lên `src/notebook.ipynb` (46 → 72 cell), **chỉ sửa notebook**, không đụng `src/python/` → không xung đột với phần của SV2.

**a) SV1 đã tiếp nhận các đề xuất của SV2:**

| SV2 đề xuất | Trong notebook SV1 |
| :--- | :--- |
| Chặn λ (`lambda_max = 1.0`) | `mslg_cfg["lambda_max"] = 1.0` |
| Seed huấn luyện đang ngẫu nhiên → không tái lập được | `seeds = (986923, 553058, 217872, 778667, 175094)` cố định |
| Phán xử F2 thì phải chọn T\* theo F2 | `pilot_metric` dùng T\* tối đa F2 |
| Code Adaptive (float64, `retain_graph`, EMA, chặn biên) | Chép vào notebook, logic giữ nguyên; 10 unit test đạt |

**b) Pilot của SV1** (toàn bộ Train, 6 epoch, 1 seed = 523, Validation đầy đủ, T\* tối đa F2):

| Cấu hình | F2 |
| :--- | :---: |
| C1 — không Gate | 0,945070 |
| C2 — A | 0,944704 |
| A' — Highway | 0,945720 |

Máy in ra `Quyết định Pilot: A': giữ Highway Gate`. Nhưng ba số cách nhau **chưa tới 0,0011**, trong khi độ lệch chuẩn giữa seed của C1 ở Ablation là 0,0025 → cùng mức nhiễu. **Không nên coi đây là bằng chứng A' tốt hơn.**

**c) Ablation của SV1** (toàn bộ Train, 30 epoch, 3 seed 217872 / 553058 / 986923, Validation đầy đủ 52.514 mẫu).

> **Cập nhật 14/9:** SV1 gửi giá trị từng seed ([ablation_results_v0.1.csv](../../../src/python/week6/ket_qua/ablation_results_v0.1.csv)). Bản đầu của mục này dùng **Welch t-test tính từ mean ± std**; nay thay bằng **paired t-test ghép theo seed** (cả 4 cấu hình dùng cùng 3 seed nên ghép cặp được). Đã đối chiếu: trung bình từ CSV khớp bảng notebook đến 6 chữ số; Precision/FPR tính lại từ TN/FP/FN/TP khớp. Toàn bộ số dưới đây sinh từ `ve_bieu_do.py` → [kiem_dinh_ablation.json](../../../src/python/week6/ket_qua/kiem_dinh_ablation.json).

![Ablation SV1](images/sv2_week6_ablation_sv1.png)

*Cột = trung bình 3 seed, mỗi đường nối = một seed. "k/3 seed" = số seed thay đổi cùng hướng với trung bình.*

| Bước thêm vào | Chỉ số | Δ | Cùng hướng | **p (paired)** | p (Welch, bản cũ) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| C1 → C2: **+ Gate** | F1 | +0,0021 | 3/3 | 0,189 | 0,490 |
| | F2 | +0,0038 | 3/3 | 0,161 | 0,300 |
| | AUROC | +0,0012 | 3/3 | 0,054 | 0,631 |
| | AUPRC | +0,0001 | 2/3 | 0,700 | 0,877 |
| C2 → C3: **+ L_con** | F1 | **+0,0182** | 3/3 | **0,0001** | 0,003 |
| | F2 | **+0,0218** | 3/3 | **0,008** | 0,007 |
| | AUROC | **+0,0168** | 3/3 | **0,001** | 0,002 |
| | AUPRC | **+0,0056** | 3/3 | **0,0001** | 0,0002 |
| | Recall | **+0,0243** | 3/3 | **0,020** | 0,012 |
| | FPR | −0,0366 | 3/3 giảm | 0,108 | 0,018 |
| C3 → C4: **+ Adaptive** | F1 | −0,0047 | 3/3 giảm | 0,177 | 0,122 |
| | F2 | −0,0093 | 2/3 giảm | 0,202 | 0,083 |
| | AUROC | −0,0038 | 3/3 giảm | 0,140 | 0,069 |
| | AUPRC | −0,0009 | 3/3 giảm | 0,172 | 0,074 |

*21 phép kiểm định (3 bước × 7 chỉ số, xem JSON). Ngưỡng Bonferroni 0,05/21 ≈ 0,0024: ΔF1, ΔAUROC, ΔAUPRC của L_con vẫn qua; ΔF2 (p = 0,008) không qua.*

**Đọc kết quả:**

- **L_con — chắc chắn:** cả 3 seed đều tăng ở mọi chỉ số xếp hạng, mức tăng rất đều giữa các seed (ΔAUPRC: +0,0055 / +0,0057 / +0,0055).
- **Gate — sửa lại cách nói:** bản Welch ghi ΔAUROC "p = 0,63". Ghép cặp cho **p = 0,054**, cả 3 seed đều tăng — nhưng mức tăng chỉ +0,0012. Kết luận chính xác: *Gate có thể mang lại cải thiện rất nhỏ và nhất quán, chưa đạt ý nghĩa thống kê, và quá nhỏ để có ý nghĩa thực tế.* Không nên viết "Gate hoàn toàn không có tác dụng".
- **Adaptive — bằng chứng yếu hơn bản cũ:** Welch cho p ≈ 0,07–0,08; ghép cặp cho **p = 0,14–0,20**. AUROC/AUPRC/F1 giảm ở cả 3 seed, nhưng với n = 3 thì "3/3 cùng hướng" vẫn xảy ra ngẫu nhiên với xác suất 2 × (1/2)³ = 25%. Kết luận chính xác: *Adaptive không tốt hơn Fixed; nghiêng về kém hơn nhưng không có ý nghĩa.*
- **Một đánh đổi đáng chú ý của C4:** T\* trung bình của C4 là 0,109 so với 0,075 của C3; C4 có FPR thấp nhất (0,160 so với 0,171) nhưng Recall thấp hơn (0,956 so với 0,969). Chênh lệch FPR không có ý nghĩa (p = 0,42).

**Lưu ý về kiểm định với 3 seed:** paired t-test **không phải lúc nào cũng cho p nhỏ hơn** Welch — khi chênh lệch giữa các seed dao động (ví dụ ΔFPR của L_con: −0,048 / −0,011 / −0,051) thì p ghép cặp lại lớn hơn. **Wilcoxon không dùng được với n = 3**: p hai phía nhỏ nhất có thể đạt là 0,25; cần **≥ 6 seed** mới có thể có p < 0,05. (Tin nhắn trước của SV2 gợi ý "paired t-test / Wilcoxon" — phần Wilcoxon là chưa đúng với số seed hiện tại.)

Nói gọn: **cải thiện của mô hình đến từ `L_con`, không phải từ Gate.** Kết luận này khớp với Pilot 5 seed của SV2 ở Mục 3 — hai thí nghiệm độc lập, khác quy mô, cùng một câu trả lời về Gate.

**Giới hạn của Ablation hiện tại** (ghi lại để SV1 cân nhắc, không phải lỗi code):
- `eval_t(labels, scores)` dùng mặc định `beta=1.0` → T\* tối đa **F1**, trong khi pilot đã chuyển sang F2.
- T\* được chọn **và** đánh giá trên cùng tập Validation → số tuyệt đối lạc quan (so sánh giữa cấu hình vẫn công bằng vì cùng cách làm). Chưa có kết quả trên Test.
- Ablation dùng cách chấm điểm mới (`score_fraction = 0,06`, `score_length_power = 0,15`), khác pilot (0,05, không length power) → không đặt số Ablation cạnh số Pilot.

---

<a id="dinhchinh6"></a>
### 6. Đính chính kết luận Tuần 5 về Adaptive

Log Tuần 5, Mục 6 có viết: *"Adaptive có chặn λ ≤ 1 lại nhỉnh hơn Fixed ở cả ba chỉ số (+0,0066 AUROC)"*. Kết luận đó đo ở 15.000 mẫu, 3 epoch, **2 seed, p = 0,27** — đã ghi là tín hiệu, chưa đủ bằng chứng.

Ablation của SV1 **đủ dữ liệu, 30 epoch, 3 seed** cho kết quả **ngược hướng**: C4 (Adaptive chặn λ ≤ 1) thấp hơn C3 (Fixed λ = 0,1) −0,0038 AUROC, −0,0093 F2 — chênh lệch này **không có ý nghĩa** (paired p = 0,14 và 0,20). Như vậy không có bằng chứng Adaptive tốt hơn, cũng chưa chứng minh được Adaptive kém hơn → **đề xuất ở Tuần 5 "giữ Adaptive, bắt buộc chặn λ" không đứng vững. Đề xuất đúng hiện nay: dùng Fixed λ_con = 0,1** — lý do là Adaptive tốn thêm ×1,33 thời gian/bước (đo ở Tuần 5) mà không mang lại lợi ích đo được, **không phải** vì đã chứng minh Adaptive kém.

**Giải thích khả dĩ (chưa kiểm chứng trực tiếp):** biểu đồ Gradient Norm của SV1 cho thấy `G_rec` luôn lớn hơn `G_con` từ ~3 lần (epoch 1) đến ~14 lần (epoch 30):

![Gradient Norm — trích từ notebook SV1](images/sv1_week6_gradnorm_trich.png)

*Hình trích nguyên từ output notebook SV1 (cell `plot_w6`, cấu hình Adaptive, seed 523, 30 epoch).*

Vì λ̂ = `G_rec/G_con` luôn > 1 nên với EMA và trần `lambda_max = 1.0`, λ_con gần như bị **ghim ở 1,0 suốt quá trình** (Tuần 5 quy mô nhỏ cũng kết thúc đúng ở 1,00). Như vậy C4 thực chất là "Fixed λ = 1,0", gấp 10 lần C3 — ép `L_con` mạnh hơn nên Recall giảm (−0,0124). Để xác nhận cần SV1 in `lambda_last` của từng lần chạy C4.

*(Các tỉ số trên đọc từ đường trung bình theo epoch, không phải từng bước.)*

Cũng từ biểu đồ của SV1: global gradient norm **trung bình theo epoch** cao nhất ~0,47 (epoch 1) rồi giảm dần, luôn dưới ngưỡng clipping 1,0 → gradient clipping ở mức 1,0 gần như không tác động. Có thể vài bước đầu epoch 1 vượt 1,0 — cần xem bảng `steps` (cột `G_total`) mới khẳng định được.

---

<a id="quyetdinh7"></a>
### 7. Quyết định Phương án

**Bốn lần áp quy tắc kế hoạch cho ra cả ba phán quyết A, A', B:**

| Lần chạy | Quy mô | T\* | So sánh F2 | Quy tắc phán |
| :--- | :--- | :--- | :--- | :---: |
| Pilot SV2, 5 seed | 15k mẫu, 3 epoch | tối đa F1 | C2 < C1 (p = 0,76), A' < C1 (p = 0,64) | B |
| Pilot SV2, 3 seed | 15k mẫu, 3 epoch | tối đa F2 | C2 ≥ C1 (p = 0,28) | A |
| Pilot SV1, 1 seed | Toàn bộ, 6 epoch | tối đa F2 | C2 < C1, A' > C1 (chênh < 0,0011) | A' |
| Ablation SV1, 3 seed | Toàn bộ, 30 epoch | tối đa F1 | C2 ≥ C1 (paired p = 0,16) | A |

Phán quyết nhảy qua lại chính là dấu hiệu **Gate không tạo khác biệt đo được về F2** — mọi chênh lệch nằm trong nhiễu. (Riêng AUROC ở Ablation, Gate tăng đều cả 3 seed nhưng chỉ +0,0012, paired p = 0,054 — xem Mục 5c.)

**Quyết định: giữ Phương án A (multiplicative gate), với lý do được ghi rõ:**

1. **Không phải vì A tốt hơn A' hay B** — không có số liệu nào chứng minh điều đó.
2. A' không cho lợi thế có ý nghĩa ở bất kỳ lần chạy nào, lại thêm tham số (lớp biến đổi `h(z)`).
3. Toàn bộ Ablation 3 seed đã chạy trên A; đổi sang A' hay B phải chạy lại mà không có căn cứ kỳ vọng kết quả khác.
4. Kết quả âm tính về Gate được **báo cáo trung thực**: Chương 4 trình bày Gate như một thành phần *không đóng góp có ý nghĩa thống kê*, và đóng góp chính của mô hình là **Latent Consistency Loss**.

**Quyết định kèm theo về hàm loss:** Fixed λ_con = 0,1 là cấu hình chính thức; Adaptive giữ lại làm cấu hình so sánh C4 trong Ablation; `fallback_loss` + `is_adaptive_unstable` giữ trong module làm phương án dự phòng.

---

<a id="lech8"></a>
### 8. Hai bản code song song — những chỗ đang lệch

Nhóm đang có **hai nơi chứa code Adaptive**: module `src/python/week5/composite_loss.py` (SV2) và bản chép trong `src/notebook.ipynb` (SV1).

> **Cập nhật 14/9 — đã thống nhất với SV1:** lấy **notebook làm nguồn chính** (chạy "Run all" một lượt), file `.py` tách ra sau khi code hoàn chỉnh. SV1 đã lưu bản dự phòng trên nhánh `test` (commit `23c5d9a`). Chi tiết phần đã đưa vào notebook ở Mục 8c. Bảng dưới đây giữ lại để biết khi tách `.py` phải đổi tên gì.

**a) Tên hàm/tham số khác nhau** (logic giống nhau):

| `composite_loss.py` | Notebook SV1 |
| :--- | :--- |
| `augment_char_ids` | `aug_ids` (và `mask_chars` ở cell Tuần 5 SV1) |
| `_frobenius_norm` | `_grad_norm` |
| `CharCrossEntropy` (`mo_hinh_tham_chieu.py`) | `CharCE` |
| `composite_loss(mode=...)` | `adaptive_loss(..., mode=...)` |
| `fixed_composite_loss(..., lambda_con, lambda_sparse, reconstruction_loss)` | `fixed_composite_loss(..., l_con, l_sparse, rec_loss)` — cùng tên hàm, khác tên tham số |
| `train_composite_epoch` | `train_adaptive` |
| `fallback_loss(..., lambda_con=1.0, reconstruction_loss)` | `fallback_loss(..., l_con=0.1, rec_loss)` *(thêm 14/9)* |
| `is_adaptive_unstable` → `(bool, lý do)` | `is_adaptive_unstable` → `(loại, lý do)`, loại ∈ `"" / "nan" / "blowup" / "lambda_cap"` *(thêm 14/9)* |

Gọi theo vị trí thì chạy như nhau; gọi theo tên tham số thì không.

**b) Hai bản Highway Gate khác kiến trúc** → pilot A' của SV1 và SV2 không phải cùng một mô hình:

| | `g` | `h(z)` |
| :--- | :--- | :--- |
| SV1 (`HighwayGate`) | `sigmoid(Linear(GAP(z)))` | `ReLU(Conv1d 1×1(z))` — biến đổi **từng vị trí** trên feature map |
| SV2 (`pilot_check.py`) | `sigmoid(Linear(GAP(z)))` | `ReLU(Linear(GAP(z)))` — nén thành 1 vector rồi **nhân rộng** cho mọi vị trí |

Bản của SV1 đúng tinh thần Highway Network hơn: khi g → 1, bản SV2 thay `z` bằng một vector hằng theo chiều dài chuỗi, làm mất thông tin vị trí. Vì Phương án A' không được chọn nên không cần chạy lại, nhưng nếu Chương 4 có nhắc A' thì phải dùng bản của SV1.

**c) Đã đưa vào notebook (14/9)** — viết theo kiểu đặt tên của SV1, không đổi hành vi các cấu hình cũ:

| Vị trí | Thay đổi |
| :--- | :--- |
| Cell thư viện | Thêm `import copy` |
| Mới: *Tuần 6 - SV2: Fallback Loss* (sau cell Adaptive Tuần 5) | `fallback_loss`, `is_adaptive_unstable` |
| Cell `run_w6` của SV1 | Cờ `cfg["fallback"]` (**mặc định `False`**) và `cfg["fallback_lambda"] = 0.1`. Khi bật: cuối mỗi epoch kiểm tra `is_adaptive_unstable`; nếu bất ổn thì chuyển sang `adaptive=False, lambda_con=fallback_lambda, lambda_sparse=0` (đúng bằng `fallback_loss`). Nếu lý do là `nan`/`blowup` thì **nạp lại trọng số + trạng thái optimizer của epoch trước** vì epoch vừa rồi đã hỏng. Bảng epoch có thêm cột `Loss` (adaptive/fixed/fallback), kết quả có thêm khóa `fallback` ghi epoch và lý do chuyển. |
| Cell `pilot_metric` | Thêm cột `F2 báo hết` (F2 của bộ phân loại hằng số, Mục 4b) |
| Mới: *Unit test Fallback Loss của SV2* | 16 kiểm thử, giống Nhóm 4 của `test_composite_loss.py` + kiểm `fallback_loss` bằng đúng `adaptive_loss(l_sparse=0)` |
| Mới: *Kiểm tra mất ổn định trên quỹ đạo Adaptive thật* (sau biểu đồ Tuần 6) | Áp bộ phát hiện lên `seed_result` có sẵn trong RAM, **không huấn luyện thêm**. In số epoch λ chạm trần và số bước gradient norm vượt `clip_norm` → trả lời trực tiếp hai câu hỏi còn treo ở Mục 6 khi chạy lại trên Colab |
| Mới: *Quyết định Pilot (Tuần 6)* | Ghi quyết định Phương án A bằng văn bản ngay dưới cell pilot (cell pilot in `A'` theo quy tắc 1 seed) |

Vì cờ `fallback` mặc định tắt, Ablation (C1–C4) và pilot chạy **y như trước**. Chi phí thêm khi "Run all": chỉ 2 cell kiểm thử và 1 cell đọc kết quả, không huấn luyện thêm.

**Đã kiểm chứng trên CPU** — chạy nguyên văn các cell đã vá với dữ liệu giả nhỏ (96 chuỗi × 216 ký tự, 3 epoch):

| Tình huống | Kết quả |
| :--- | :--- |
| Unit test SV1 (10) + Unit test Fallback (16) | Đạt cả hai |
| `fallback=False` | Cả 3 epoch chạy Adaptive, không chuyển; epoch 1 trùng tuyệt đối với lần bật cờ |
| `fallback=True`, `lambda_max=1.0` | Chuyển sau epoch 1, lý do `lambda_cap`; epoch 2–3 có `lambda_last = 0.1` |
| Giả lập NaN + phá trọng số ở epoch 2 | Chuyển với lý do `nan`, nạp lại trọng số epoch 1; epoch 3 có `L_total = 4,195` (bình thường) |
| Cell kiểm tra quỹ đạo, cột `F2 báo hết` | Chạy được; `F2 báo hết` khớp `fbeta_score` tính tay |

*Chưa chạy trên dữ liệu thật/GPU — cần "Run all" trên Colab.*

---

<a id="tuantoi9"></a>
### 9. Việc tuần tới

- **Tuần 7 theo kế hoạch (SV2): LSTM-AE + Isolation Forest.** Notebook đã có bản LSTM-AE / IF của SV1 ở phần đánh giá 5 seed → rà soát cấu hình và cách chấm điểm trước, tránh viết trùng.
- *(Đã làm 14/9)* Thống nhất lấy notebook làm nguồn chính; đã đưa `fallback_loss` / `is_adaptive_unstable` và cơ chế chuyển Fallback vào notebook (Mục 8c).
- "Run all" trên Colab, đọc output cell *Kiểm tra mất ổn định trên quỹ đạo Adaptive thật* để xác nhận giả thuyết λ bị ghim ở trần và câu hỏi về gradient clipping (Mục 6).
- Đề xuất cho Ablation chính thức: chọn T\* trên Validation, báo cáo trên **Test**; ghi kèm F2 hằng số và AUROC/AUPRC khi so sánh cấu hình.
- *(Đã làm)* Log Tuần 5 Mục 6: thêm hộp đính chính trỏ về Mục 6 của log này, giữ nguyên số cũ để đối chiếu.
