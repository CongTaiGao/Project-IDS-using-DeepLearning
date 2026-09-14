
---
## *Tuần 5 (24/8 - 6/9/2026): Adaptive Gradient Weighting cho lambda_con (GradNorm) và Unit test Composite Loss*

*Ghi chú mốc thời gian: Tuần 5 kéo dài 24/8 - 6/9/2026 do nghỉ lễ Quốc khánh 2/9 nên nhóm ngắt quãng một tuần. Phía SV1 chia thành 2 phần tương ứng: [sv1.md](sv1.md) (trước lễ) và [sv1_02.md](sv1_02.md) (sau lễ).*

Mã nguồn: [composite_loss.py](../../../src/python/week5/composite_loss.py), [test_composite_loss.py](../../../src/python/week5/test_composite_loss.py)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu:

Lập trình và Unit test cơ chế Adaptive Gradient Weighting cho `lambda_con`, lấy cảm hứng từ GradNorm (Chen et al., 2018), kèm cờ bật/tắt để so sánh Adaptive vs Fixed và sanity check bắt buộc trên độ mở của Gate.

Sản phẩm bàn giao: module `composite_loss.py` (dùng chung với SV1) và script unit test kiểm tra luồng loss + gate activation.

---

## DANH MỤC

### 1. [Nguyên tắc tích hợp: không phá code SV1 đang chạy](#nguyentac1)
### 2. [Cơ chế Adaptive Gradient Weighting](#adaptive2)
### 3. [Sanity check Gate activation](#sanity3)
### 4. [Unit test](#unittest4)
### 5. [Chạy thử tích hợp trên kiến trúc thật](#tichhop5)
### 6. [Thử nghiệm trước (chưa chính thức) cho Tuần 11: Adaptive vs Fixed](#tuan11_6)
### 7. [Lưu ý khi chạy trên Colab/GPU](#colab6)

---

<a id="nguyentac1"></a>
### 1. Nguyên tắc tích hợp: không phá code SV1 đang chạy

`composite_loss.py` do SV1 tạo ở Tuần 5 và **đang được notebook gọi thật** trong `train_composite_epoch`:

```python
losses = fixed_composite_loss(reconstruction, target, z_tilde, z_tilde_prime, g,
                              lambda_con, lambda_sparse, getattr(model, "reconstruction_loss", None))
```

Vì vậy SV2 **mở rộng** chứ không viết lại. File hiện chia làm 2 phần:

| Phần | Người thực hiện | Nội dung |
| :--- | :--- | :--- |
| A | SV1 | `augment_char_ids()`, `fixed_composite_loss()` — giữ nguyên hành vi |
| B | SV2 | `gradient_norm_ratio()`, `AdaptiveLambdaCon`, `GateActivationMonitor`, `composite_loss(mode=...)`, `train_composite_epoch(mode=...)` |

`fixed_composite_loss` giữ nguyên chữ ký, nay là lớp vỏ mỏng gọi `composite_loss(mode="fixed")`. Trước khi sửa, bản gốc của SV1 được sao lưu lại và dùng làm mốc đối chiếu trong unit test — xác nhận bản mới cho ra **đúng từng con số** (`torch.equal` trên cả 4 khóa).

**Một lỗi đã phát hiện và sửa trong quá trình làm:** bản đầu tiên của SV2 cho `fixed_composite_loss` trả về thêm khóa `lambda_con`, `lambda_sparse` để tiện ghi log. Điều này **làm hỏng notebook**, vì `train_composite_epoch` cộng dồn bằng vòng lặp

```python
for name in losses:
    totals[name] += losses[name].item() * len(input_ids)
```

`lambda_con` là `float` (không có `.item()`) và `totals` cũng không có khóa đó → `KeyError`. Đã sửa: `fixed_composite_loss` chỉ trả về **đúng 4 khóa gốc**; muốn xem `lambda_con`/`lambda_hat`/`G_rec`/`G_con` thì gọi thẳng `composite_loss()`. Đã bổ sung 3 unit test hồi quy, trong đó có một test mô phỏng **nguyên văn** vòng lặp trên của notebook.

---

<a id="adaptive2"></a>
### 2. Cơ chế Adaptive Gradient Weighting

**Công thức theo đúng kế hoạch:**

$$G_{rec}(t) = \left\| \nabla_W L_{rec}(t) \right\|_F \qquad G_{con}(t) = \left\| \nabla_W L_{con}(t) \right\|_F$$

$$\hat{\lambda}(t) = \frac{G_{rec}(t)}{G_{con}(t) + \epsilon} \qquad \lambda(t) = \beta \lambda(t-1) + (1-\beta)\hat{\lambda}(t)$$

**Trích dẫn bắt buộc (sẽ dùng lại khi viết Chương 3):** Chen, Z., Badrinarayanan, V., Lee, C.-Y., & Rabinovich, A. (2018). *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks.* ICML 2018 (PMLR 80).

**Ý tưởng:** nếu gradient của `L_con` nhỏ hơn hẳn gradient của `L_rec` thì `L_con` gần như bị bỏ quên trong tổng loss. Tỉ số `λ̂ = G_rec/G_con` kéo hai gradient về cùng độ lớn.

**Lưu ý khi trích dẫn (tránh dẫn sai):** đây là bản *lấy cảm hứng từ* GradNorm, **không phải** GradNorm nguyên bản. GradNorm gốc coi trọng số loss là **tham số học được** và tối ưu chúng bằng một hàm mất mát riêng. Ở đây `λ_con` chỉ là một tỉ số vô hướng đã detach, không có gradient chảy ngược vào nó (có unit test xác nhận `λ_con` là `float` Python). Điểm khác biệt này phải nêu rõ ở Chương 3.

***Mã nguồn (rút gọn):***

```python
def gradient_norm_ratio(L_rec, L_con, shared_parameters, eps=1e-8):
    parameters = list(shared_parameters)
    # allow_unused=True: tham số không nằm trên đường của loss trả về None -> bỏ qua, không crash
    gradients_rec = torch.autograd.grad(L_rec, parameters, retain_graph=True, allow_unused=True)
    gradients_con = torch.autograd.grad(L_con, parameters, retain_graph=True, allow_unused=True)
    ...
    return (G_rec / (G_con + eps)).item(), G_rec.item(), G_con.item()
```

**Ba quyết định kỹ thuật cần giải thích khi bảo vệ:**

1. **`retain_graph=True` ở cả hai lần gọi.** Hàm phải được gọi *trước* `L_total.backward()`; đồ thị được giữ nguyên nên `backward()` sau đó vẫn chạy bình thường. Có unit test riêng cho điểm này.

2. **Chuẩn Frobenius cộng dồn ở `float64`.** Vì `λ̂` là một *tỉ số*, sai số cộng dồn của `float32` bị khuếch đại; thêm nữa GPU Ampere trở lên có thể dùng TF32 và thứ tự cộng khác CPU. Ép về `float64` giúp `λ` ổn định và so sánh được giữa 2 môi trường. Chi phí không đáng kể vì Encoder chỉ có **212.037** tham số.

3. **`shared_parameters` mặc định là `model.encoder`.** Kế hoạch ghi rõ W là "tham số Encoder dùng chung". Ghi chú trung thực: `embedding` và `branches` cũng nằm trên đường của cả hai loss, nhưng kế hoạch chỉ định "Encoder" nên lấy đúng `model.encoder`. Chọn tập rộng hơn sẽ cho `λ̂` khác — cần ghi rõ đã chọn tập nào khi báo cáo.

**Chặn biên `lambda_min`/`lambda_max`:** bắt buộc phải có. Khi latent của `x` và `x'` hội tụ về gần nhau thì `G_con → 0` và `λ̂ → ∞`, làm `L_total` nổ. Đây là rủi ro thật chứ không phải phòng xa thừa — số đo ở mục 5 cho thấy `G_con ≈ 0,0014` trong khi `G_rec ≈ 0,35`.

**`update_every`:** chỉ tính lại `λ̂` sau mỗi N bước để giảm chi phí (xem mục 5).

---

<a id="sanity3"></a>
### 3. Sanity check Gate activation

Theo yêu cầu bắt buộc của kế hoạch: theo dõi giá trị `g` trung bình, nếu hội tụ về ~1 (Gate mở hết) thì tăng `lambda_sparse`.

Lớp `GateActivationMonitor` phát hiện khi `g_mean ≥ nguong_mo` (mặc định 0,95) trong `kien_nhan` lần liên tiếp (mặc định 3), rồi đề xuất `lambda_sparse × he_so_tang` (mặc định ×10). Chuỗi bị ngắt quãng thì đếm lại từ đầu.

**Quyết định thiết kế cần bảo vệ:** mặc định monitor **chỉ phát hiện và đề xuất**, KHÔNG tự đổi `lambda_sparse` giữa chừng.

| | Lợi | Hại |
| :--- | :--- | :--- |
| Chỉ đề xuất *(mặc định)* | Siêu tham số giữ một giá trị duy nhất suốt một lần chạy → kết quả tái lập được, viết vào báo cáo được | Phải chạy lại thủ công khi có cảnh báo |
| `auto_apply=True` | Không phải can thiệp | `lambda_sparse` trong báo cáo không còn là một con số duy nhất; phải ghi lại toàn bộ lịch sử thay đổi |

Ngưỡng 0,95 là **giá trị khởi điểm có cơ sở** (sigmoid đã bão hòa), không phải hằng số tuyệt đối.

---

<a id="unittest4"></a>
### 4. Unit test

`test_composite_loss.py` — **28 test, chạy trong vài giây, không cần dataset** (dùng mô hình giả nhỏ mô phỏng đúng giao diện `MS1DCNNAE`: `forward(ids, return_latent=True) -> (reconstruction, z_tilde, g)` và `encode(ids) -> (z_tilde, g)`).

| Nhóm | Số test | Nội dung kiểm tra |
| :--- | :---: | :--- |
| 1. Không phá code cũ | 7 | `fixed_composite_loss` khớp bit với bản gốc SV1; trả về **đúng 4 khóa**; vòng lặp `for name in losses` của notebook chạy được; tham số `reconstruction_loss` (Cross-Entropy) vẫn chạy; `augment_char_ids` giữ `<PAD>` |
| 2. Luồng loss & Adaptive | 15 | `G_rec`/`G_con` khớp chuẩn Frobenius tính thủ công; đúng công thức `λ̂`; `backward()` vẫn chạy sau `autograd.grad`; đúng công thức EMA; `λ_con` không có gradient; `G_rec ≫ G_con → λ̂ > 1`; chặn biên khi `G_con → 0`; `update_every`; đổi mode không làm đổi `L_rec`/`L_sparse` |
| 3. Sanity check Gate | 6 | Cảnh báo đúng sau `kien_nhan` lần; đề xuất ×10; mặc định không tự áp dụng; `auto_apply=True` mới áp dụng; chuỗi ngắt quãng thì đếm lại; `g` bình thường thì không cảnh báo |

***Kết quả chạy:***

```
KET QUA: 28 DAT / 0 HONG (tong 28)
Thiet bi: cpu | torch 2.13.0+cpu
```

![Kết quả unit test](images/sv2_week5_unittest.png)
*Hình 1: Kết quả chạy 28 unit test*

Cách chạy: `python src/python/week5/test_composite_loss.py`

---

<a id="tichhop5"></a>
### 5. Chạy thử tích hợp trên kiến trúc thật

Chạy 24 bước trên dữ liệu thật với kiến trúc hiện tại của SV1 (`embedding_dim=32`, `branch_channels=(256,256,256)`, `channels=(768,69)`, `kernels=(3,9,17)`, `use_gate=True`, Cross-Entropy, denoising 0,05) — **879.079 tham số**, CPU, batch 64.

*(Ghi chú: 879.079 là số tham số của cấu hình 5-seed dùng `kernels=(3,9,17)`. Với mặc định `(3,5,7)` của class thì là 764.391.)*

**5.1. Chi phí tính toán**

| Chế độ | Thời gian/bước | Bội số |
| :--- | :---: | :---: |
| fixed | 1,196 s | — |
| adaptive, `update_every=1` | 1,586 s | ×1,33 |
| adaptive, `update_every=10` | 1,248 s | ×1,04 |

![Chi phí tính toán](images/sv2_week5_chiphi.png)
*Hình 2: Chi phí tính toán của ba chế độ*

Rẻ hơn dự kiến ban đầu (từng ước lượng ~3×) vì `autograd.grad` chỉ lan truyền ngược tới tham số Encoder chứ không đi hết đồ thị.

**5.2. Quỹ đạo `λ_con` — phát hiện quan trọng**

| Bước | `G_rec` | `G_con` | `λ̂` | `λ_con` | `g_mean` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0,04001 | 0,00242 | 16,53 | 2,55 | 0,5010 |
| 5 | 0,35228 | 0,00143 | 246,49 | 55,22 | 0,4928 |
| 9 | 0,22401 | 0,00132 | 169,39 | 101,00 | 0,4908 |
| 13 | 0,21940 | 0,00141 | 155,19 | 130,12 | 0,4725 |
| 17 | 0,23940 | 0,00140 | 171,06 | 136,26 | 0,4536 |
| 21 | 0,20964 | 0,00188 | 111,78 | 139,92 | 0,4466 |
| 24 | 0,20791 | 0,00168 | 123,90 | 135,77 | 0,4409 |

![Quỹ đạo lambda](images/sv2_week5_quydao_lambda.png)
*Hình 3: Chuẩn gradient hai thành phần loss (a) và quỹ đạo `lambda_con` (b)*

`G_rec` lớn hơn `G_con` khoảng **2 bậc**, nên `λ̂ ≈ 120–250` và EMA đưa `λ_con` lên **≈ 136 — gấp hơn 1.360 lần giá trị cố định 0,1 mà SV1 đang dùng**.

**5.3. Hệ quả sau 24 bước**

| Chế độ | `L_rec` | `L_con` | `g_mean` |
| :--- | :---: | :---: | :---: |
| fixed (λ = 0,1) | 2,88186 | 0,010613 | 0,5157 |
| adaptive (λ ≈ 136) | **3,07670** | 0,000729 | 0,4409 |

`L_con` giảm 14 lần nhưng **`L_rec` xấu đi**. Nghĩa là **cân bằng chuẩn gradient không đồng nghĩa với cân bằng tốt cho bài toán**.

**Nhận xét (ghi nhận, chưa kết luận):** rất có thể Fixed sẽ thắng Adaptive ở Ablation Cấu hình 3 vs 4. Đây vẫn là kết quả hợp lệ — kế hoạch yêu cầu *so sánh* Adaptive vs Fixed, không yêu cầu Adaptive phải thắng. Dữ kiện này đã được ghi thẳng vào docstring của `AdaptiveLambdaCon` để người đọc code không mặc định Adaptive tốt hơn. Kết luận chính thức chờ Ablation nhiều seed.

**5.4. Sanity check Gate trên dữ liệu thật**

`g_mean` dao động trong khoảng **0,4409 – 0,5157**, không hội tụ về 1 → **0 cảnh báo**. Gate đang lọc thật sự chứ không mở hết, `lambda_sparse = 1e-5` hiện đủ.

![Sanity check Gate](images/sv2_week5_gate.png)
*Hình 4: Độ mở trung bình của Gate so với ngưỡng cảnh báo 0,95*

---

<a id="tuan11_6"></a>
### 6. Thử nghiệm trước (chưa chính thức) cho Tuần 11: Adaptive vs Fixed

> **Đính chính (14/9/2026):** Ablation của SV1 ở quy mô đầy đủ (toàn bộ Train, 30 epoch, 3 seed) cho kết quả **ngược** với nhận xét "Adaptive có chặn λ ≤ 1 nhỉnh hơn Fixed" bên dưới: C4 (Adaptive, λ ≤ 1) thấp hơn C3 (Fixed λ = 0,1) −0,0038 AUROC, −0,0093 F2 (paired t-test theo seed: p = 0,14 và 0,20 — không có ý nghĩa). Không có bằng chứng Adaptive tốt hơn, nên đề xuất hiện hành là **dùng Fixed λ_con = 0,1** (rẻ hơn, kết quả không kém hơn). Chi tiết và giải thích khả dĩ: [log Tuần 6, Mục 6](../week6/sv2.md#dinhchinh6). Số liệu bên dưới giữ nguyên để đối chiếu.

Để có cơ sở sớm cho **Ablation Cấu hình 3 vs 4 (Tuần 11)**, đã chạy so sánh 3 cấu hình trọng số: 15.000 mẫu Train, 3 epoch, 2 seed (523, 42), đánh giá trên 15.000 mẫu Validation bằng đúng hàm chấm điểm (CE top-5%, temperature 2,0) và cách chọn `T*` tối đa F1 của SV1.

| Cấu hình | AUROC | AUPRC | F1 | FPR | λ cuối |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed (λ = 0,1) | 0,91747 ± 0,00083 | 0,97104 ± 0,00010 | 0,90749 | 32,3% | 0,10 |
| Adaptive, không chặn | 0,88978 ± 0,00125 | 0,95570 ± 0,00082 | 0,90006 | 34,8% | **926,48** |
| **Adaptive, chặn λ ≤ 1** | **0,92412 ± 0,00440** | **0,97305 ± 0,00166** | **0,91126** | **30,5%** | 1,00 |

![So sánh 3 cấu hình](images/sv2_week5_sosanh.png)
*Hình 5: So sánh ba cấu hình trọng số qua 2 seed*

**Nhận xét:**

- **Adaptive không chặn thua Fixed rõ rệt** — −0,0277 AUROC (Welch, p = 0,003). Nguyên nhân: λ chạy tới 926, ép `L_con` quá mạnh làm hỏng khả năng tái tạo.
- **Adaptive có chặn λ ≤ 1 lại nhỉnh hơn Fixed** ở cả ba chỉ số (+0,0066 AUROC, +0,0020 AUPRC, +0,0038 F1) và có FPR thấp nhất. Nhưng với n = 2 seed thì p = 0,27 — **chưa đủ bằng chứng để kết luận**.
- **Kết luận sơ bộ:** cơ chế Adaptive không sai, nhưng tỉ số GradNorm thô cho λ quá lớn với bài toán này; phần **chặn biên mới là yếu tố quyết định**. Cần 5 seed và đủ epoch ở Tuần 11 để chốt.

**Lưu ý:** đây là thử nghiệm **trước lịch**, quy mô rút gọn (15.000 mẫu, 3 epoch, 2 seed) nên các con số tuyệt đối thấp hơn kết quả chính thức của SV1; chỉ dùng để **so sánh tương đối** giữa ba cấu hình.

---

<a id="colab6"></a>
### 7. Lưu ý khi chạy trên Colab/GPU

**Module không cần sửa dòng nào** — viết device-agnostic (`device=input_ids.device`, `device=gradients[0].device`), không hardcode `"cpu"`.

**Vấn đề cần xử lý trước:** `src/notebook.ipynb` hiện **định nghĩa lại** `augment_char_ids` và `fixed_composite_loss` ngay trong cell 43, không `import` từ file `.py`. Nếu chỉ thêm cell import mà không xử lý cell 43, định nghĩa inline sẽ ghi đè bản import (vì chạy sau) → code mới vô hiệu. Cần bỏ 2 định nghĩa inline đó và thay bằng:

```python
import sys; sys.path.insert(0, "/content/ids/src/python/week5")
from composite_loss import (AdaptiveLambdaCon, GateActivationMonitor, augment_char_ids,
                            composite_loss, fixed_composite_loss, gradient_norm_ratio,
                            shared_encoder_parameters)
```

**Khác biệt CPU ↔ GPU đã lường trước:**

| Vấn đề | Ảnh hưởng | Xử lý |
| :--- | :--- | :--- |
| `torch.rand` cùng seed cho dãy khác nhau trên CPU/GPU | Mặt nạ augment khác → `L_con` khác → `λ̂` khác | Bản chất PyTorch. Muốn khớp: sinh mặt nạ trên CPU rồi `.to(device)` |
| TF32 trên GPU Ampere trở lên | Gradient lệch nhẹ, `λ̂` là tỉ số nên bị khuếch đại | `torch.backends.cuda.matmul.allow_tf32 = False` |
| `float64` trong `_frobenius_norm` | GPU tiêu dùng chạy `float64` chậm | Không đáng kể — Encoder chỉ 212.037 tham số |
| AMP / `GradScaler` | Notebook hiện không dùng | Nếu thêm: gọi `gradient_norm_ratio` trên loss **chưa scale** |

**Kỳ vọng:** con số tuyệt đối sẽ không trùng khít bản CPU ở mục 5, nhưng **xu hướng phải giữ** — `G_rec` lớn hơn `G_con` khoảng 2 bậc, `λ` leo lên hàng trăm. Nếu trên GPU `λ` ở lại quanh 1 thì đó là dấu hiệu sai (nhiều khả năng truyền nhầm `shared_parameters`), không phải khác biệt phần cứng.
