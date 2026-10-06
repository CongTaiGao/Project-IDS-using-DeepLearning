
---
## *Tuần 9 (28/9 - 4/10/2026): Kiểm định RQ1 tại điểm vận hành cố định và phân tích đóng góp từng thành phần*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 28/9 - 4/10/2026, nội dung là **Tuần 9 của kế hoạch** (lùi một tuần do nghỉ lễ 2/9).*

> ⚠️ **Toàn bộ số liệu trong log này là của bản chạy thử `v0.2` do SV1 chạy trước để xem kết quả, CHƯA phải số cuối.** Các script đều nhận thư mục kết quả làm tham số, nên khi có bản chính thức chỉ cần chạy lại là mọi bảng và hình tự cập nhật.

Mã nguồn: [src/python/week9/](../../../src/python/week9/) — 3 script

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu và phân công thực tế

**Kế hoạch Tuần 9 — phần SV2:** *"Huấn luyện và thu thập kết quả 3 seeds cho 2 baselines học sâu (Standard 1D-CNN-AE, LSTM-AE)."*

**Thực tế:** SV1 đã chạy cả hai baseline này ở quy mô lớn hơn yêu cầu (**5 shared split** thay vì 3 seed) trên GPU cá nhân, cùng lúc với các mô hình khác, nên SV2 **không chạy lại** để tránh tốn GPU cho số liệu trùng lặp. Phần việc SV2 chuyển sang:

1. **Kiểm định thống kê và bảng RQ1** (vốn là nhiệm vụ Tuần 10 theo kế hoạch) — làm sớm vì đã có dữ liệu.
2. **Phân tích đóng góp từng thành phần**, đặc biệt là câu hỏi mới: Multi-Scale có đóng góp không.
3. **Rà soát code Tuần 9 của SV1** trước khi chạy bản chính thức.

---

## DANH MỤC

### 1. [Multi-Scale có đóng góp không](#ms1)
### 2. [Bảng đóng góp đầy đủ của từng thành phần](#thanhphan2)
### 3. [Chốt ngưỡng ở quy mô đầy đủ](#nguong3)
### 4. [RQ1 tại điểm vận hành cố định](#rq14)
### 5. [Rà soát code Tuần 9 của SV1](#rasoat5)
### 6. [Đính chính kết luận Tuần 8](#dinhchinh6)
### 7. [Đính chính: mũ độ dài của CNN-AE](#mudodai8)
### 8. [Việc tuần tới](#tuantoi7)

---

<a id="ms1"></a>
### 1. Multi-Scale có đóng góp không

SV1 nghi ngờ Multi-Scale không tạo khác biệt và đã bổ sung hai cấu hình vào Ablation để bật/tắt nó ở **hai mức**:

| Cấu hình | Kiến trúc | Gate | L_con |
| :--- | :--- | :---: | :---: |
| C1 Baseline | đa tỉ lệ, kernel 3/9/17 | — | — |
| CNN-AE | **một tỉ lệ, kernel 17** | — | — |
| C3 + L_con | đa tỉ lệ | ✓ | ✓ |
| CNN-AE + Gate + L_con | **một tỉ lệ** | ✓ | ✓ |

**Kiểm chứng trước khi tin số:** `make_w6` có đọc `cfg.get("branch_channels")` và `cfg.get("kernels")`, và số tham số trong CSV là **896.841** cho bản một tỉ lệ so với **874.249** cho bản đa tỉ lệ — khớp chính xác con số SV2 tự đếm độc lập. Vậy cấu hình một nhánh **đã chạy thật**, không bị rơi về mặc định.

| Bước | ΔF2 | ΔAUROC | p |
| :--- | :---: | :---: | :---: |
| Multi-Scale ở mức nền (C1 − CNN-AE) | −0,0005 | **−0,0022** | 0,39 |
| Multi-Scale ở mức đầy đủ (C3 − CNN-AE+Gate+L_con) | +0,0021 | +0,0005 | 0,74 |

**Multi-Scale không đóng góp gì đo được.** Ở mức nền bản một tỉ lệ còn nhỉnh hơn. Kết luận này khớp với nghi ngờ của SV1.

---

<a id="thanhphan2"></a>
### 2. Bảng đóng góp đầy đủ của từng thành phần

Tất cả đều **ghép cặp theo seed** (các cấu hình chạy trên cùng bộ seed và cùng shared split) — [phan_tich_thanh_phan.py](../../../src/python/week9/phan_tich_thanh_phan.py).

![Đóng góp từng thành phần](images/sv2_week9_thanh_phan.png)

| Thành phần | ΔF2 | ΔAUROC | Thời gian thêm | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| Multi-Scale | ~0 | ~0 | +15…32 s | **không đóng góp** |
| Gate | +0,0023 (3/3) | +0,0020 (p = 0,052) | +6 s | rất nhỏ nhưng nhất quán |
| **L_con** | **+0,0148 (p = 0,004)** | **+0,0176 (p = 0,001)** | +165 s | **đóng góp chính** |
| Adaptive | **−0,0099 (p = 0,025)** | −0,0057 (p = 0,064) | ~0 | **có hại, đã có ý nghĩa** |
| **Fine-tune** | **+0,0066 (5/5, p = 0,0008)** | **+0,0056 (p = 0,0004)** | +216 s | **có ích thật** |

**Ba điều rút ra:**

1. **`L_con` có tác dụng trên cả hai kiến trúc** — trên nền một tỉ lệ vẫn +0,0169 AUROC (p = 0,039). Đây là đóng góp thật, không phụ thuộc kiến trúc.
2. **Adaptive nay đã có ý nghĩa thống kê là *có hại*** (ΔF2 −0,0099, p = 0,025, 0/3 seed). Ba tuần trước con số này chưa đủ ý nghĩa; nay đủ. Nên bỏ khỏi cấu hình chính và giữ lại trong Ablation như một kết quả âm tính.
3. **Fine-tune nên giữ**, ngược với dự định bỏ của SV1: 5/5 seed đều tăng, p ≤ 0,0008.

**Không mâu thuẫn giữa (2) và (3):** giai đoạn fine-tune dùng `beta = 0,99999` nên λ gần như đứng yên — thực chất là λ cố định. Còn cấu hình C4 dùng `beta = 0,9`, λ chạy tự do. Hai thứ khác nhau dù cùng tên "Adaptive".

**Fine-tune +0,0066 là hiệu ứng của riêng phần huấn luyện thêm.** Bản nháp trước của mục này viết rằng con số này còn gộp cả việc đổi cách chấm điểm. **Nhận định đó sai.** Đọc lại code (`make_dl`, dòng gán `model.score_*`) thì mô hình nền **đã được chấm bằng đúng công thức của `mslg_ft_cfg`**, kể cả `fit_mslg_score` cho điểm phần dư latent. Dữ liệu cũng xác nhận điều này: 10,9% điểm thô `MSLG-CAE_base` mang giá trị âm, mà điểm chỉ âm được khi đã qua bước chuẩn hoá latent của công thức fine-tune. Vậy hai giai đoạn được chấm cùng một kiểu, và phần chênh lệch chỉ đến từ 12 epoch huấn luyện thêm (denoising 0,10 và label smoothing 0,005). Đề nghị A4 gửi SV1 là thừa.

---

<a id="nguong3"></a>
### 3. Chốt ngưỡng ở quy mô đầy đủ

Tuần 8 SV2 viết module chốt ngưỡng theo nhiều chính sách nhưng chỉ chạy được trên điểm thô rút gọn. Tuần này SV1 đã **xuất điểm thô 5 split**, nên chạy lại được ở quy mô thật — và **không phải huấn luyện lại gì** ([nguong_quy_mo_day_du.py](../../../src/python/week9/nguong_quy_mo_day_du.py), dùng lại module Tuần 8).

Quy trình đúng như khi triển khai: **chốt ngưỡng trên Validation, đo trên Test**.

![Điểm vận hành](images/sv2_week9_diem_van_hanh.png)

MSLG-CAE, trung bình 5 split:

| Chính sách | Recall | Precision | Báo động giả / 10.000 request lành tính |
| :--- | :---: | :---: | ---: |
| `max_f2` (đang dùng) | 99,1% | 0,938 | **2.032** |
| `max_f1` | 97,9% | 0,961 | 1.253 |
| `fpr<=0.10` | 96,8% | 0,968 | 997 |
| `fpr<=0.05` | 89,6% | 0,982 | 506 |
| `fpr<=0.01` | 78,2% | 0,996 | 105 |

**Hai điều quan trọng:**

1. **Ràng buộc FPR chuyển tập rất chắc:** lệch FPR giữa Validation và Test chỉ 0,001–0,006. Cam kết "không quá 10% báo động giả" giữ được trên dữ liệu mới.
2. **`max_f2` đang quá tốn.** Để lấy thêm 2,3 điểm Recall (96,8% → 99,1%), phải trả thêm **hơn 1.000 báo động giả trên mỗi 10.000 request lành tính**. Đó là cái giá mà người vận hành hệ thống phải chịu hằng ngày.

Một minh hoạ đắt giá cho vấn đề của `max_f2`: **LOF ở chính sách này thoái hoá hoàn toàn — FPR = 100%**, tức báo mọi request là tấn công, mà F2 vẫn đạt 0,9396 vì tỉ lệ tấn công trong dữ liệu là 75,7%.

---

<a id="rq14"></a>
### 4. RQ1 tại điểm vận hành cố định

So sánh ở cùng ràng buộc FPR công bằng hơn so ở `argmax F2`, vì khi đó **mọi mô hình đều bị buộc trả cùng một mức báo động giả**. Tại **FPR ≤ 10%**, Recall trên Test, ghép cặp theo split:

![RQ1 tại FPR ≤ 10%](images/sv2_week9_rq1.png)

| MSLG-CAE so với | ΔRecall | Số split thắng | p |
| :--- | :---: | :---: | :---: |
| CNN-AE | **+0,111** | 5/5 | 0,0002 |
| LOF | **+0,060** | 5/5 | 0,0000 |
| One-Class SVM | **+0,032** | 5/5 | 0,0001 |
| MSLG-CAE chưa fine-tune | **+0,031** | 5/5 | 0,0000 |
| Isolation Forest | **+0,021** | 5/5 | 0,0011 |
| **LSTM-AE** | +0,007 | 3/5 | 0,29 — **hoà** |

Ở mức FPR ≤ 5% thì khoảng cách thu hẹp: Isolation Forest (+0,0002, p = 0,94) và One-Class SVM (−0,0071, p = 0,061) bắt kịp, tức **ở vùng báo động giả rất thấp, baseline cổ điển cạnh tranh được**. Lợi thế của mô hình học sâu thể hiện rõ ở vùng FPR 10% trở lên.

**Đề xuất:** lấy bảng ở FPR ≤ 10% làm **bảng RQ1 chính** trong báo cáo, thay cho bảng ở `max_f2`.

---

<a id="rasoat5"></a>
### 5. Rà soát code Tuần 9 của SV1

Bản trên nhánh `test` (commit `ed8511f`) là bản chạy thử. SV2 so từng cell với `main` và tìm được 5 điểm, đã gửi SV1 trước khi chạy bản chính thức:

| Mức | Vấn đề |
| :---: | :--- |
| 🔴 | `cnn_cfg["score_length_power"]` quay lại −0,8; bản sửa thành 0,0 nằm ở commit `0f9eef6` trên `main` chưa được merge |
| 🔴 | **"CNN-AE" đang có hai con số**: bảng 5 split cho AUROC 0,9429 (`train_epoch`, không denoising), bảng Ablation cho 0,9608 (`run_w6`, có denoising 0,05) — chênh 0,018 cho cùng kiến trúc |
| 🟡 | Ablation và bảng 5 split dùng đường huấn luyện và cách chấm điểm khác nhau → không so chéo được, phải ghi rõ |
| ~~🟡~~ | ~~Hiệu ứng fine-tune còn gộp huấn luyện thêm và đổi cách chấm điểm~~. **Sai, đã rút lại** (xem Mục 2): mô hình nền vốn đã được chấm bằng công thức fine-tune |
| 🟢 | Cột `Latency (ms/mẫu)` là thông lượng đầu-cuối ở batch 256, khác với độ trễ từng request SV2 đo ở Tuần 8 — cần đặt tên rõ và ghi batch size |

Điểm thứ hai đáng chú ý ở chỗ: chênh lệch 0,018 giữa hai bản CNN-AE gợi ý **denoising có thể giúp ở quy mô đầy đủ** — ngược với thí nghiệm rút gọn của SV2 ở Tuần 8 (denoising làm giảm 0,008). Chưa kết luận; nếu SV1 cho CNN-AE ở bảng 5 split dùng denoising thì tự khắc có câu trả lời.

---

<a id="dinhchinh6"></a>
### 6. Đính chính kết luận Tuần 8

Log Tuần 8, Mục 4.4 viết: *"trong bước +0,0153 từ CNN-AE lên C1, denoising không phải yếu tố chính nên phần lớn là do đa tỉ lệ"*.

**Sai.** Đó là suy luận loại trừ chứ không phải đo trực tiếp. Thí nghiệm bật/tắt Multi-Scale của SV1 đo thẳng thì MS **bằng 0**. Phần chênh lệch đó đến từ những khác biệt khác giữa hai đường huấn luyện (denoising, cách chấm điểm, số epoch) — xem Mục 5.

Bài học: khi không đo trực tiếp được thì phải ghi rõ là suy luận, và **không dùng suy luận loại trừ để gán nguyên nhân** khi còn nhiều biến chưa kiểm soát.

---

<a id="mudodai8"></a>
### 7. Đính chính: mũ độ dài của CNN-AE — SV1 đúng, SV2 sai

Tuần 8 SV2 đo ở quy mô rút gọn (15.000 mẫu, 3 epoch, 3 seed) và kết luận `score_length_power = −0,8` làm hại, nên đã sửa thành 0 trên nhánh chính. SV1 phản hồi rằng chạy bên mình thì −0,8 lại tốt hơn.

**Cách giải quyết dứt điểm mà không phải huấn luyện lại:** mũ độ dài chỉ là một phép nhân hậu kỳ

```
điểm = điểm_gốc × (độ_dài / max_len) ^ p
```

Biết `p` đã dùng và lấy lại được độ dài từng mẫu qua `test_ids` trong file điểm thô, có thể **khôi phục điểm gốc** rồi áp lại bất kỳ `p` nào khác. Nhờ vậy quét được cả dải giá trị trên **5 split quy mô đầy đủ** chỉ trong vài giây ([quet_mu_do_dai.py](../../../src/python/week9/quet_mu_do_dai.py)).

Script có bước tự kiểm tra: áp lại đúng mũ cũ phải cho ra đúng AUROC gốc đến 1e-9 — nếu công thức khôi phục sai thì dừng ngay.

| Mũ độ dài | AUROC (5 split) | Δ so với −0,8 | Số split tốt hơn | p (ghép cặp) |
| :--- | :---: | :---: | :---: | :---: |
| -0,80 ← đang dùng | 0,94291 | — | — | — |
| -0,40 | 0,94280 | -0,00011 | 2/5 | 0,8221 |
| -0,20 | 0,94200 | -0,00091 | 1/5 | 0,1732 |
| 0,00 | 0,94078 | -0,00213 | 0/5 | 0,0246 |
| 0,15 | 0,93964 | -0,00327 | 0/5 | 0,0063 |
| 0,30 | 0,93833 | -0,00457 | 0/5 | 0,0019 |
| 0,50 | 0,93640 | -0,00651 | 0/5 | 0,0005 |

**−0,8 là giá trị tốt nhất trong dải đã quét.** Đặt về 0 làm giảm 0,0021 AUROC, **0/5 split tốt hơn, p = 0,025**. Đặt dương còn tệ hơn nữa.

**SV2 đã hoàn lại thay đổi trong notebook** về −0,8 và thêm hộp đính chính vào [log Tuần 8](../week8/sv2.md#cnnae4).

**Vì sao kết quả rút gọn lại ngược?** Ở 15.000 mẫu và 3 epoch, mô hình chưa hội tụ nên quan hệ giữa độ dài request và sai số tái tạo khác hẳn khi huấn luyện đủ. Đây là lần thứ hai trong hai tuần một kết luận từ quy mô rút gọn không đứng vững ở quy mô đầy đủ (lần trước là denoising).

**Bài học, ghi lại để không lặp:** kết quả ở quy mô rút gọn chỉ nên dùng để **loại trừ** giả thuyết hoặc để chọn hướng thử, **không dùng để chốt siêu tham số**. Mọi siêu tham số đụng tới chấm điểm đều có thể quét lại từ điểm thô ở quy mô đầy đủ với chi phí gần như bằng không — nên từ nay cứ làm theo cách đó.

---

<a id="tuantoi7"></a>
### 8. Việc tuần tới

- Chạy lại toàn bộ phân tích khi SV1 có **bản chính thức** — chỉ cần trỏ script vào thư mục kết quả mới.
- Theo kế hoạch Tuần 10: hoàn thiện bảng RQ1 kèm p-value (phần lớn đã làm sớm ở log này) và chạy baseline cổ điển.
- Bổ sung bảng RQ1 theo ràng buộc FPR vào dàn ý Chương 4.
- Theo dõi câu hỏi mở về denoising ở quy mô đầy đủ (Mục 5).
