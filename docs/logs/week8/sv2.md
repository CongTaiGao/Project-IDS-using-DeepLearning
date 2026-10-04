
---
## *Tuần 8 (21/9 - 27/9/2026): Đo độ trễ suy luận, chốt ngưỡng T\* theo chính sách và chẩn đoán baseline CNN-AE*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 21/9 - 27/9/2026, nội dung là **Tuần 8 của kế hoạch** (lùi một tuần do nghỉ lễ 2/9).*

Mã nguồn: [src/python/week8/](../../../src/python/week8/) — 6 script

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu (theo kế hoạch):

**[SV2]** Lập trình module đo **Inference Latency (ms/request)** và **GPU VRAM Footprint** thực tế khi suy luận. Sản phẩm chung của tuần: script tự động chốt ngưỡng T\* từ Validation Set.

Phát sinh thêm trong tuần: SV1 gửi CSV kết quả từng seed, bổ sung baseline **CNN-AE** và nhờ tìm nguyên nhân baseline này yếu; đồng thời báo vấn đề **chạy 5 split mất 8–9 giờ trên Colab và hay bị ngắt**.

---

## DANH MỤC

### 1. [Xác minh lại toàn bộ kết quả từ CSV từng seed](#xacminh1)
### 2. [Module đo độ trễ suy luận và VRAM](#dotre2)
### 3. [Module chốt ngưỡng T\* theo chính sách](#nguong3)
### 4. [Chẩn đoán baseline CNN-AE](#cnnae4)
### 5. [Thời gian chạy trên Colab: điểm nghẽn nằm ở đâu](#colab5)
### 6. [Trả lời ba câu hỏi của SV1](#traloi6)
### 7. [Việc tuần tới](#tuantoi7)

---

<a id="xacminh1"></a>
### 1. Xác minh lại toàn bộ kết quả từ CSV từng seed

Tuần 7 SV2 phải trích số từ output notebook vì chưa có CSV. Tuần này SV1 đã xuất CSV, nên việc đầu tiên là **đối chiếu hai nguồn** ([kiem_dinh_tu_csv.py](../../../src/python/week8/kiem_dinh_tu_csv.py)):

| Kiểm tra | Kết quả |
| :--- | :--- |
| CSV so với bảng SV2 trích từ notebook (6 chỉ số × 6 mô hình × 5 split) | **Khớp toàn bộ**, sai số < 1e-6 |
| Ablation nay đã có tập Test | Gate −0,0002 F2 (p = 0,81); **L_con +0,0139 F2 (p = 0,008)**; Adaptive −0,0075 F2 (p = 0,12) |
| Ngưỡng Validation → Test | Lệch F2 **≤ 0,0009** ở cả 6 mô hình; lệch lớn nhất 0,0021 |

Hai kết luận:

1. Cách trích số từ output notebook ở Tuần 7 là **đáng tin** — không có sai lệch nào.
2. **Ngưỡng chuyển tập rất tốt.** Điều này bác bỏ nghi ngờ của SV1 rằng CNN-AE yếu là do "ngưỡng T\* chọn trên Validation theo F2" — ngưỡng chuyển tốt cho *mọi* mô hình, kể cả CNN-AE. Nguyên nhân nằm chỗ khác (Mục 4).

Ablation trên tập Test lặp lại đúng kết luận đã có từ Tuần 6 qua ba lần chạy khác nhau: Gate không đóng góp đo được, `L_con` là nguồn cải thiện, Adaptive không giúp thêm.

---

<a id="dotre2"></a>
### 2. Module đo độ trễ suy luận và VRAM (nhiệm vụ chính theo kế hoạch)

Tuần 7 kết luận MSLG-CAE và LSTM-AE **ngang nhau về chất lượng**, nên lập luận còn lại cho mô hình đề xuất là **chi phí suy luận**. Nhưng Tuần 7 mới đo được *thời gian một bước huấn luyện*, không dùng để nói về triển khai được.

[do_do_suy_luan.py](../../../src/python/week8/do_do_suy_luan.py) đo: ms/request ở nhiều cỡ batch, thông lượng (request/giây), số tham số, dung lượng trọng số, và **VRAM đỉnh** khi suy luận.

Ba điểm kỹ thuật đã xử lý trong script, vì thiếu một trong ba là ra số sai:

1. **Bỏ 5 lần chạy đầu** (warmup) — lần đầu còn cấp phát bộ nhớ và biên dịch kernel.
2. **Lấy trung vị** thay vì trung bình — một lần giật của hệ điều hành không kéo lệch kết quả.
3. **`torch.cuda.synchronize()` trước khi bấm giờ** — lệnh CUDA chạy bất đồng bộ; thiếu bước này sẽ đo ra số nhanh giả vì chỉ đo thời gian *gửi lệnh*.

> **Đính chính trong ngày 28/9:** bản đo đầu tiên chạy **song song với một thí nghiệm huấn luyện đang chiếm hết CPU**, cho ra 30,3 ms/request cho MSLG-CAE và 157,7 ms cho LSTM-AE (tỉ lệ ×5,20). Đo lại khi máy rảnh thì con số nhỏ hơn khoảng 10 lần **và thứ hạng giữa các mô hình cũng đổi**. Bảng dưới đây là bản đo lại; script đã được bổ sung cảnh báo phải chạy khi máy rảnh. Bài học: độ trễ ở batch nhỏ chỉ vài mili giây nên cực kỳ nhạy với tải nền — luôn kiểm tra máy có đang chạy gì khác không trước khi đo.

![Độ trễ suy luận](images/sv2_week8_do_tre.png)

| Mô hình | batch 1 (từng request) | batch 32 | batch 256 | Tham số | Trọng số |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **MSLG-CAE** | **3,05 ms** | 2,88 ms | 3,01 ms | 879.079 | 3,36 MB |
| CNN-AE | 8,06 ms (×2,64) | 3,96 ms | 3,04 ms | 896.841 | 3,43 MB |
| LSTM-AE | 7,65 ms (×2,51) | **1,53 ms** | **1,44 ms** | 176.836 | 0,68 MB |

**Đọc kết quả — và kết luận này ngược với bản đo sai trước đó:**

1. **Ở batch 1** (IDS xử lý từng request tới): MSLG-CAE nhanh nhất, **3,05 ms**; LSTM-AE chậm hơn 2,5 lần vì phải chạy tuần tự qua 216 bước thời gian.
2. **Từ batch 32 trở lên thì đảo chiều: LSTM-AE nhanh hơn MSLG-CAE khoảng 2 lần** (1,53 ms so với 2,88 ms). Lý do: chi phí tuần tự của LSTM được chia đều cho cả batch, trong khi MSLG-CAE có khối lượng tính toán lớn hơn hẳn (5 lần tham số, ba nhánh tích chập) nên không giảm được theo batch.
3. MSLG-CAE gần như **không đổi theo batch** (3,05 → 2,88 → 3,01 ms), tức nó đã bão hoà năng lực tính toán của CPU ngay từ batch nhỏ.

**Hệ quả cho báo cáo:** lập luận "mô hình đề xuất nhanh hơn" **chỉ đúng ở chế độ xử lý từng request**. Nếu hệ thống gom lô thì LSTM-AE lại nhanh hơn. Phải nói rõ chế độ, không được nói chung chung.

### Kết quả trên GPU T4 — và kết luận đổi lần nữa

Chạy lại đúng script đó trên Colab (Tesla T4, torch 2.11 + CUDA 12.8). Output nguyên văn lưu ở [do_do_suy_luan_t4_output.txt](../../../src/python/week8/ket_qua/do_do_suy_luan_t4_output.txt), số trong bảng do [doc_ket_qua_gpu.py](../../../src/python/week8/doc_ket_qua_gpu.py) đọc lại từ file đó.

![Độ trễ và VRAM trên T4](images/sv2_week8_gpu.png)

| Mô hình | batch 1 | batch 32 | batch 256 | VRAM batch 256 | Thông lượng cao nhất |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MSLG-CAE | 1,766 ms | 0,151 ms | 0,084 ms | **186 MB** | 11.950 req/s |
| CNN-AE | **0,768 ms** | 0,092 ms | 0,081 ms | **181 MB** | 12.342 req/s |
| LSTM-AE | 1,368 ms | **0,058 ms** | **0,051 ms** | 669 MB | **19.439 req/s** |

**Trên GPU, MSLG-CAE là mô hình CHẬM NHẤT trong ba mô hình, ở mọi cỡ batch.** Ngược hẳn với kết quả CPU. Lý do: trên CPU, chuỗi 216 bước tuần tự của LSTM là gánh nặng; trên GPU, mỗi bước LSTM rất nhỏ (hidden 128) nên chi phí tuần tự bị che lấp, trong khi MSLG-CAE có ba nhánh tích chập với 768 kênh nên khối lượng tính toán lớn hơn hẳn.

**Ba điều rút ra:**

1. **Lập luận "mô hình đề xuất nhanh hơn" không đứng vững trên GPU.** Phải bỏ khỏi báo cáo, hoặc nói rõ là chỉ đúng khi triển khai trên CPU và xử lý từng request.
2. **Độ trễ không còn là tiêu chí phân biệt:** cả ba đều dưới 2 ms mỗi request ở batch 1, tức trên 500 request/giây. Với một IDS thì cả ba đều thừa nhanh.
3. **Lợi thế thật của MSLG-CAE là bộ nhớ:** ở batch 256 nó dùng **186 MB VRAM so với 669 MB của LSTM-AE — ít hơn 3,6 lần**, dù nhiều tham số hơn 5 lần. Lý do: LSTM phải giữ trạng thái ẩn của cả 216 bước thời gian cho lan truyền, còn tích chập thì không. Đây mới là luận cứ triển khai nên dùng: **chạy được nhiều luồng song song hơn trên cùng một GPU**.

*Ghi chú: số CPU ở bảng trên đo trên máy cá nhân 8 luồng, số GPU đo trên Colab T4 — hai môi trường khác nhau nên chỉ so trong cùng một bảng, không so chéo.*

---

<a id="nguong3"></a>
### 3. Module chốt ngưỡng T\* theo chính sách

Notebook hiện chỉ có một cách chốt ngưỡng: `argmax F2` trên Validation. Tuần 7 SV2 đã chỉ ra hai vấn đề: đường F2 rất phẳng quanh cực đại, và với tỉ lệ tấn công 75,7% thì F2 tại argmax chỉ nhỉnh hơn mức "báo tất cả là tấn công" (0,9397).

[chot_nguong.py](../../../src/python/week8/chot_nguong.py) bổ sung các chính sách `max_f1`, `max_f2`, `fpr<=x`, `recall>=x`, `precision>=x`, rồi kiểm tra bằng cách **chia đôi tập**: nửa A đóng vai Validation (chốt ngưỡng), nửa B đóng vai Test (xem ngưỡng có giữ được cam kết không).

![Chính sách chốt ngưỡng](images/sv2_week8_chinh_sach_nguong.png)

| Chính sách | Recall (nửa B) | Precision | FPR | Lệch FPR A→B |
| :--- | :---: | :---: | :---: | :---: |
| `max_f2` (đang dùng) | 0,9911 | 0,7754 | **0,8865** | 0,0084 |
| `max_f1` | 0,8987 | 0,9022 | 0,3008 | 0,0156 |
| **`fpr<=0.05`** | 0,7282 | 0,9785 | **0,0496** | **0,0036** |
| `fpr<=0.10` | 0,7945 | 0,9626 | 0,0954 | 0,0087 |
| `fpr<=0.20` | 0,8588 | 0,9343 | 0,1866 | 0,0134 |
| `recall>=0.99` | 0,9883 | 0,7810 | 0,8556 | 0,0094 |

*MSLG-CAE cấu hình C2, quy mô rút gọn, 3 seed. Đây là mô hình yếu hơn bản đầy đủ nhiều nên đọc **xu hướng**, không đọc giá trị tuyệt đối.*

**Hai điều rút ra:**

1. **Ràng buộc FPR chuyển tập rất chắc**: chốt `fpr<=0.05` trên nửa A thì sang nửa B đo được 0,0496 — lệch 0,0036. Cam kết "không quá 5% báo động giả" giữ được trên dữ liệu mới.
2. `max_f2` ở quy mô này **thoái hoá**: đẩy FPR lên 0,89 để lấy Recall 0,99.

**Đề xuất cho báo cáo:** giữ `max_f2` làm điểm vận hành chính (đúng mục tiêu ưu tiên không bỏ sót của IDS), nhưng **kèm một bảng theo ràng buộc FPR** (1%, 5%, 10%). Người vận hành hệ thống sẽ hỏi "mỗi ngày phải xử lý bao nhiêu báo động giả", không hỏi F2 bằng bao nhiêu.

**Cần SV1 hỗ trợ:** xuất **điểm thô** (`s_val`, `s_test`) của 5 split. Có điểm thô thì mọi phân tích ngưỡng làm lại được **mà không cần huấn luyện lại** — đáng so với chi phí lưu vài MB.

---

<a id="cnnae4"></a>
### 4. Chẩn đoán baseline CNN-AE

### 4.1. Triệu chứng và khoanh vùng

| | CNN-AE | MSLG-CAE |
| :--- | ---: | ---: |
| AUROC (Test) | 0,9429 | 0,9838 |
| F2 | 0,9458 | 0,9800 |
| FPR | **0,616** | 0,203 |
| Báo động giả mỗi split | **7.863** | 2.594 |
| Số tham số | **896.841** | 879.079 |

Ba điều đọc được ngay, trước khi chạy bất cứ thí nghiệm nào:

1. **Không phải thiếu dung lượng** — CNN-AE còn nhiều tham số hơn MSLG-CAE.
2. **Không phải bắt sót tấn công** — Recall theo từng loại vẫn tốt (SQL Injection 0,974).
3. **Không phải lỗi ngưỡng** — Mục 1 đã chứng minh ngưỡng chuyển tập tốt.

Vấn đề là **phân tách**: phải hạ ngưỡng tới mức báo nhầm 62% request lành tính mới đạt Recall cao.

### 4.2. Giả thuyết đầu tiên (cách chấm điểm) — **sai**

`cnn_cfg` đang dùng `score_fraction = 1.0` (trung bình lỗi trên toàn chuỗi) và `score_length_power = -0.8` (mũ âm, cộng điểm cho request ngắn), trong khi MSLG-CAE dùng 0,06 và LSTM-AE dùng 0,2.

Thí nghiệm ([chan_doan_cnn_ae.py](../../../src/python/week8/chan_doan_cnn_ae.py)): huấn luyện CNN-AE **một lần**, rồi chấm điểm lại 5 kiểu trên **cùng mô hình đó** — khác biệt chỉ có thể đến từ cách chấm.

![Chẩn đoán CNN-AE](images/sv2_week8_cnn_ae.png)

| Cách chấm điểm | AUROC (3 seed) | Δ so với bản SV1 | p (paired) |
| :--- | :---: | :---: | :---: |
| bản của SV1 (toàn chuỗi, mũ độ dài −0,8) | 0,92112 | — | — |
| **toàn chuỗi, bỏ mũ độ dài** | **0,92706** | **+0,0059** | **0,011** |
| top 20% (như LSTM-AE) | 0,92610 | +0,0050 | 0,008 |
| top 6% (như MSLG-CAE) | 0,92545 | +0,0043 | 0,037 |
| top 5% (như PILOT Tuần 6) | 0,92410 | +0,0030 | 0,078 |

**Giả thuyết này sai về mặt độ lớn.** Bốn cách chấm khác đều tốt hơn bản hiện tại ở **3/3 seed** và khác biệt có ý nghĩa thống kê, nhưng mức cải thiện lớn nhất chỉ **+0,0059 AUROC** — trong khi khoảng cách giữa CNN-AE và MSLG-CAE là **0,041**. Cách chấm điểm giải thích được chưa tới 15% khoảng cách đó.

Có một chi tiết trông như nên sửa: `score_length_power = −0,8` (mũ âm, cộng điểm cho request ngắn) ở quy mô rút gọn cho AUROC thấp hơn so với đặt 0.

> **Đính chính 4/10/2026 — kết luận này SAI khi đo ở quy mô đầy đủ.** Xem [log Tuần 9, Mục 8](../week9/sv2.md#mudodai8): quét lại mũ độ dài trên điểm thô 5 split thì **−0,8 là giá trị tốt nhất**, đặt về 0 làm giảm 0,0021 AUROC (0/5 split tốt hơn, p = 0,025). Thay đổi trong notebook đã được hoàn lại.

### 4.3. Giả thuyết thứ hai (thiếu denoising) — **cũng sai**

Con số đáng ngờ tiếp theo nằm ở loss huấn luyện: sau 3 epoch, `L_rec` của CNN-AE tụt xuống **0,0039**, trong khi LSTM-AE ở cùng quy mô dừng ở **0,68** — cao hơn 170 lần. Một autoencoder tái tạo gần như hoàn hảo thì **tái tạo tốt cả mẫu tấn công**, nên sai số tái tạo không còn phân biệt được gì.

Đọc lại code thì thấy khác biệt thật: `train_epoch` (dùng cho CNN-AE và LSTM-AE) đưa **đầu vào sạch** vào mô hình, còn MSLG-CAE đi qua `train_adaptive` có **denoising 5%** — che ngẫu nhiên ký tự thành `<UNK>` rồi bắt khôi phục bản gốc. Denoising chính là thứ ngăn autoencoder học hàm đồng nhất.

Thí nghiệm: giữ nguyên mọi thứ, chỉ bật denoising 0,05, cùng 3 seed, cùng ngân sách 3 epoch.

| | Không denoising | Denoising 0,05 | Δ |
| :--- | :---: | :---: | :---: |
| `L_rec` cuối | 0,0039 | 0,0571 | mô hình **không còn chép được** |
| AUROC (bản chấm điểm của SV1) | **0,92112** | 0,91288 | **−0,0082** |
| AUROC (bản chấm điểm tốt nhất) | **0,92706** | 0,92103 | −0,0060 |

**Denoising làm đúng việc của nó** — loss tái tạo tăng gấp 15 lần, mô hình không còn chép được — **nhưng AUROC lại hơi kém đi.** Giả thuyết thứ hai cũng sai.

*Giới hạn cần ghi rõ:* ở 3 epoch, bản có denoising đang giải bài toán khó hơn nên có thể chưa hội tụ; ở 50 epoch như cấu hình thật kết quả có thể khác. Nhưng **với cùng ngân sách huấn luyện thì denoising không giúp**, nên không có cơ sở để đổi cách huấn luyện của SV1.

### 4.4. Câu trả lời: CNN-AE **không hỏng**, nó đúng là baseline thiếu hai đóng góp của mô hình đề xuất

Thay vì đoán tiếp, hãy phân rã khoảng cách bằng chính các số đã có trên tập Test (Ablation và bảng 5 split của SV1):

| Bước | AUROC | Δ | Nội dung thêm vào |
| :--- | :---: | :---: | :--- |
| CNN-AE | 0,9429 | — | một tỉ lệ (kernel 17), không denoising, không L_con |
| → C1 Baseline | 0,9582 | **+0,0153** | đa tỉ lệ (kernel 3/9/17) + denoising |
| → C3 + L_con | 0,9755 | **+0,0173** | Latent Consistency Loss |
| → MSLG-CAE đầy đủ | 0,9838 | +0,0083 | fine-tune + chấm điểm có thành phần latent |
| | | **+0,0409** | |

Hai bước lớn nhất **chính là hai đóng góp của đề tài**. Nói cách khác, CNN-AE yếu **đúng như kỳ vọng**: nó là baseline "1D-CNN-AE chuẩn" theo kế hoạch Tuần 3, và khoảng cách với mô hình đề xuất phân rã gọn gàng thành các thành phần đã được kiểm định riêng.

Kết hợp với Mục 4.3: trong bước +0,0153, denoising **không phải** yếu tố chính (thí nghiệm cho thấy nó không giúp ở cùng ngân sách), nên phần lớn là do **đa tỉ lệ**.

### 4.5. Đã sửa gì trong notebook

~~**Chỉ một thay đổi**: `cnn_cfg["score_length_power"]` từ −0,8 về 0, vì ở quy mô rút gọn giá trị 0 cho AUROC cao hơn ở 3/3 seed (+0,0059, p = 0,011).~~

> **Đính chính 4/10/2026:** thay đổi này **đã được hoàn lại**. Đo lại ở quy mô đầy đủ (5 split, điểm thô thật) thì −0,8 mới là giá trị tốt nhất; đặt về 0 làm giảm 0,0021 AUROC với p = 0,025. Kết quả rút gọn 15.000 mẫu / 3 epoch **không tổng quát hoá được** sang quy mô đầy đủ. Chi tiết ở [log Tuần 9, Mục 8](../week9/sv2.md#mudodai8).

**Không** bật denoising cho CNN-AE và **không** đổi `score_fraction`: thí nghiệm không ủng hộ, và đổi cách huấn luyện của baseline mà không có bằng chứng thì làm hỏng tính so sánh.

*Lưu ý cho SV1:* thay đổi này chỉ có hiệu lực khi chạy lại CNN-AE. Mức cải thiện kỳ vọng nhỏ (~+0,006 AUROC), nên có thể gộp vào lần chạy đầy đủ tiếp theo chứ không cần chạy lại riêng.

---

<a id="colab5"></a>
### 5. Thời gian chạy trên Colab: điểm nghẽn nằm ở đâu

SV1 báo chạy đủ 5 split mất **hơn 6 giờ**, thêm Ablation nữa là 8–9 giờ, và hay mất kết nối giữa chừng. Trước khi tối ưu thì phải biết thời gian đi đâu.

Ba baseline cổ điển chạy trên CPU (sklearn không dùng GPU) nên là nghi phạm hợp lý. SV2 đo thời gian fit ở nhiều cỡ tập rồi ngoại suy bằng hồi quy log-log ([chi_phi_baseline_co_dien.py](../../../src/python/week8/chi_phi_baseline_co_dien.py)):

| Mô hình | fit ở 32.000 mẫu | Số mũ tăng trưởng | Ngoại suy ở 59.563 mẫu |
| :--- | ---: | :---: | ---: |
| Isolation Forest | 21,0 s | *(nhiễu, không dùng)* | ~1,1 phút/split |
| One-Class SVM | 4,9 s | n^1,66 | ~0,6 phút/split |
| LOF | 13,0 s | n^1,91 | ~1,9 phút/split |

**Cả ba cộng lại chỉ ~4 phút/split, tức ~20 phút cho 5 split — không phải điểm nghẽn.**

*(Đo trên đặc trưng rút gọn 63 chiều; bản đầy đủ của IF có 946 chiều sau PCA nên tốn hơn, nhưng Tuần 7 đo được 31–42 giây cho 15.000 mẫu, vẫn ở mức phút. Lần đo đầu ở cỡ 2.000–16.000 mẫu cho số mũ âm — dấu hiệu nhiễu khởi động — nên đã đo lại ở cỡ lớn hơn và lặp 2 lần lấy giá trị nhỏ nhất.)*

→ Phần lớn 8–9 giờ là của **ba mô hình học sâu**. Riêng LSTM-AE tốn thêm vì tính tuần tự: đo ở Tuần 7 cho thấy một bước huấn luyện của nó chậm hơn MSLG-CAE khoảng 3,3 lần (1.916 ms so với 586 ms, CPU batch 64).

**Đề xuất, xếp theo mức hiệu quả:**

1. **Lưu điểm thô + cờ "đã xong" ngay sau mỗi (split, mô hình)**, không đợi chạy hết. Mất kết nối thì chạy tiếp phần còn thiếu. Đây là thay đổi nhỏ nhất, lợi nhất — vừa chống mất kết nối, vừa cho phép phân tích ngưỡng sau này mà không phải huấn luyện lại.
2. **Chạy mỗi split một phiên riêng** (~1,5 giờ/phiên thay vì một phiên 8 giờ).
3. **Kiểm tra early stopping thực tế dừng ở epoch bao nhiêu.** Nếu đa số dừng sớm hơn 50 nhiều thì hạ `max_epochs`.
4. **Không cần tối ưu baseline cổ điển** — đã đo, chúng chỉ chiếm vài phút.

---

<a id="traloi6"></a>
### 6. Trả lời ba câu hỏi của SV1

**a) Có nên bỏ giai đoạn fine-tune của MSLG-CAE không?**

Cái gọi là "fine-tune" đang **gộp hai thứ khác hẳn nhau**: (a) huấn luyện thêm 12 epoch, và (b) đổi cách chấm điểm (thêm điểm phần dư latent, đổi `score_fraction`, nhiệt độ, mũ lỗi, mũ độ dài). Thứ (b) là hậu kỳ, **gần như miễn phí**.

Đề xuất: **đo trước khi quyết, và phép đo gần như không tốn gì** — trong `train_dl`, sau khi xong giai đoạn nền (trước khi gọi `fine_tune_mslg`), chấm điểm và ghi kết quả thêm một lần. Chỉ tốn một lượt suy luận. Khi đó có 3 con số trên cùng 5 split: *nền*, *nền + cách chấm mới*, *nền + fine-tune + cách chấm mới*. Nếu (a) không đóng góp thì bỏ — vừa nhanh hơn, vừa dễ trả lời khi thầy hỏi "vì sao mô hình đề xuất được huấn luyện 2 giai đoạn còn baseline chỉ 1".

Về tính công bằng: dùng latent để chấm điểm **không phải ưu ái**, vì đó là tính chất của mô hình — Tuần 7 đã chứng minh latent của LSTM-AE không dùng được cho việc này. Nhưng **phải mô tả rõ** trong báo cáo.

**Đã đo thêm để làm rõ ý (b).** Nếu LOF tốt nhất ở k = 1 thì mỗi mẫu cần đánh giá hẳn có một hàng xóm rất gần trong Train. SV2 đo khoảng cách Euclid tới láng giềng gần nhất trong tập Train (đặc trưng cơ bản 62 chiều, 20.000 mẫu mỗi bên — [khoang_cach_lang_gieng.py](../../../src/python/week8/khoang_cach_lang_gieng.py)):

| Nhóm mẫu Validation | Trung vị khoảng cách | Tỉ lệ trùng khít (< 1e-6) |
| :--- | :---: | :---: |
| Benign | 0,0262 | **25,9%** |
| Attack | 0,0991 | 0,3% |

**Một phần tư mẫu Benign có một mẫu Train giống hệt trong không gian đặc trưng**, còn mẫu tấn công thì gần như không bao giờ. Đó chính là lý do LOF với k = 1 hoạt động tốt.

**Quan trọng: đây KHÔNG phải rò rỉ dữ liệu.** SV2 đã kiểm tra trực tiếp trên chuỗi gốc: **0 chuỗi** trùng khít giữa Train và Validation (cách chia theo nhóm của SV1 gom mọi bản sao vào cùng một split, chạy đúng). Hiện tượng trên là **trùng đặc trưng**: các request lành tính có cùng khuôn mẫu (cùng endpoint, chỉ khác tham số), nên bộ đặc trưng tần suất ký tự gộp chúng lại làm một.

Ý nghĩa cho báo cáo: nên nêu ở phần đặc điểm dữ liệu rằng lưu lượng lành tính có tính khuôn mẫu cao. Điều này giải thích vì sao mọi mô hình đều đạt AUROC rất cao, và là một hạn chế cần nói thẳng khi bàn về khả năng tổng quát hoá sang lưu lượng thật.

**b) LOF `n_neighbors = 1`** — SV1 đã thử k = 2 … 35 trên hai split đầy đủ, k = 1 vẫn tốt nhất (k = 2 làm Precision rơi 0,93 → 0,87). **Bằng chứng của SV1 mạnh hơn đề xuất của SV2; chấp nhận giữ k = 1.**

Nhưng kết quả này là một **dấu hiệu về dữ liệu** nên ghi lại: LOF tốt nhất ở k = 1 nghĩa là mỗi mẫu Validation/Test thường có một hàng xóm **cực gần** trong tập Train, tức dữ liệu có nhiều request gần trùng nhau. Nên nêu ở phần đặc điểm dữ liệu, vì nó giải thích vì sao mọi mô hình đều đạt AUROC rất cao.

**c) Bỏ QuantileTransformer khỏi pipeline Isolation Forest** — SV1 chạy đủ 5 split: F2 0,9652 → **0,9752**, AUROC 0,9750 → **0,9797**, và độ lệch chuẩn Precision giảm mạnh (0,0469 → 0,0053). Trùng hướng với kết quả rút gọn của SV2 (0,97331 → 0,97856).

SV1 lưu ý đúng rằng Precision trung bình giảm nhẹ 0,0028. Cách viết đúng: *bỏ Quantile cải thiện F2/AUROC/AUPRC và làm kết quả ổn định hơn nhiều, đổi lại Precision gần như không đổi.* **Đề xuất bỏ Quantile** — pipeline gọn hơn một tầng thì cũng dễ mô tả ở Chương 3 hơn.

---

<a id="tuantoi7"></a>
### 7. Việc tuần tới

- *(Đã làm 28/9)* Chạy [do_do_suy_luan.py](../../../src/python/week8/do_do_suy_luan.py) trên Colab T4 — có số GPU và VRAM đỉnh, xem Mục 2.
- Xin SV1 **điểm thô 5 split** để dựng bảng ngưỡng theo ràng buộc FPR ở quy mô đầy đủ.
- Đề nghị SV1 thêm bước "chấm điểm sau giai đoạn nền" để tách được đóng góp của fine-tune.
- Đo phân bố khoảng cách tới láng giềng gần nhất giữa Test và Train, để nói đúng về độ khó của bộ dữ liệu (xuất phát từ chuyện LOF k = 1).
- Theo kế hoạch Tuần 9: chạy thực nghiệm RQ1 phần mô hình học sâu — phối hợp với SV1 để không chạy trùng.
