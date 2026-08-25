
---
## *Tuần 4: Xây dựng kiến trúc MS-1D-CNN-AE tích hợp Latent Feature Gate (LFG)*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb), [gate.py](../../../src/python/week4/gate.py)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu:

Lập trình khối Latent Feature Gate (Gated Bottleneck) tại không gian ẩn của MS-1D-CNN-AE (kiến trúc Multi-scale 3 nhánh kernel 3/5/7 do SV1 dựng ở Tuần 4), kiểm tra khả năng huấn luyện và ghi nhận kết quả thử nghiệm ban đầu.

---

## DANH MỤC

### 1. [LatentFeatureGate & MS1DCNNAEGate (gate.py)](#gate1)
### 2. [Sanity check Gate](#sanity2)
### 3. [Kiểm tra khả năng huấn luyện - smoke test 3 epoch](#smoke3)
### 4. [Kết quả thử nghiệm ban đầu: g trung bình Benign vs Attack](#result4)
### 5. [Thử nghiệm trước (chưa chính thức) cho Tuần 5](#preview5)
### 6. [Thử nghiệm trước (chưa chính thức) cho Tuần 6: PILOT CHECK Gate](#preview6)
### 7. [Thử nghiệm trước (chưa chính thức) cho Tuần 7: 2 Baselines đối sánh](#preview7)

---

<a id="gate1"></a>
### 1. LatentFeatureGate & MS1DCNNAEGate (gate.py)

Công thức theo đúng kế hoạch:

```
g = sigmoid(W_g * z + b_g)      (W_g in R^(dxd), b_g in R^d)
z_tilde = g (Hadamard) z
```

`z` là feature map latent `(batch, channels, length)` do Encoder Conv1D của `MS1DCNNAE` (SV1) trả về. Vì `W_g` phải áp dụng trên vector `d` chiều (không phải trên toàn bộ feature map), Gate "squeeze" `z` về vector theo kênh bằng global average pooling theo chiều `length`, đưa qua 1 lớp `Linear` + `sigmoid` để ra `g` (một giá trị cổng cho mỗi kênh, dùng chung cho toàn bộ vị trí trong `length`), rồi nhân Hadamard `g` trở lại với `z` theo từng kênh (broadcast theo `length`).

**Trích dẫn (bắt buộc theo kế hoạch, sẽ dùng lại khi viết Chương 3 - Tuần 15):**
- Cơ chế Transform Gate: **Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). Highway Networks.**
- Bước Excitation (Squeeze-and-Excitation): **Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks.**
- Vấn đề over-generalization của AE trên mẫu Attack mà Gate hướng tới giảm thiểu: **Gong, D., et al. (2019). Memorizing Normality to Detect Anomaly: Memory-augmented Deep Autoencoder (MemAE).**

Đây là lần áp dụng đầu tiên của cơ chế này tại latent bottleneck của Autoencoder cho bài toán char-level web anomaly detection - không phải cơ chế tự nghĩ ra hoàn toàn mới.

***Mã nguồn***:

```python
class LatentFeatureGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.gate = nn.Linear(channels, channels)  # W_g, b_g

    def forward(self, z):
        squeeze = z.mean(dim=2)  # global average pooling theo chiều length -> (batch, channels)
        g = torch.sigmoid(self.gate(squeeze))  # cổng theo kênh, dùng chung cho toàn bộ length
        z_tilde = z * g.unsqueeze(2)  # Hadamard product, broadcast theo length
        return z_tilde, g


class MS1DCNNAEGate(nn.Module):
    def __init__(self, vocab_size, embedding_dim=16, branch_channels=(12, 12, 8), channels=(32, 64), kernels=(3, 5, 7), pad_index=0, use_gate=True):
        super().__init__()
        self.vocab_size, self.kernels, self.branch_channels = vocab_size, tuple(kernels), tuple(branch_channels)
        self.use_gate = use_gate
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv1d(embedding_dim, width, kernel, 2, kernel // 2), nn.ReLU()) for kernel, width in zip(kernels, branch_channels)])
        self.encoder = nn.Sequential(nn.Conv1d(sum(branch_channels), channels[1], 3, 2, 1), nn.ReLU())
        self.gate_module = LatentFeatureGate(channels[1])
        self.decoder = nn.Sequential(nn.ConvTranspose1d(channels[1], channels[0], 3, 2, 1, 1), nn.ReLU(), nn.ConvTranspose1d(channels[0], vocab_size, 3, 2, 1, 1))
        self.last_gate_values = None

    def forward(self, input_ids):
        embedded = self.embedding(input_ids).transpose(1, 2)
        latent = self.encoder(torch.cat([branch(embedded) for branch in self.branches], dim=1))
        if self.use_gate:
            latent, g = self.gate_module(latent)
            self.last_gate_values = g.detach()
        else:
            self.last_gate_values = None
        return self.decoder(latent)
```
*Code: LatentFeatureGate + MS1DCNNAEGate*

`use_gate` là cờ bật/tắt Gate ngay trên cùng 1 lớp - chuẩn bị sẵn cho Pilot Check Cấu hình 1 (Baseline, không Gate) vs Cấu hình 2 (+Gate) bắt buộc ở Tuần 6, không cần dựng lại kiến trúc riêng cho từng cấu hình.

**Lưu ý diễn giải công thức (đối chiếu với TechNote LFG & Composite Loss):** công thức gốc `g = sigmoid(W_g*z + b_g)` viết cho `z` là một **vector** (`z in R^d`). Latent thực tế do Encoder trả về là **feature map** `(channels, length)` (~64 kênh × ~54 vị trí sau 2 lần stride=2), không phải vector phẳng. Vì vậy đã thêm bước **"squeeze"** (`z.mean(dim=2)`, global average pooling theo chiều `length`) trước khi tính `g` - đây chính là bước Squeeze trong Squeeze-and-Excitation gốc (Hu et al., 2018), không phải suy diễn tự do; `g` sau đó là 1 giá trị/kênh, dùng chung (broadcast) cho mọi vị trí trong `length`. Nên nêu rõ điểm này khi trình bày công thức (1)-(2) ở Chương 3.

---
<a id="sanity2"></a>
### 2. Sanity check Gate

Kiểm tra độc lập bằng tensor giả (không cần dataset thật): (1) `z_tilde` phải giữ nguyên shape so với `z` đầu vào - Gate chỉ lọc chứ không đổi số chiều latent, (2) mọi giá trị `g` phải nằm trong `[0, 1]` (đầu ra `sigmoid`), (3) gradient phải chảy được tới `W_g` - xác nhận Gate học được qua backpropagation, không bị "chết" (dead gate).

![Sanity check LatentFeatureGate](images/sv2_gate_activation.png)

---
<a id="smoke3"></a>
### 3. Kiểm tra khả năng huấn luyện - smoke test 3 epoch

Chạy thử `MS1DCNNAEGate` tích hợp trực tiếp với `dataloader.py`, `train_epoch()`/`validate_epoch()`/`EarlyStopping` thật của SV1/SV2 (Tuần 3) trên toàn bộ tập Train/Validation đã xử lý, 3 epoch, seed=523 - theo đúng phong cách "smoke test tích hợp" đã dùng ở Tuần 3 cho `validate_epoch`/`EarlyStopping`, KHÔNG PHẢI kết quả huấn luyện chính thức (đủ epoch, dò threshold, so sánh với baseline sẽ thực hiện ở các tuần sau khi có Composite Loss).

| Epoch | Train Loss (MSE) | Val Loss (Benign, MSE) | Thời gian |
| :---: | :---: | :---: | :---: |
| 1 | 0,006209 | 0,003138 | 73,7s |
| 2 | 0,002723 | 0,002426 | 85,4s |
| 3 | 0,002279 | 0,002148 | 77,4s |

Số tham số `MS1DCNNAEGate` (có Gate): 26.692 (so với `MS1DCNNAE` không Gate của SV1: Gate chỉ thêm 1 lớp `Linear(64, 64)` = 4.160 tham số). Train Loss và Val Loss đều giảm đều qua 3 epoch, không có lỗi shape/gradient khi ghép Gate vào giữa Encoder và Decoder → xác nhận kiến trúc huấn luyện được bình thường trên pipeline thật. Máy chạy thử nghiệm cục bộ hiện chỉ có CPU (`torch.cuda.is_available() = False`) nên phép đo thời gian trên chỉ mang tính tham khảo tốc độ hội tụ, không phản ánh tốc độ thật trên GPU; code dùng `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` giống các tuần trước nên khi chạy trên Colab/GPU sẽ tự nhận GPU mà không cần sửa gì.

---
<a id="result4"></a>
### 4. Kết quả thử nghiệm ban đầu: g trung bình Benign vs Attack

Sau smoke test 3 epoch (nạp lại checkpoint tốt nhất), đo giá trị `g` trung bình (theo kênh) trên toàn bộ Validation set thật, tách theo nhãn:

| Tập | Số mẫu | g trung bình | Độ lệch chuẩn |
| :--- | :---: | :---: | :---: |
| Benign | 12.764 | 0,9220 | 0,0107 |
| Attack | 39.750 | 0,9261 | 0,0107 |

Đồng thời thử với 3 mẫu Benign và 6 "mẫu thử" augmented-attack (payload SQLi/XSS/Path Traversal chèn thủ công, không lấy từ dataset) để kiểm tra phản ứng của Gate với dạng tấn công điển hình:

| Loại mẫu thử | g trung bình |
| :--- | :---: |
| Benign (3 mẫu) | 0,8884 |
| Augmented-attack (6 mẫu: SQLi, XSS, Path Traversal) | 0,8802 |

**Nhận xét (chỉ mang tính ghi nhận ban đầu, chưa kết luận):** sau 3 epoch, `g` trên cả Benign lẫn Attack đều còn khá gần nhau (chênh lệch ~0,004-0,008) và đều nằm ở vùng cao (~0,88-0,93) chứ chưa "đóng" mạnh cho Attack - đúng như dự kiến, vì hiện Gate mới được huấn luyện thụ động qua Reconstruction Loss thuần (`L_rec`), CHƯA có `Sparsity penalty L_sparse = ||g||_1` (bắt buộc theo kế hoạch Tuần 5 để tạo động lực đóng cổng) và cũng chưa huấn luyện đủ epoch. Việc `g` phân tách rõ Benign/Attack chỉ nên kỳ vọng sau khi có Composite Loss đầy đủ (Tuần 5) và huấn luyện chính thức nhiều seed (Tuần 9), không phải mục tiêu của Tuần 4.

![g trung bình Benign vs Attack](images/sv2_gate_activation.png)

---
<a id="preview5"></a>
### 5. Thử nghiệm trước (chưa chính thức) cho Tuần 5

Để có cơ sở kiểm thử sớm cơ chế Adaptive Gradient Weighting (GradNorm-style, Tuần 5) trên chính `MS1DCNNAEGate` vừa dựng ở trên, đã chạy thử nghiệm trước bằng một bản composite loss + unit test - **chưa chính thức**, chưa dùng `train_epoch`/`EarlyStopping` chuẩn, phần Latent Consistency Loss/hàm augment nhẹ trong đó là bản nháp tạm thời của SV2 để tự kiểm thử độc lập, chờ SV1 hoàn thiện bản chính thức theo đúng phân công kế hoạch ở Tuần 5. Bản nháp `L_con` đã dùng đúng định nghĩa "augmentation consistency" (so `g(Enc(x))⊙Enc(x)` giữa mẫu gốc `x` và mẫu tăng cường nhẹ `x'`), **không phải** định nghĩa trước/sau-gate cùng 1 mẫu (đã bị TechNote LFG & Composite Loss xác định là sai). Kết quả và mã nguồn đầy đủ:

[src/snapshots/week5/sv2_week5_01_notebook.ipynb (branch `test`)](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week5/sv2_week5_01_notebook.ipynb)

**Lưu ý quy ước (khi trình bày công thức ở Chương 3):** công thức gốc dùng `||·||²` (tổng bình phương) và `||g||₁` (tổng trị tuyệt đối); code hiện dùng `F.mse_loss` và `g.abs().mean()` - tức **trung bình** thay vì **tổng**, để hệ số `λ_con`/`λ_sparse` không phụ thuộc vào kích thước tensor/batch. Đây là quy ước chuẩn hóa phổ biến, không phải sai công thức, nhưng cần ghi rõ trong Chương 3 để khớp với ký hiệu toán học đã trình bày.

---
<a id="preview6"></a>
### 6. Thử nghiệm trước (chưa chính thức) cho Tuần 6: PILOT CHECK Gate

Để trả lời sớm câu hỏi "Latent Feature Gate có thực sự giúp ích không?", đã chạy trước **PILOT CHECK bắt buộc theo yêu cầu GVHD** (mục Tuần 6 trong kế hoạch) - so Cấu hình 1 (Baseline, không Gate) vs Cấu hình 2 (+Gate) vs Cấu hình 2' (+Gate Highway-style, Phương án A') trên Validation set, đo Precision/Recall/F1/**F2**, 1 seed=523, tối đa 15 epoch/`patience=3` cho cả 3 cấu hình (Reconstruction Loss thuần, chưa cần Composite Loss vì đúng định nghĩa Cấu hình 1/2 trong Bảng Ablation Tuần 11). Cùng dịp, lập trình sẵn `fallback_loss()` (`L = L_rec + lambda*L_cons`) + `is_adaptive_unstable()` - sản phẩm chính thức Tuần 6 của SV2.

**Lưu ý về ngưỡng phân loại:** bảng dưới đây (và cả Tuần 7) dùng ngưỡng **percentile-15 trên Validation** (quy ước tạm thời đã có sẵn từ code SV1 Tuần 3-4), **chưa phải** ngưỡng `T* = μ_e + k·σ_e` chính thức theo TechNote LFG & Composite Loss (mục 3) - việc dò `T*` chuẩn hóa là phạm vi Tuần 8 theo đúng kế hoạch. Vì vậy các số Precision/Recall/F1/F2 trong bảng có thể thay đổi khi áp `T*` thật; kết luận A/A'/B dựa trên **so sánh tương đối giữa các cấu hình cùng 1 ngưỡng**, không phụ thuộc vào việc ngưỡng đó là tạm hay chính thức - tuy nhiên xem phát hiện quan trọng bên dưới về việc kết luận A vs B chưa đủ ổn định để chốt chỉ từ 1 seed.

**Lần chạy 1 (CPU, seed=523):**

| Cấu hình | Params | Val Loss (recon.) | Precision | Recall | F1 | **F2** | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 - Baseline (không Gate) | 26.692 | 0,001724 | 0,7878 | 0,8847 | 0,8334 | **0,8634** | 0,6970 |
| 2 - +Gate (Phương án A) | 26.692 | 0,001756 | 0,7864 | 0,8831 | 0,8320 | **0,8619** | 0,6928 |
| 2' - +Gate Highway (Phương án A') | 30.852 | 0,002171 | 0,7840 | 0,8804 | 0,8294 | **0,8592** | 0,6856 |

**Lần chạy 2 (GPU T4, Google Colab, cùng seed=523, cùng code - chạy lại để kiểm tra độ ổn định):**

| Cấu hình | Val Loss (recon.) | Precision | Recall | F1 | **F2** | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 - Baseline (không Gate) | 0,001773 | 0,7866 | 0,8833 | 0,8322 | **0,8621** | 0,6945 |
| 2 - +Gate (Phương án A) | 0,001875 | 0,7868 | 0,8835 | 0,8323 | **0,8623** | 0,6951 |
| 2' - +Gate Highway (Phương án A') | 0,002150 | 0,7840 | 0,8804 | 0,8294 | **0,8593** | 0,6882 |

**Phát hiện khi đối chiếu 2 lần chạy đầu (CPU vs GPU, cùng seed=523):** F2(Cấu hình 2) so với F2(Cấu hình 1) **đổi dấu** giữa 2 lần (CPU: 0,8619 < 0,8634 - Gate thua; GPU: 0,8623 > 0,8621 - Gate thắng nhẹ). Chênh lệch chỉ ~0,0001-0,0002 (~0,02%) - **nhỏ hơn cả** mức dao động của chính Cấu hình 1 giữa 2 phần cứng (0,8634 vs 0,8621, chênh 0,0013) → 1 seed không đủ để chốt A vs B ở bước này. Riêng Cấu hình 2' (Highway, Phương án A') ổn định kém nhất rõ ràng cả 2 lần (F2 ~0,859, cách biệt ~0,003) → **loại được ngay**.

**Vòng 3 - thêm 2 seed mới thật sự khác nhau (42, 7), CPU, để lấy đa số phiếu:**

| Seed / Máy | F2(Cấu hình 1) | F2(Cấu hình 2) | Chênh lệch (C2 − C1) | Gate thắng/thua |
| :---: | :---: | :---: | :---: | :---: |
| 523 (CPU) | 0,8634 | 0,8619 | −0,0015 | Thua |
| 523 (GPU) | 0,8621 | 0,8623 | +0,0001 | Thắng (rất nhẹ) |
| 42 (CPU) | 0,8609 | 0,8627 | **+0,0018** | Thắng |
| 7 (CPU) | 0,8621 | 0,8623 | +0,0002 | Thắng (rất nhẹ) |

**Tổng kết 4 lần đo:** trung bình chênh lệch = **+0,00015** (dương nhẹ); **3/4 lần (75%) nghiêng về Gate thắng**, chỉ seed=523 trên CPU đi ngược. Biên độ dao động (từ −0,0015 đến +0,0018) vẫn lớn hơn nhiều so với trị trung bình - đúng dạng "hiệu ứng nhỏ, phương sai cao" mà kế hoạch dành hẳn 3-5 seed chính thức ở Tuần 9-11 để xử lý.

**Quyết định (cập nhật lần 2, dựa trên đa số phiếu 4 lần đo):** giữ nguyên **Phương án A** (Gate thường) làm hướng chính đi tiếp - đa số bằng chứng (3/4) nghiêng nhẹ có lợi, không có căn cứ rõ ràng để loại Gate ở giai đoạn này. Phương án A' (Highway) loại chắc chắn. Đây **vẫn chưa phải kết luận cuối cùng** - hiệu ứng quá nhỏ để tự tin tuyệt đối, sẽ được xác nhận lại chính thức bằng Ablation Study 3-5 seed ở Tuần 9-11, và **đặc biệt nên chạy lại Pilot Check một lần nữa sau khi có Composite Loss chính thức** (`L_sparse` + `L_con` thật của SV1, Tuần 5) - Gate hiện mới học thụ động qua Reconstruction Loss thuần, khi có Sparsity/Consistency Loss thật có thể tách biệt rõ hơn hẳn khỏi mức nhiễu hiện tại.

[src/snapshots/week6/sv2_week6_01_notebook.ipynb (branch `test`)](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week6/sv2_week6_01_notebook.ipynb)

---
<a id="preview7"></a>
### 7. Thử nghiệm trước (chưa chính thức) cho Tuần 7: 2 Baselines đối sánh

Cài đặt và chạy nhanh 2 mô hình đối sánh theo phân công Tuần 7 của SV2: `LSTM-AE` (PyTorch, tái sử dụng `train_epoch()`/`validate_epoch()`/`EarlyStopping` sẵn có) và `Isolation Forest` (sklearn, fit trực tiếp trên ma trận char-index của tập Train Benign). Đánh giá cùng Validation set/ngưỡng percentile-15 như PILOT CHECK Tuần 6 để so sánh sơ bộ với MS-1D-CNN-AE (Cấu hình 1):

| Mô hình | Params | Precision | Recall | F1 | **F2** | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MS-1D-CNN-AE (Baseline)** | 26.692 | 0,7878 | 0,8847 | 0,8334 | **0,8634** | **0,6970** |
| LSTM-AE | 16.132 | 0,7798 | 0,8756 | 0,8249 | 0,8546 | 0,6486 |
| Isolation Forest | - | 0,7833 | 0,8796 | 0,8287 | 0,8585 | 0,6793 |

**Tín hiệu ban đầu khả quan cho RQ1:** ở lần chạy nhanh 1 seed này, MS-1D-CNN-AE đã vượt cả 2 baseline trên cả F2 lẫn ROC-AUC - đúng hướng kỳ vọng của đề tài, dù khoảng cách còn nhỏ và chưa có ý nghĩa thống kê (sẽ kiểm định chính thức bằng Paired t-test/Wilcoxon ở Tuần 10 với nhiều seed).

[src/snapshots/week7/sv2_week7_01_notebook.ipynb (branch `test`)](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week7/sv2_week7_01_notebook.ipynb)
