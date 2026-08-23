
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

Để có cơ sở kiểm thử sớm cơ chế Adaptive Gradient Weighting (GradNorm-style, Tuần 5) trên chính `MS1DCNNAEGate` vừa dựng ở trên, đã chạy thử nghiệm trước bằng một bản composite loss + unit test - **chưa chính thức**, chưa dùng `train_epoch`/`EarlyStopping` chuẩn, phần Latent Consistency Loss/hàm augment nhẹ trong đó là bản nháp tạm thời của SV2 để tự kiểm thử độc lập, chờ SV1 hoàn thiện bản chính thức theo đúng phân công kế hoạch ở Tuần 5. Kết quả và mã nguồn đầy đủ:

[src/snapshots/week5/sv2_week5_01_notebook.ipynb (branch `test`)](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week5/sv2_week5_01_notebook.ipynb)
