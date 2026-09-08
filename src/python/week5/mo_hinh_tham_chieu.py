"""Bản sao kiến trúc MSLG-CAE dùng cho các script thí nghiệm ngoài notebook.

⚠ ĐÂY LÀ BẢN SAO, KHÔNG PHẢI BẢN GỐC.

Nguồn: `src/notebook.ipynb` (cell định nghĩa `LatentFeatureGate` / `MS1DCNNAE`) và
`src/snapshots/week9/sv1_week9_p02_notebook_local.ipynb` (cell định nghĩa `CharCrossEntropy`).

Vì sao cần file này: các script thí nghiệm của SV2 (`thi_nghiem_adaptive.py`) chạy độc lập
ngoài notebook nên phải có sẵn định nghĩa mô hình. Gom về MỘT chỗ để tránh mỗi script chép
lại một bản rồi lệch nhau.

**Khi SV1 sửa kiến trúc trong notebook thì phải cập nhật file này theo.** Nếu kết quả thí
nghiệm chạy ngoài lệch bất thường so với notebook, kiểm tra chỗ này trước tiên.

Cấu hình đang phản ánh: bản dùng trong vòng lặp 5 seed của SV1 —
`embedding_dim=32, branch_channels=(256,256,256), channels=(768,69), kernels=(3,9,17)`
→ 879.079 tham số (mặc định `kernels=(3,5,7)` của class thì là 764.391).
"""

import torch
from torch import nn
import torch.nn.functional as F


class LatentFeatureGate(nn.Module):
    """Cổng lọc đặc trưng tại latent bottleneck: g = sigmoid(W_g · GAP(z)), z̃ = g ⊙ z."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Linear(channels, channels)

    def forward(self, z):
        g = torch.sigmoid(self.gate(z.mean(dim=2)))
        return z * g.unsqueeze(2), g


class MS1DCNNAE(nn.Module):
    """Multi-Scale 1D-CNN Autoencoder + Latent Feature Gate (MSLG-CAE)."""

    def __init__(self, vocab_size, embedding_dim=32, branch_channels=(256, 256, 256),
                 channels=(768, 69), kernels=(3, 9, 17), pad_index=0, use_gate=True):
        super().__init__()
        self.vocab_size, self.use_gate, self.pad_index = vocab_size, use_gate, pad_index
        self.kernels, self.branch_channels = tuple(kernels), tuple(branch_channels)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        # 3 nhánh Conv1D song song với kernel khác nhau -> bắt mẫu ký tự ở nhiều phạm vi
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(embedding_dim, width, kernel, 2, kernel // 2), nn.ReLU())
            for kernel, width in zip(kernels, branch_channels)])
        self.encoder = nn.Sequential(nn.Conv1d(sum(branch_channels), channels[1], 4, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(channels[1], channels[0], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(channels[0], vocab_size, 4, 2, 1))
        self.gate_module = LatentFeatureGate(channels[1]) if use_gate else None

    def encode(self, input_ids):
        embedded = self.embedding(input_ids).transpose(1, 2)
        latent = self.encoder(torch.cat([branch(embedded) for branch in self.branches], dim=1))
        if self.use_gate:
            latent, g = self.gate_module(latent)
        else:
            g = torch.ones(latent.shape[:2], device=latent.device)
        return latent, g

    def forward(self, input_ids, return_latent=False):
        latent, g = self.encode(input_ids)
        reconstruction = self.decoder(latent)
        return (reconstruction, latent, g) if return_latent else reconstruction


class CharCrossEntropy(nn.Module):
    """Cross-Entropy theo ký tự, bỏ qua vị trí <PAD>, lấy trung bình theo độ dài thực."""

    def forward(self, logits, target):
        target_ids = target.argmax(dim=1) if target.ndim == 3 else target
        errors = F.cross_entropy(logits, target_ids, ignore_index=0, reduction="none")
        return (errors.sum(dim=1) / target_ids.ne(0).sum(dim=1).clamp_min(1)).mean()


@torch.no_grad()
def cham_diem(model, loader, device):
    """Điểm bất thường theo đúng `collect_reconstruction_scores` của SV1.

    Lấy trung bình của `score_top_fraction` phần trăm vị trí có sai số CE cao nhất
    (mặc định 5%), thay vì trung bình toàn chuỗi — để payload ngắn nằm trong một
    request dài không bị pha loãng.
    """
    model.eval()
    scores, labels = [], []
    for input_ids, batch_labels in loader:
        input_ids = input_ids.to(device)
        reconstruction = model(input_ids)
        errors = F.cross_entropy(reconstruction / getattr(model, "score_temperature", 1.0),
                                 input_ids, ignore_index=model.pad_index, reduction="none")
        errors = errors.masked_fill(input_ids.eq(model.pad_index), 0)
        fraction = getattr(model, "score_top_fraction", 1.0)
        counts = (input_ids.ne(model.pad_index).sum(dim=1) * fraction).ceil().long().clamp_min(1)
        top = errors.sort(dim=1, descending=True).values.cumsum(dim=1).gather(1, (counts - 1).unsqueeze(1)).squeeze(1) / counts
        scores.extend(top.cpu().numpy())
        labels.extend(batch_labels.numpy())
    import numpy as np
    return np.asarray(scores), np.asarray(labels)
