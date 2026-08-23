import torch
from torch import nn


class LatentFeatureGate(nn.Module):
    """Latent Feature Gate (Gated Bottleneck) tại latent bottleneck của Autoencoder:
        g = sigmoid(W_g * z + b_g)     (Transform Gate, W_g in R^(dxd), b_g in R^d)
        z_tilde = g (Hadamard) z        (lọc đặc trưng ẩn theo kênh)

    z (batch, channels, length) là feature map latent do Encoder Conv1D trả về; "squeeze" về
    vector theo kênh bằng global average pooling theo chiều length trước khi đưa qua Linear + sigmoid,
    rồi broadcast g lại để nhân Hadamard với toàn bộ z theo từng kênh.

    Cơ chế dựa trên Transform Gate của Highway Networks (Srivastava, Greff & Schmidhuber, 2015)
    và bước Excitation (Squeeze-and-Excitation) của SENet (Hu, Shen & Sun, 2018), áp dụng lần đầu
    tại latent bottleneck của Autoencoder cho bài toán char-level web anomaly detection, nhằm giảm
    hiện tượng over-generalization (AE tái tạo tốt cả mẫu Attack) đã ghi nhận trong MemAE
    (Gong et al., 2019).

    Lưu ý diễn giải: công thức gốc g = sigmoid(W_g*z + b_g) viết cho z là một VECTOR (z in R^d).
    Latent thực tế ở đây là feature map (channels, length) chứ không phải vector phẳng, nên bước
    "squeeze" (global average pooling theo length) được thêm vào TRƯỚC khi tính g - đây chính là
    bước Squeeze trong Squeeze-and-Excitation gốc (Hu et al., 2018), không phải suy diễn tự do.
    g sau đó là một giá trị/kênh, dùng chung (broadcast) cho mọi vị trí trong length.
    """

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
    """MS-1D-CNN-AE (3 nhánh kernel 3/5/7 của SV1, Tuần 4) tích hợp Latent Feature Gate (LFG)
    giữa Encoder và Decoder. use_gate=False dùng để tắt Gate, phục vụ Pilot Check
    Cấu hình 1 (Baseline) vs Cấu hình 2 (+Gate) ở Tuần 6."""

    def __init__(self, vocab_size, embedding_dim=16, branch_channels=(12, 12, 8), channels=(32, 64), kernels=(3, 5, 7), pad_index=0, use_gate=True):
        super().__init__()
        self.vocab_size, self.kernels, self.branch_channels = vocab_size, tuple(kernels), tuple(branch_channels)
        self.use_gate = use_gate
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv1d(embedding_dim, width, kernel, 2, kernel // 2), nn.ReLU()) for kernel, width in zip(kernels, branch_channels)])
        self.encoder = nn.Sequential(nn.Conv1d(sum(branch_channels), channels[1], 3, 2, 1), nn.ReLU())
        self.gate_module = LatentFeatureGate(channels[1])
        self.decoder = nn.Sequential(nn.ConvTranspose1d(channels[1], channels[0], 3, 2, 1, 1), nn.ReLU(), nn.ConvTranspose1d(channels[0], vocab_size, 3, 2, 1, 1))
        self.last_gate_values = None  # g (đã detach) của lần forward gần nhất, dùng để ghi nhận thống kê

    def forward(self, input_ids):
        embedded = self.embedding(input_ids).transpose(1, 2)
        latent = self.encoder(torch.cat([branch(embedded) for branch in self.branches], dim=1))
        if self.use_gate:
            latent, g = self.gate_module(latent)
            self.last_gate_values = g.detach()
        else:
            self.last_gate_values = None
        return self.decoder(latent)
