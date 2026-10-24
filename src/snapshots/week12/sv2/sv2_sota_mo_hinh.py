"""Hai phương pháp đối chứng cho RQ1 (so sánh SOTA theo mail thầy) — SV2, Tuần 12. BẢN NHÁP, nhánh test.

Deep SVDD (Ruff và cộng sự, ICML 2018) và MemAE (Gong và cộng sự, ICCV 2019), chuyển sang chuỗi ký tự của đề tài.
Bước 1 (tái lập Deep SVDD trên MNIST bằng code gốc) đã làm ngày 20/10: lớp 0 và 6 khớp paper, lớp 2 thấp hơn ~1,9 điểm
do dao động theo seed (biên bản để ở Temp của SV2).

Nguyên tắc chuyển đổi: GIỮ NGUYÊN hàm mất mát, cách huấn luyện và cách chấm điểm của từng bài; CHỈ thay đầu vào (chuỗi
216 ký tự thay cho ảnh) và khung mạng (dùng đúng khung tích chập của CNN-AE trong nhóm: embedding 32, một nhánh kernel 17
× 576 kênh, biểu diễn ẩn 69 × 54). Mọi chỗ phải điều chỉnh được ghi ở bảng KHAC_VOI_PAPER bên dưới.

Quy trình chạy giống hệt các mô hình học sâu khác trong lượt chốt: Train chỉ benign, tối đa 30 epoch, patience 10,
chọn checkpoint theo loss của chính mô hình trên mẫu benign của Validation (không dùng nhãn tấn công), ngưỡng T* chọn
trên Validation ở FPR <= 10% (hàm eval_t của notebook).

Dùng trong notebook (vòng lặp 5 split, cell "Đánh giá 5 seeds"):
    from sv2_sota_mo_hinh import chay_sota
    for name in ("Deep SVDD", "MemAE"):
        result = chay_sota(name, train_loader, val_loader, test_loader, data_info["vocab_size"], device, seed_id)
        # rồi lưu result["s_val"], result["s_test"] như các mô hình khác (raw_scores_split{n}_{name}.npz)
"""

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

PAD = 0

KHAC_VOI_PAPER = {
    "Deep SVDD": [
        "Mạng: LeNet 2D cho ảnh -> tích chập 1D trên embedding ký tự (khung CNN-AE của nhóm), vẫn giữ đúng ràng buộc của "
        "paper (Mệnh đề 2, 3): không bias, BatchNorm affine=False, LeakyReLU 0,1, lớp cuối tuyến tính không bias.",
        "Pretrain autoencoder: loss MSE trên ảnh -> cross-entropy theo ký tự (cùng loss tái tạo của CNN-AE trong nhóm).",
        "Số epoch: paper 250+100 (AE) và 150+100 (SVDD) trên ~6.000 ảnh -> trần 30 epoch mỗi giai đoạn theo quy trình chốt "
        "(59.563 mẫu × 30 epoch có số bước cập nhật tương đương); mốc giảm lr đặt cùng tỉ lệ (0,7 và 0,6 số epoch).",
        "Chọn checkpoint: paper lấy epoch cuối -> loss benign của Validation, patience 10 (quy trình chốt).",
    ],
    "MemAE": [
        "Bộ nhớ (MemoryUnit, MemModule, hard_shrink_relu) và EntropyLoss chép NGUYÊN VĂN từ code chính thức (MIT).",
        "Mạng: conv 2D/3D cho ảnh/video -> khung CNN-AE của nhóm, bộ nhớ chèn giữa encoder và decoder như trong paper.",
        "Loss tái tạo: MSE -> cross-entropy theo ký tự; giữ α = 0,0002 cho entropy loss (paper và code gốc).",
        "N = 2000, ngưỡng shrink λ = 1/N = 0,0005 (cận dưới paper gợi ý [1/N, 3/N]). Mặc định 0,0025 của code gốc, và cả "
        "0,0015 hay 0,001, làm MỌI trọng số địa chỉ về 0 ngay lúc khởi tạo trên dữ liệu ký tự (softmax lớn nhất chỉ "
        "~0,0008 vì latent nhỏ), nên không có gradient vào bộ nhớ lẫn encoder; đo ngày 20/10 trên batch thật.",
        "Số epoch: trần 30, patience 10, checkpoint theo loss benign của Validation (quy trình chốt).",
    ],
}

DEEP_SVDD_CFG = {"rep_dim": 128, "ae_lr": 1e-4, "ae_weight_decay": 0.5e-3, "ae_max_epochs": 30, "ae_lr_milestone": 21,
                 "lr": 1e-4, "weight_decay": 0.5e-6, "max_epochs": 30, "lr_milestone": 18, "patience": 10, "eps_c": 0.1}
MEMAE_CFG = {"mem_dim": 2000, "shrink_thres": 1 / 2000, "entropy_weight": 0.0002, "lr": 1e-4,
             "max_epochs": 30, "patience": 10}


# =====================================================================================================================
# MemAE — chép NGUYÊN VĂN từ code chính thức, giấy phép MIT, Copyright (c) 2019 Dong Gong
# https://github.com/donggong1/memae-anomaly-detection/blob/master/models/memory_module.py
# https://github.com/donggong1/memae-anomaly-detection/blob/master/models/entropy_loss.py
# =====================================================================================================================
class MemoryUnit(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025):
        super(MemoryUnit, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.weight = Parameter(torch.Tensor(self.mem_dim, self.fea_dim))  # M x C
        self.bias = None
        self.shrink_thres= shrink_thres
        # self.hard_sparse_shrink_opt = nn.Hardshrink(lambd=shrink_thres)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input):
        att_weight = F.linear(input, self.weight)  # Fea x Mem^T, (TxC) x (CxM) = TxM
        att_weight = F.softmax(att_weight, dim=1)  # TxM
        # ReLU based shrinkage, hard shrinkage for positive value
        if(self.shrink_thres>0):
            att_weight = hard_shrink_relu(att_weight, lambd=self.shrink_thres)
            # att_weight = F.softshrink(att_weight, lambd=self.shrink_thres)
            # normalize???
            att_weight = F.normalize(att_weight, p=1, dim=1)
            # att_weight = F.softmax(att_weight, dim=1)
            # att_weight = self.hard_sparse_shrink_opt(att_weight)
        mem_trans = self.weight.permute(1, 0)  # Mem^T, MxC
        output = F.linear(att_weight, mem_trans)  # AttWeight x Mem^T^T = AW x Mem, (TxM) x (MxC) = TxC
        return {'output': output, 'att': att_weight}  # output, att_weight

    def extra_repr(self):
        return 'mem_dim={}, fea_dim={}'.format(
            self.mem_dim, self.fea_dim is not None
        )


# NxCxHxW -> (NxHxW)xC -> addressing Mem, (NxHxW)xC -> NxCxHxW
class MemModule(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025, device='cuda'):
        super(MemModule, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.memory = MemoryUnit(self.mem_dim, self.fea_dim, self.shrink_thres)

    def forward(self, input):
        s = input.data.shape
        l = len(s)

        if l == 3:
            x = input.permute(0, 2, 1)
        elif l == 4:
            x = input.permute(0, 2, 3, 1)
        elif l == 5:
            x = input.permute(0, 2, 3, 4, 1)
        else:
            x = []
            print('wrong feature map size')
        x = x.contiguous()
        x = x.view(-1, s[1])
        #
        y_and = self.memory(x)
        #
        y = y_and['output']
        att = y_and['att']

        if l == 3:
            y = y.view(s[0], s[2], s[1])
            y = y.permute(0, 2, 1)
            att = att.view(s[0], s[2], self.mem_dim)
            att = att.permute(0, 2, 1)
        elif l == 4:
            y = y.view(s[0], s[2], s[3], s[1])
            y = y.permute(0, 3, 1, 2)
            att = att.view(s[0], s[2], s[3], self.mem_dim)
            att = att.permute(0, 3, 1, 2)
        elif l == 5:
            y = y.view(s[0], s[2], s[3], s[4], s[1])
            y = y.permute(0, 4, 1, 2, 3)
            att = att.view(s[0], s[2], s[3], s[4], self.mem_dim)
            att = att.permute(0, 4, 1, 2, 3)
        else:
            y = x
            att = att
            print('wrong feature map size')
        return {'output': y, 'att': att}

# relu based hard shrinkage function, only works for positive values
def hard_shrink_relu(input, lambd=0, epsilon=1e-12):
    output = (F.relu(input-lambd) * input) / (torch.abs(input - lambd) + epsilon)
    return output


def feature_map_permute(input):
    s = input.data.shape
    l = len(s)

    # permute feature channel to the last:
    # NxCxDxHxW --> NxDxHxW x C
    if l == 2:
        x = input # NxC
    elif l == 3:
        x = input.permute(0, 2, 1)
    elif l == 4:
        x = input.permute(0, 2, 3, 1)
    elif l == 5:
        x = input.permute(0, 2, 3, 4, 1)
    else:
        x = []
        print('wrong feature map size')
    x = x.contiguous()
    # NxDxHxW x C --> (NxDxHxW) x C
    x = x.view(-1, s[1])
    return x

class EntropyLoss(nn.Module):
    def __init__(self, eps = 1e-12):
        super(EntropyLoss, self).__init__()
        self.eps = eps

    def forward(self, x):
        b = x * torch.log(x + self.eps)
        b = -1.0 * b.sum(dim=1)
        b = b.mean()
        return b

class EntropyLossEncap(nn.Module):
    def __init__(self, eps = 1e-12):
        super(EntropyLossEncap, self).__init__()
        self.eps = eps
        self.entropy_loss = EntropyLoss(eps)

    def forward(self, input):
        score = feature_map_permute(input)
        ent_loss_val = self.entropy_loss(score)
        return ent_loss_val
# =============================================== hết phần chép nguyên văn ==========================================


def ce_tung_mau(logits, ids):
    """Cross-entropy trung bình theo ký tự (bỏ <PAD>) cho từng mẫu: (B, V, L), (B, L) -> (B,)."""
    loss = F.cross_entropy(logits, ids, ignore_index=PAD, reduction="none")
    return loss.sum(1) / ids.ne(PAD).sum(1).clamp_min(1)


class CharMemAE(nn.Module):
    """Khung CNN-AE của nhóm (giống MS1DCNNAE với 1 nhánh kernel 17 × 576 kênh) + bộ nhớ MemAE giữa encoder và decoder."""

    def __init__(self, vocab_size, emb=32, width=576, kernel=17, latent=69, mem_dim=2000, shrink_thres=1 / 2000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.encoder = nn.Sequential(nn.Conv1d(emb, width, kernel, 2, kernel // 2), nn.ReLU(),
                                     nn.Conv1d(width, latent, 4, 2, 1), nn.ReLU())
        self.memory = MemModule(mem_dim, latent, shrink_thres)
        self.decoder = nn.Sequential(nn.ConvTranspose1d(latent, 768, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose1d(768, vocab_size, 4, 2, 1))

    def forward(self, ids):
        z = self.encoder(self.embedding(ids).transpose(1, 2))
        mem = self.memory(z)
        return self.decoder(mem["output"]), mem["att"]


class CharSVDDNet(nn.Module):
    """Encoder cho Deep SVDD theo ràng buộc của paper: không bias, BatchNorm affine=False, LeakyReLU 0,1."""

    def __init__(self, vocab_size, max_len=216, emb=32, width=576, kernel=17, latent=69, rep_dim=128):
        super().__init__()
        self.rep_dim, self.latent, self.length = rep_dim, latent, max_len // 4
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.conv1 = nn.Conv1d(emb, width, kernel, 2, kernel // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(width, eps=1e-4, affine=False)
        self.conv2 = nn.Conv1d(width, latent, 4, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(latent, eps=1e-4, affine=False)
        self.fc = nn.Linear(latent * self.length, rep_dim, bias=False)

    def forward(self, ids):
        x = self.embedding(ids).transpose(1, 2)
        x = F.leaky_relu(self.bn1(self.conv1(x)), 0.1)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.1)
        return self.fc(x.flatten(1))


class CharSVDDAE(nn.Module):
    """Autoencoder để pretrain: encoder CharSVDDNet + decoder đối xứng (theo cách làm của code Deep SVDD gốc)."""

    def __init__(self, vocab_size, max_len=216, emb=32, width=576, kernel=17, latent=69, rep_dim=128):
        super().__init__()
        self.encoder = CharSVDDNet(vocab_size, max_len, emb, width, kernel, latent, rep_dim)
        self.fc = nn.Linear(rep_dim, latent * self.encoder.length, bias=False)
        self.bn3 = nn.BatchNorm1d(latent, eps=1e-4, affine=False)
        self.deconv1 = nn.ConvTranspose1d(latent, width, 4, 2, 1, bias=False)
        self.bn4 = nn.BatchNorm1d(width, eps=1e-4, affine=False)
        self.deconv2 = nn.ConvTranspose1d(width, vocab_size, 4, 2, 1, bias=False)

    def forward(self, ids):
        x = self.fc(self.encoder(ids)).view(-1, self.encoder.latent, self.encoder.length)
        x = F.leaky_relu(self.bn3(x), 0.1)
        x = F.leaky_relu(self.bn4(self.deconv1(x)), 0.1)
        return self.deconv2(x)


@torch.no_grad()
def diem_tung_mau(model, loader, ham_diem, device, chi_benign=False):
    """Chạy ham_diem(model, ids) -> (B,) trên toàn bộ loader (giữ thứ tự). Trả về (điểm, nhãn)."""
    model.eval()
    diem, nhan = [], []
    for ids, y in loader:
        if chi_benign:
            ids, y = ids[y == 0], y[y == 0]
            if not len(ids):
                continue
        diem.append(ham_diem(model, ids.to(device)).float().cpu().numpy())
        nhan.append(y.numpy())
    return np.concatenate(diem), np.concatenate(nhan)


def huan_luyen(model, ham_loss, train_loader, val_loader, device, lr, weight_decay, max_epochs, patience,
               lr_milestone=None, ten=""):
    """Adam; giảm lr ×0,1 ở lr_milestone; chọn checkpoint theo loss trung bình trên mẫu benign của Validation."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [lr_milestone] if lr_milestone else [], gamma=0.1)
    best, best_epoch, best_state, wait, rows = np.inf, 0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        tick, tong, n = time.perf_counter(), 0.0, 0
        model.train()
        for ids, _ in train_loader:
            ids = ids.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = ham_loss(model, ids).mean()
            loss.backward()
            opt.step()
            tong, n = tong + loss.item() * len(ids), n + len(ids)
        sch.step()
        val = float(diem_tung_mau(model, val_loader, ham_loss, device, chi_benign=True)[0].mean())
        rows.append({"Epoch": epoch, "Train loss": tong / n, "Val loss benign": val, "Seconds": time.perf_counter() - tick})
        if np.isfinite(val) and val < best:
            best, best_epoch, wait = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        print(f"  [{ten}] epoch {epoch:2d} | train {tong / n:.5f} | val benign {val:.5f}{' *' if wait == 0 else ''}")
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(rows), best_epoch


def chay_deep_svdd(train_loader, val_loader, test_loader, vocab_size, device, cfg=DEEP_SVDD_CFG, max_len=216):
    """Pretrain AE -> khởi tạo encoder và tâm c -> huấn luyện One-Class Deep SVDD. Điểm bất thường = ||phi(x) - c||^2."""
    ae = CharSVDDAE(vocab_size, max_len, rep_dim=cfg["rep_dim"]).to(device)
    lich_su_ae, epoch_ae = huan_luyen(ae, lambda m, ids: ce_tung_mau(m(ids), ids), train_loader, val_loader, device,
                                      cfg["ae_lr"], cfg["ae_weight_decay"], cfg["ae_max_epochs"], cfg["patience"],
                                      cfg["ae_lr_milestone"], "Deep SVDD - pretrain AE")
    net = CharSVDDNet(vocab_size, max_len, rep_dim=cfg["rep_dim"]).to(device)
    net.load_state_dict(ae.encoder.state_dict())

    # Tâm c = trung bình biểu diễn trên Train sau một lượt chạy thuận; |c_i| < eps thì đặt ±eps (như code gốc)
    with torch.no_grad():
        net.eval()
        c = torch.zeros(cfg["rep_dim"], device=device)
        n = 0
        for ids, _ in train_loader:
            out = net(ids.to(device))
            c, n = c + out.sum(0), n + len(out)
        c /= n
        eps = cfg["eps_c"]
        c[(c.abs() < eps) & (c < 0)] = -eps
        c[(c.abs() < eps) & (c > 0)] = eps

    ham = lambda m, ids: ((m(ids) - c) ** 2).sum(1)
    lich_su, epoch = huan_luyen(net, ham, train_loader, val_loader, device, cfg["lr"], cfg["weight_decay"],
                                cfg["max_epochs"], cfg["patience"], cfg["lr_milestone"], "Deep SVDD")
    s_val, y_val = diem_tung_mau(net, val_loader, ham, device)
    s_test, y_test = diem_tung_mau(net, test_loader, ham, device)
    lich_su_ae.insert(0, "Giai đoạn", "Pretrain AE")
    lich_su.insert(0, "Giai đoạn", "Deep SVDD")
    return {"model": net, "s_val": s_val, "y_val": y_val, "s_test": s_test, "y_test": y_test,
            "history": pd.concat([lich_su_ae, lich_su], ignore_index=True),
            "selected_epoch": epoch, "selected_epoch_ae": epoch_ae,
            "n_params": sum(p.numel() for p in net.parameters())}


def chay_memae(train_loader, val_loader, test_loader, vocab_size, device, cfg=MEMAE_CFG):
    """Loss = CE tái tạo + α·entropy(trọng số địa chỉ bộ nhớ). Điểm bất thường = sai số tái tạo (CE theo ký tự)."""
    model = CharMemAE(vocab_size, mem_dim=cfg["mem_dim"], shrink_thres=cfg["shrink_thres"]).to(device)
    entropy = EntropyLossEncap()

    def ham_loss(m, ids):
        logits, att = m(ids)
        # EntropyLossEncap trả về trung bình cả batch; cộng như nhau cho mọi mẫu để .mean() ra đúng loss của code gốc
        return ce_tung_mau(logits, ids) + cfg["entropy_weight"] * entropy(att)

    lich_su, epoch = huan_luyen(model, ham_loss, train_loader, val_loader, device, cfg["lr"], 0.0,
                                cfg["max_epochs"], cfg["patience"], None, "MemAE")
    ham_diem = lambda m, ids: ce_tung_mau(m(ids)[0], ids)
    s_val, y_val = diem_tung_mau(model, val_loader, ham_diem, device)
    s_test, y_test = diem_tung_mau(model, test_loader, ham_diem, device)
    return {"model": model, "s_val": s_val, "y_val": y_val, "s_test": s_test, "y_test": y_test,
            "history": lich_su, "selected_epoch": epoch, "n_params": sum(p.numel() for p in model.parameters())}


def chay_sota(ten, train_loader, val_loader, test_loader, vocab_size, device, seed, max_len=216):
    """Điểm vào cho notebook. ten: "Deep SVDD", "MemAE", "NeuTraL AD" hoặc "NeuTraL AD (mul)"."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % 2**32)
    start = time.perf_counter()
    if ten == "Deep SVDD":
        result = chay_deep_svdd(train_loader, val_loader, test_loader, vocab_size, device, max_len=max_len)
    elif ten == "MemAE":
        result = chay_memae(train_loader, val_loader, test_loader, vocab_size, device)
    elif ten == "NeuTraL AD":
        # để riêng ở sv2_neutral_ad.py vì phần chép từ code gốc thuộc giấy phép AGPL-3.0
        from sv2_neutral_ad import chay_neutral_ad
        result = chay_neutral_ad(train_loader, val_loader, test_loader, vocab_size, device, max_len=max_len,
                                 huan_luyen=huan_luyen, diem_tung_mau=diem_tung_mau)
    elif ten == "NeuTraL AD (mul)":
        from sv2_neutral_ad import NEUTRAL_CFG_MUL, chay_neutral_ad
        result = chay_neutral_ad(train_loader, val_loader, test_loader, vocab_size, device, cfg=NEUTRAL_CFG_MUL,
                                 max_len=max_len, huan_luyen=huan_luyen, diem_tung_mau=diem_tung_mau, ten=ten)
    else:
        raise ValueError(ten)
    result["train_time"] = time.perf_counter() - start
    return result
