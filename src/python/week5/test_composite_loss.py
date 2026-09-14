"""Unit test cho composite_loss.py - Tuần 5 (SV2).

Chạy:  python src/python/week5/test_composite_loss.py

Kiểm tra 3 nhóm:
    NHÓM 1 - Không phá code cũ: bản mới phải cho ra ĐÚNG TỪNG CON SỐ như bản gốc SV1.
    NHÓM 2 - Luồng loss: công thức GradNorm, EMA, chặn biên, cờ Fixed/Adaptive, gradient.
    NHÓM 3 - Sanity check Gate activation theo yêu cầu bắt buộc của kế hoạch.

Test dùng mô hình giả nhỏ (_MoHinhGia) mô phỏng đúng giao diện MS1DCNNAE trong
notebook: forward(ids, return_latent=True) -> (reconstruction, z_tilde, g) và
encode(ids) -> (z_tilde, g). Nhờ vậy test chạy trong vài giây, không cần dataset.
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from composite_loss import (AdaptiveLambdaCon, GateActivationMonitor, augment_char_ids, composite_loss,
                            fixed_composite_loss, gradient_norm_ratio, shared_encoder_parameters)

so_test_dat, so_test_hong = 0, 0


def kiem_tra(dieu_kien, ten):
    global so_test_dat, so_test_hong
    if dieu_kien:
        so_test_dat += 1
        print(f"  [DAT ] {ten}")
    else:
        so_test_hong += 1
        print(f"  [HONG] {ten}")


class _CongDon(nn.Module):
    """Encoder giả: Conv1d để có tham số thật cho autograd.grad()."""

    def __init__(self, kenh_vao, kenh_ra):
        super().__init__()
        self.conv = nn.Conv1d(kenh_vao, kenh_ra, 3, padding=1)

    def forward(self, x):
        return F.relu(self.conv(x))


class _MoHinhGia(nn.Module):
    """Mô phỏng giao diện MS1DCNNAE: embedding -> encoder -> gate -> decoder."""

    def __init__(self, vocab_size=10, embedding_dim=4, kenh_latent=6):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = _CongDon(embedding_dim, kenh_latent)
        self.gate = nn.Linear(kenh_latent, kenh_latent)
        self.decoder = nn.Conv1d(kenh_latent, vocab_size, 3, padding=1)

    def encode(self, input_ids):
        z = self.encoder(self.embedding(input_ids).transpose(1, 2))
        g = torch.sigmoid(self.gate(z.mean(dim=2)))
        return z * g.unsqueeze(2), g

    def forward(self, input_ids, return_latent=False):
        z_tilde, g = self.encode(input_ids)
        reconstruction = self.decoder(z_tilde)
        return (reconstruction, z_tilde, g) if return_latent else reconstruction


def _du_lieu_thu(seed=0, batch=4, do_dai=8, vocab_size=10):
    torch.manual_seed(seed)
    model = _MoHinhGia(vocab_size=vocab_size)
    ids = torch.randint(1, vocab_size, (batch, do_dai))
    ids[:, -2:] = 0  # thêm PAD ở cuối cho giống dữ liệu thật
    reconstruction, z_tilde, g = model(ids, return_latent=True)
    z_tilde_prime, _ = model.encode(augment_char_ids(ids, probability=0.3))
    target = F.one_hot(ids, num_classes=vocab_size).permute(0, 2, 1).float()
    return model, ids, reconstruction, target, z_tilde, z_tilde_prime, g


# ===========================================================================
print("\nNHOM 1 - Khong pha code cu (doi chieu voi ban goc SV1)")
# ===========================================================================

def _fixed_composite_loss_BAN_GOC_SV1(reconstruction, target, z_tilde, z_tilde_prime, gate, lambda_con=0.1, lambda_sparse=1e-3):
    """Chép nguyên văn bản SV1 trước khi SV2 mở rộng, dùng làm mốc đối chiếu."""
    losses = {"L_rec": F.mse_loss(reconstruction, target), "L_con": F.mse_loss(z_tilde, z_tilde_prime), "L_sparse": gate.abs().mean()}
    losses["L_total"] = losses["L_rec"] + lambda_con * losses["L_con"] + lambda_sparse * losses["L_sparse"]
    return losses


_, _, rec, tar, zt, ztp, gt = _du_lieu_thu()
cu = _fixed_composite_loss_BAN_GOC_SV1(rec, tar, zt, ztp, gt, 0.1, 1e-3)
moi = fixed_composite_loss(rec, tar, zt, ztp, gt, 0.1, 1e-3)
kiem_tra(all(torch.equal(cu[k], moi[k]) for k in ("L_rec", "L_con", "L_sparse", "L_total")),
         "fixed_composite_loss cho ra dung tung con so nhu ban goc SV1 (bit-identical)")
kiem_tra(set(cu) == set(moi), "Ban moi tra ve DUNG 4 khoa nhu ban cu - khong thieu, khong thua")


def _mo_phong_vong_lap_notebook(losses):
    """Chep nguyen van cach train_composite_epoch trong notebook cong don totals.

    Test hoi quy cho mot loi that: neu fixed_composite_loss tra ve them khoa
    (vd lambda_con la float), vong lap nay chet vi KeyError/AttributeError.
    """
    totals = {name: 0.0 for name in ("L_total", "L_rec", "L_con", "L_sparse", "g_mean")}
    for name in losses:
        totals[name] += losses[name].item() * 2
    return totals


loi_vong_lap = None
try:
    _mo_phong_vong_lap_notebook(fixed_composite_loss(rec, tar, zt, ztp, gt, 0.1, 1e-3))
except Exception as e:
    loi_vong_lap = e
kiem_tra(loi_vong_lap is None, "Vong lap 'for name in losses' cua notebook chay duoc voi dict tra ve moi")

# composite_loss() (API moi) MOI duoc phep tra ve them khoa chan doan.
lo_moi = composite_loss(rec, tar, zt, ztp, gt, 0.1, 1e-3, mode="fixed")
kiem_tra("lambda_con" in lo_moi and "lambda_sparse" in lo_moi,
         "composite_loss() van tra ve them lambda_con/lambda_sparse de ghi log")


class _CELoss(nn.Module):
    def forward(self, logits, target):
        ids = target.argmax(dim=1) if target.ndim == 3 else target
        e = F.cross_entropy(logits, ids, ignore_index=0, reduction="none")
        return (e.sum(dim=1) / ids.ne(0).sum(dim=1).clamp_min(1)).mean()


ce = _CELoss()
kiem_tra(torch.equal(fixed_composite_loss(rec, tar, zt, ztp, gt, 0.1, 1e-5, ce)["L_rec"], ce(rec, tar)),
         "Tham so reconstruction_loss (Cross-Entropy) van hoat dong nhu notebook dang goi")

ids_pad = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 1, 2, 0]])
torch.manual_seed(0)
aug = augment_char_ids(ids_pad, probability=1.0)
kiem_tra(torch.equal(aug[ids_pad == 0], ids_pad[ids_pad == 0]), "augment_char_ids giu nguyen vi tri <PAD>")
kiem_tra(bool((aug[ids_pad != 0] == 1).all()), "augment_char_ids doi token khong-PAD thanh <UNK> khi probability=1")

# ===========================================================================
print("\nNHOM 2 - Luong loss va co che Adaptive")
# ===========================================================================

model, ids, rec, tar, zt, ztp, gt = _du_lieu_thu(seed=1)
W = shared_encoder_parameters(model)
kiem_tra(len(W) == 2 and all(p.requires_grad for p in W), "shared_encoder_parameters lay dung tham so Encoder (weight + bias)")

L_rec = F.mse_loss(rec, tar)
L_con = F.mse_loss(zt, ztp)
lam_hat, G_rec, G_con = gradient_norm_ratio(L_rec, L_con, W)

# Đối chiếu với chuẩn Frobenius tính thủ công.
g_rec_tay = torch.sqrt(sum((g.double() ** 2).sum() for g in torch.autograd.grad(L_rec, W, retain_graph=True))).item()
g_con_tay = torch.sqrt(sum((g.double() ** 2).sum() for g in torch.autograd.grad(L_con, W, retain_graph=True))).item()
kiem_tra(abs(G_rec - g_rec_tay) < 1e-9 and abs(G_con - g_con_tay) < 1e-9, "G_rec, G_con khop voi chuan Frobenius tinh thu cong")
kiem_tra(abs(lam_hat - G_rec / (G_con + 1e-8)) < 1e-9, "lambda_hat = G_rec / (G_con + eps) dung cong thuc")

# Đồ thị phải còn nguyên để backward() chạy được sau khi đã gọi autograd.grad 2 lần.
(L_rec + 0.1 * L_con).backward()
kiem_tra(W[0].grad is not None and torch.any(W[0].grad != 0), "Sau gradient_norm_ratio van backward() duoc (retain_graph dung)")

# EMA đúng công thức λ(t) = β·λ(t-1) + (1-β)·λ̂(t)
model, ids, rec, tar, zt, ztp, gt = _du_lieu_thu(seed=2)
W = shared_encoder_parameters(model)
L_rec, L_con = F.mse_loss(rec, tar), F.mse_loss(zt, ztp)
ctrl = AdaptiveLambdaCon(beta=0.9, lambda_init=1.0)
r = ctrl.update(L_rec, L_con, W)
ky_vong = 0.9 * 1.0 + 0.1 * r["lambda_hat"]
kiem_tra(abs(r["lambda_con"] - ky_vong) < 1e-9, "EMA dung cong thuc beta*lambda(t-1) + (1-beta)*lambda_hat(t)")
kiem_tra(isinstance(r["lambda_con"], float), "lambda_con la so thuc Python - khong co gradient chay nguoc vao trong so")

# G_rec >> G_con thì λ̂ > 1 (ý tưởng cốt lõi của GradNorm).
tiny = nn.Linear(4, 4)
x = torch.randn(3, 4)
lam2, gr2, gc2 = gradient_norm_ratio((tiny(x) ** 2).sum() * 10.0, (tiny(x) ** 2).sum() * 0.01, list(tiny.parameters()))
kiem_tra(lam2 > 1.0 and gr2 > gc2, "G_rec >> G_con thi lambda_hat > 1 (tang trong so cho L_con)")

# Chặn biên khi G_con -> 0.
z_same = torch.randn(2, 3, 4, requires_grad=True)
lin = nn.Linear(4, 4)
L_rec_b = (lin(z_same) ** 2).sum()
L_con_b = F.mse_loss(lin(z_same), lin(z_same).detach() * 1.0) * 0.0 + (lin(z_same) * 0).sum() + 1e-30 * (lin(z_same) ** 2).sum()
ctrl_b = AdaptiveLambdaCon(beta=0.0, lambda_init=1.0, lambda_max=50.0)
rb = ctrl_b.update(L_rec_b, L_con_b, list(lin.parameters()))
kiem_tra(rb["lambda_con"] <= 50.0, "lambda bi chan tren boi lambda_max khi G_con tien ve 0 (chong no loss)")

ctrl_c = AdaptiveLambdaCon(beta=0.0, lambda_init=1.0, lambda_min=0.5)
kiem_tra(AdaptiveLambdaCon(lambda_init=1e-9, lambda_min=0.5).lambda_value >= 0.5, "lambda khoi tao bi chan duoi boi lambda_min")

# update_every: chỉ tính lại sau mỗi N bước.
model, ids, rec, tar, zt, ztp, gt = _du_lieu_thu(seed=3)
W = shared_encoder_parameters(model)
L_rec, L_con = F.mse_loss(rec, tar), F.mse_loss(zt, ztp)
ctrl_n = AdaptiveLambdaCon(beta=0.9, update_every=3)
co_tinh = [ctrl_n.update(L_rec, L_con, W)["recomputed"] for _ in range(6)]
kiem_tra(co_tinh == [True, False, False, True, False, False], "update_every=3 chi tinh lai lambda o buoc 1 va 4")
kiem_tra(ctrl_n.history[1]["lambda_con"] == ctrl_n.history[0]["lambda_con"], "Buoc khong tinh lai thi dung lai lambda hien hanh")

# Cờ bật/tắt: Fixed vs Adaptive chỉ khác ở trọng số của L_con.
model, ids, rec, tar, zt, ztp, gt = _du_lieu_thu(seed=4)
W = shared_encoder_parameters(model)
ctrl_f = AdaptiveLambdaCon(beta=0.9, lambda_init=1.0)
lo_fixed = composite_loss(rec, tar, zt, ztp, gt, 0.1, 1e-5, mode="fixed")
lo_adapt = composite_loss(rec, tar, zt, ztp, gt, 0.1, 1e-5, mode="adaptive", controller=ctrl_f, shared_parameters=W)
kiem_tra(torch.equal(lo_fixed["L_rec"], lo_adapt["L_rec"]) and torch.equal(lo_fixed["L_sparse"], lo_adapt["L_sparse"]),
         "Doi mode KHONG lam thay doi L_rec va L_sparse - chi doi trong so cua L_con")
kiem_tra(lo_adapt["lambda_con"] != 0.1 and "G_rec" in lo_adapt and "G_con" in lo_adapt,
         "mode='adaptive' thay lambda_con bang gia tri tu controller va ghi lai G_rec/G_con")
kiem_tra(abs(lo_adapt["L_total"].item() - (lo_adapt["L_rec"] + lo_adapt["lambda_con"] * lo_adapt["L_con"] + 1e-5 * lo_adapt["L_sparse"]).item()) < 1e-6,
         "L_total = L_rec + lambda_con*L_con + lambda_sparse*L_sparse")

loi = None
try:
    composite_loss(rec, tar, zt, ztp, gt, mode="adaptive")
except ValueError as e:
    loi = e
kiem_tra(loi is not None, "mode='adaptive' thieu controller/shared_parameters thi bao loi ro rang")

# ===========================================================================
print("\nNHOM 3 - Sanity check Gate activation (bat buoc theo ke hoach)")
# ===========================================================================

mon = GateActivationMonitor(nguong_mo=0.95, kien_nhan=3, he_so_tang=10.0)
ket = [mon.update(g, 1e-5) for g in (0.97, 0.98, 0.99)]
kiem_tra(not ket[0]["canh_bao"] and not ket[1]["canh_bao"] and ket[2]["canh_bao"],
         "g >= 0.95 lien tiep 3 lan thi moi canh bao (dung kien_nhan, khong bao som)")
kiem_tra(abs(ket[2]["lambda_sparse_de_xuat"] - 1e-4) < 1e-12, "Khi canh bao thi de xuat tang lambda_sparse gap 10 lan")
kiem_tra(ket[2]["lambda_sparse_ap_dung"] == 1e-5, "Mac dinh KHONG tu doi lambda_sparse - chi de xuat (giu tinh tai lap)")

mon2 = GateActivationMonitor(nguong_mo=0.95, kien_nhan=3, auto_apply=True)
k2 = [mon2.update(g, 1e-5) for g in (0.97, 0.98, 0.99)][-1]
kiem_tra(abs(k2["lambda_sparse_ap_dung"] - 1e-4) < 1e-12, "auto_apply=True thi moi thuc su ap dung gia tri moi")

mon3 = GateActivationMonitor(nguong_mo=0.95, kien_nhan=3)
kiem_tra(not any(mon3.update(g, 1e-5)["canh_bao"] for g in (0.97, 0.98, 0.80, 0.99, 0.99)),
         "Chuoi bi ngat quang (g tut xuong 0.80) thi dem lai tu dau, khong canh bao")

mon4 = GateActivationMonitor(nguong_mo=0.95, kien_nhan=2)
kiem_tra(not any(mon4.update(g, 1e-5)["canh_bao"] for g in (0.5, 0.6, 0.7, 0.88)),
         "Gate dang loc binh thuong (g < nguong) thi khong canh bao")

# ===========================================================================
print("")
print("NHOM 4 - Fallback Loss va phat hien mat on dinh (ke hoach Tuan 6)")
# ===========================================================================

from composite_loss import fallback_loss, is_adaptive_unstable

# --- fallback_loss: dung cong thuc L = L_rec + lambda*L_con, KHONG co L_sparse ---
model4, ids4, rec4, tar4, zt4, ztp4, gt4 = _du_lieu_thu(seed=5)
fb = fallback_loss(rec4, tar4, zt4, ztp4, lambda_con=1.0)
kiem_tra(set(fb) == {"L_rec", "L_con", "L_total"}, "fallback_loss tra ve dung 3 khoa, KHONG co L_sparse")
kiem_tra(abs(fb["L_total"].item() - (fb["L_rec"] + 1.0 * fb["L_con"]).item()) < 1e-7,
         "fallback_loss: L_total = L_rec + lambda*L_con dung cong thuc ke hoach")
fb2 = fallback_loss(rec4, tar4, zt4, ztp4, lambda_con=0.3)
kiem_tra(abs(fb2["L_total"].item() - (fb["L_rec"] + 0.3 * fb["L_con"]).item()) < 1e-7,
         "fallback_loss doi lambda thi L_total doi theo dung ti le")
kiem_tra(torch.equal(fb["L_rec"], fixed_composite_loss(rec4, tar4, zt4, ztp4, gt4, 1.0, 0.0)["L_rec"]),
         "L_rec cua fallback khop voi L_rec cua fixed_composite_loss")
fb["L_total"].backward()
kiem_tra(model4.encoder.conv.weight.grad is not None, "fallback_loss backward() duoc")
kiem_tra(torch.equal(fallback_loss(rec4, tar4, zt4, ztp4, 1.0, ce)["L_rec"], ce(rec4, tar4)),
         "fallback_loss nhan reconstruction_loss (Cross-Entropy) nhu cac ham khac")

# --- is_adaptive_unstable: 3 dau hieu ---
kiem_tra(not is_adaptive_unstable([1.0, 0.9, 0.8, 0.75, 0.7, 0.68])[0], "Loss giam deu -> KHONG bao mat on dinh")
_on, _ly = is_adaptive_unstable([1.0, 0.9, 0.8, 0.75, 0.7, float("nan")])
kiem_tra(_on and "NaN" in _ly, "Phat hien NaN")
_on, _ly = is_adaptive_unstable([1.0, 0.9, 0.8, 0.75, 0.7, float("inf")])
kiem_tra(_on and "Inf" in _ly, "Phat hien Inf")
kiem_tra(is_adaptive_unstable([1.0, 1.0, 1.0, 1.0, 1.0, 9.0], blowup_ratio=5.0)[0],
         "Phat hien loss tang dot bien (9.0 > 5x trung binh 1.0)")
kiem_tra(not is_adaptive_unstable([1.0, 1.0, 1.0, 1.0, 1.0, 4.0], blowup_ratio=5.0)[0],
         "Tang nhung chua qua nguong blowup_ratio -> khong bao")
kiem_tra(not is_adaptive_unstable([1.0, 2.0])[0], "Chuoi qua ngan (< window+1) -> khong ket luan voi")

# Dau hieu 3: lambda cham tran - tinh huong THAT do duoc o Tuan 5 (lambda leo toi 926/1000)
_on, _ly = is_adaptive_unstable([1.0] * 6, lambda_history=[926.48], lambda_max=1e3)
kiem_tra(_on and "926" in _ly, "Phat hien lambda cham tran (926/1000) du loss van binh thuong")
kiem_tra(not is_adaptive_unstable([1.0] * 6, lambda_history=[1.0], lambda_max=1e3)[0], "lambda con xa tran -> khong bao")
kiem_tra(not is_adaptive_unstable([1.0] * 6, lambda_history=[926.48])[0], "Khong truyen lambda_max thi bo qua dau hieu 3, khong crash")
kiem_tra(is_adaptive_unstable([1.0] * 6, lambda_history=[0.95], lambda_max=1.0)[0], "Chan lambda_max=1.0 va lambda=0.95 -> van bao cham tran")

# ===========================================================================
print(f"\n{'='*62}\nKET QUA: {so_test_dat} DAT / {so_test_hong} HONG (tong {so_test_dat + so_test_hong})")
print(f"Thiet bi: {'cuda' if torch.cuda.is_available() else 'cpu'} | torch {torch.__version__}")
print("="*62)
sys.exit(1 if so_test_hong else 0)
