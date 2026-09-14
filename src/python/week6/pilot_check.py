"""PILOT CHECK Gate — Tuần 6 theo kế hoạch (bắt buộc theo yêu cầu GVHD).

Mục đích: trả lời câu hỏi "Latent Feature Gate có thực sự giúp ích không?" TRƯỚC khi
đổ công sức vào 3-5 seed chính thức ở Tuần 9-11. Không đặt cược toàn bộ đồ án vào một
phương án Gate duy nhất.

Ba cấu hình so sánh (chỉ khác nhau ở khối Gate, mọi thứ khác giữ nguyên):

    Cấu hình 1  — Baseline, KHÔNG Gate          z_tilde = z
    Cấu hình 2  — Phương án A (multiplicative)  z_tilde = g ⊙ z
    Cấu hình 2' — Phương án A' (Highway)        z_tilde = (1-g) ⊙ z + g ⊙ h(z)

Ngưỡng quyết định theo đúng kế hoạch:

    F2(C2) >= F2(C1)                  -> giữ Phương án A, đi tiếp theo kế hoạch gốc
    F2(C2) <  F2(C1)                  -> thử Phương án A'
    A' vẫn không hơn Baseline         -> chuyển Phương án B (= Cấu hình 1, không Gate);
                                         LFG thành phần phân tích ở Chương 4
                                         (kết quả âm tính vẫn có giá trị khoa học)

Huấn luyện bằng Reconstruction Loss THUẦN (không Composite) — đúng định nghĩa Cấu hình
1/2 trong Bảng Ablation Tuần 11, để khác biệt quan sát được chỉ đến từ Gate.

Cách chạy:

    python src/python/week6/pilot_check.py

Quy mô mặc định là bản RÚT GỌN để chạy được trên CPU. Trên GPU thì tăng TRAIN_N/EPOCHS.
"""

import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week3"))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week5"))

from dataloader import create_dataloaders
from mo_hinh_tham_chieu import MS1DCNNAE, CharCrossEntropy, cham_diem

TRAIN_N, VAL_N, EPOCHS, BATCH = 15_000, 15_000, 3, 128
SEEDS = (523, 42)          # kế hoạch ghi "1 seed"; xem ghi chú ở cuối file vì sao dùng 2
LR, DENOISING, TOP_FRACTION, TEMPERATURE = 5e-4, 0.05, 0.05, 2.0
KET_QUA = os.path.join(HERE, "ket_qua")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LatentFeatureGateHighway(nn.Module):
    """Phương án A' — Gate có đường dẫn tắt kiểu Highway Network.

        g       = sigmoid(W_g · GAP(z))
        h(z)    = relu(W_h · GAP(z))
        z_tilde = (1-g) ⊙ z + g ⊙ h(z)

    Ý tưởng: khi gate đóng (g→0) thì z_tilde → z, tức **giữ nguyên thông tin gốc** thay vì
    xoá sạch như multiplicative gate (g⊙z → 0). Mục đích là giảm rủi ro mất Recall.

    Nguồn: Srivastava, Greff & Schmidhuber (2015), Highway Networks.
    """

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Linear(channels, channels)
        self.transform = nn.Linear(channels, channels)

    def forward(self, z):
        squeeze = z.mean(dim=2)
        g = torch.sigmoid(self.gate(squeeze))
        h = torch.relu(self.transform(squeeze))
        z_tilde = (1 - g).unsqueeze(2) * z + g.unsqueeze(2) * h.unsqueeze(2)
        return z_tilde, g


def tao_mo_hinh(vocab_size, cau_hinh):
    """cau_hinh: 'C1' (không Gate) | 'C2' (Phương án A) | 'C2p' (Phương án A')."""
    model = MS1DCNNAE(vocab_size, use_gate=(cau_hinh != "C1")).to(DEV)
    if cau_hinh == "C2p":
        # Chỉ thay đúng khối Gate; số kênh latent lấy từ chính model để không hardcode.
        kenh = model.gate_module.gate.in_features
        model.gate_module = LatentFeatureGateHighway(kenh).to(DEV)
    model.reconstruction_loss = CharCrossEntropy()
    model.denoising_probability = DENOISING
    model.score_top_fraction, model.score_temperature = TOP_FRACTION, TEMPERATURE
    return model


def nguong_toi_da_F1(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    mau = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], mau, out=np.zeros_like(mau), where=mau > 0)
    return float(thresholds[int(np.argmax(f1))])


def nguong_toi_da_F2(labels, scores):
    """T* tối đa F2 - dùng để kiểm tra chéo, xem mục "lỗi logic" trong log Tuần 6.

    Quy tắc của kế hoạch chọn T* tối đa F1 rồi lại đem F2 ra phán xử A/A'/B. Cấu hình nào
    có đường Precision-Recall phẳng hơn sẽ bị thiệt một cách hệ thống. Đo thêm ở đây để
    biết kết luận có đổi khi bỏ sự bất nhất đó không.
    """
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    p_, r_ = precision[:-1], recall[:-1]
    mau = 4 * p_ + r_
    f2 = np.divide(5 * p_ * r_, mau, out=np.zeros_like(mau), where=mau > 0)
    return float(thresholds[int(np.argmax(f2))])


def chay_mot_cau_hinh(cau_hinh, seed, train_sub, val_sub, vocab_size):
    bat_dau = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(train_sub, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
    vloader = DataLoader(val_sub, batch_size=256, shuffle=False)
    model = tao_mo_hinh(vocab_size, cau_hinh)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    so_tham_so = sum(p.numel() for p in model.parameters())
    g_cuoi = float("nan")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tong, n = 0.0, 0
        tong_g = 0.0
        for input_ids, _ in loader:
            input_ids = input_ids.to(DEV)
            train_ids = input_ids  # denoising áp ở dưới nếu bật
            if model.denoising_probability:
                from composite_loss import augment_char_ids
                train_ids = augment_char_ids(input_ids, probability=model.denoising_probability)
            optimizer.zero_grad()
            reconstruction, _, g = model(train_ids, return_latent=True)
            # Reconstruction Loss THUẦN - không Composite, đúng định nghĩa Cấu hình 1/2
            loss = model.reconstruction_loss(reconstruction, input_ids)
            loss.backward(); optimizer.step()
            tong += loss.item() * len(input_ids); tong_g += g.mean().item() * len(input_ids); n += len(input_ids)
        g_cuoi = tong_g / n
        print(f"  [{cau_hinh} seed={seed}] ep{epoch}/{EPOCHS} L_rec={tong/n:.5f} g={g_cuoi:.4f}", flush=True)
    scores, labels = cham_diem(model, vloader, DEV)
    T = nguong_toi_da_F1(labels, scores)
    pred = (scores >= T).astype(int)
    ket = {"cau_hinh": cau_hinh, "seed": seed, "so_tham_so": so_tham_so, "T_sao": T,
           "Precision": precision_score(labels, pred), "Recall": recall_score(labels, pred),
           "F1": f1_score(labels, pred), "F2": fbeta_score(labels, pred, beta=2),
           "AUROC": roc_auc_score(labels, scores), "AUPRC": average_precision_score(labels, scores),
           "FPR": float(((pred == 1) & (labels == 0)).sum() / (labels == 0).sum()),
           "g_cuoi": g_cuoi, "giay": time.perf_counter() - bat_dau}
    # Đo lại tại ngưỡng tối đa F2 để kiểm tra chéo (xem nguong_toi_da_F2)
    T2 = nguong_toi_da_F2(labels, scores)
    pred2 = (scores >= T2).astype(int)
    ket.update({"T_sao_F2": T2, "Precision_tai_T_F2": precision_score(labels, pred2),
                "Recall_tai_T_F2": recall_score(labels, pred2), "F2_tai_T_F2": fbeta_score(labels, pred2, beta=2)})
    # Lưu điểm thô để sau này đổi ngưỡng không phải huấn luyện lại
    os.makedirs(os.path.join(KET_QUA, "diem_tho"), exist_ok=True)
    np.savez_compressed(os.path.join(KET_QUA, "diem_tho", f"{cau_hinh}_seed{seed}.npz"), scores=scores, labels=labels)
    print(f"  -> P={ket['Precision']:.4f} R={ket['Recall']:.4f} F1={ket['F1']:.4f} "
          f"**F2={ket['F2']:.4f}** AUROC={ket['AUROC']:.4f} ({ket['giay']:.0f}s)\n", flush=True)
    return ket


def quyet_dinh(ket_qua, muc_y_nghia=0.05):
    """Áp ngưỡng quyết định của kế hoạch, NHƯNG chặn trước bằng kiểm định ý nghĩa.

    Vì sao cần chặn: quy tắc gốc chỉ so hai số trung bình. Nếu chênh lệch còn nhỏ hơn
    độ dao động giữa các seed thì "F2(C2) < F2(C1)" chỉ là nhiễu, và máy sẽ tuyên
    Phương án B một cách máy móc. Ở Tuần 4 nhóm đã dính đúng bẫy này: kết luận đổi dấu
    giữa hai lần chạy trên phần cứng khác nhau.

    Nên: nếu KHÔNG có cặp nào khác biệt có ý nghĩa thống kê -> trả về "CHUA_KET_LUAN"
    thay vì ép chọn A/A'/B.
    """
    from scipy import stats
    lay = lambda ch, m: [r[m] for r in ket_qua if r["cau_hinh"] == ch]
    tb = lambda ch, m: float(np.mean(lay(ch, m)))
    f2_c1, f2_c2, f2_c2p = tb("C1", "F2"), tb("C2", "F2"), tb("C2p", "F2")

    p_c2 = stats.ttest_ind(lay("C2", "F2"), lay("C1", "F2"), equal_var=False).pvalue if len(lay("C1", "F2")) > 1 else 1.0
    p_c2p = stats.ttest_ind(lay("C2p", "F2"), lay("C1", "F2"), equal_var=False).pvalue if len(lay("C1", "F2")) > 1 else 1.0
    if min(p_c2, p_c2p) > muc_y_nghia:
        return "CHUA_KET_LUAN", (
            f"Không cặp nào khác biệt có ý nghĩa thống kê: F2(C1) = {f2_c1:.5f} ± {np.std(lay('C1','F2'), ddof=1):.5f}, "
            f"F2(C2) = {f2_c2:.5f} (p = {p_c2:.3f}), F2(C2') = {f2_c2p:.5f} (p = {p_c2p:.3f}). "
            f"Chênh lệch nhỏ hơn dao động giữa các seed -> CHƯA đủ căn cứ chốt A/A'/B. "
            f"Cần chạy lại ở quy mô đầy đủ (toàn tập Train, đủ epoch) trước khi quyết định.")

    if f2_c2 >= f2_c1:
        return "A", (f"F2(Cấu hình 2) = {f2_c2:.5f} >= F2(Cấu hình 1) = {f2_c1:.5f} "
                     f"(chênh {f2_c2 - f2_c1:+.5f}) -> GIỮ Phương án A, đi tiếp theo kế hoạch gốc.")
    if f2_c2p >= f2_c1:
        return "A'", (f"F2(Cấu hình 2) = {f2_c2:.5f} < F2(Cấu hình 1) = {f2_c1:.5f}, nhưng "
                      f"F2(Cấu hình 2') = {f2_c2p:.5f} >= Baseline (chênh {f2_c2p - f2_c1:+.5f}) "
                      f"-> chuyển sang Phương án A' (Highway).")
    return "B", (f"Cả hai phương án Gate đều thua Baseline: F2(C1) = {f2_c1:.5f}, "
                 f"F2(C2) = {f2_c2:.5f} ({f2_c2 - f2_c1:+.5f}), F2(C2') = {f2_c2p:.5f} "
                 f"({f2_c2p - f2_c1:+.5f}) -> chuyển Phương án B (= Cấu hình 1, không Gate); "
                 f"LFG trở thành phần phân tích nguyên nhân ở Chương 4.")


if __name__ == "__main__":
    if len(sys.argv) > 1:  # vd: python pilot_check.py 7 2024 99  -> chay them 3 seed nay
        SEEDS = tuple(int(a) for a in sys.argv[1:])
    print(f"Thiết bị: {DEV} | torch {torch.__version__}")
    print(f"Quy mô: {TRAIN_N} mẫu Train, {EPOCHS} epoch, seeds={SEEDS}\n")
    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"), batch_size=BATCH, seed=523)
    rng = np.random.default_rng(0)
    train_sub = Subset(train_loader.dataset, rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset, rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())

    # Gộp với kết quả đã chạy trước (nếu có) để cộng dồn seed thay vì chạy lại từ đầu
    duong_dan = os.path.join(KET_QUA, "pilot_check.json")
    ket_qua = json.load(open(duong_dan, encoding="utf-8")) if os.path.exists(duong_dan) else []
    da_co = {(r["cau_hinh"], r["seed"]) for r in ket_qua}
    if ket_qua:
        print(f"Đã có sẵn {len(ket_qua)} lần chạy, bỏ qua các cặp (cấu hình, seed) trùng.")
    for cau_hinh in ("C1", "C2", "C2p"):
        for seed in SEEDS:
            if (cau_hinh, seed) in da_co:
                continue
            ket_qua.append(chay_mot_cau_hinh(cau_hinh, seed, train_sub, val_sub, info["vocab_size"]))

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump(ket_qua, open(os.path.join(KET_QUA, "pilot_check.json"), "w"), indent=1)

    ten = {"C1": "Cấu hình 1 (không Gate)", "C2": "Cấu hình 2 (A: g⊙z)", "C2p": "Cấu hình 2' (A': Highway)"}
    print("=" * 96)
    print(f"{'Cấu hình':<30}{'Params':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'F2':>9}{'AUROC':>9}{'FPR':>8}")
    for ch in ("C1", "C2", "C2p"):
        rs = [r for r in ket_qua if r["cau_hinh"] == ch]
        f = lambda m: float(np.mean([r[m] for r in rs]))
        print(f"{ten[ch]:<30}{rs[0]['so_tham_so']:>10,}{f('Precision'):>11.5f}{f('Recall'):>9.5f}"
              f"{f('F1'):>9.5f}{f('F2'):>9.5f}{f('AUROC'):>9.5f}{f('FPR'):>8.1%}")
    print("=" * 96)
    pa, dien_giai = quyet_dinh(ket_qua)
    print(f"\nQUYẾT ĐỊNH: Phương án {pa}\n{dien_giai}")
    json.dump({"phuong_an": pa, "dien_giai": dien_giai}, open(os.path.join(KET_QUA, "quyet_dinh.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nDONE")

# Ghi chú về số seed: kế hoạch ghi "chạy nhanh 1 seed". Ở Tuần 4 nhóm đã thử 1 seed và
# kết quả ĐỔI DẤU giữa 2 lần chạy trên phần cứng khác nhau (chênh lệch nhỏ hơn cả dao
# động của chính Cấu hình 1), nên 1 seed không đủ để chốt. Dùng 2 seed ở đây là mức tối
# thiểu để thấy được biên độ dao động; quyết định cuối vẫn cần 3-5 seed ở Tuần 9-11.
