"""Vì sao baseline CNN-AE yếu? Tách riêng ảnh hưởng của CÁCH CHẤM ĐIỂM (SV2, Tuần 8).

Triệu chứng (bảng 5 split của SV1, tập Test):

    CNN-AE : AUROC 0,9429 | F2 0,9458 | Precision 0,832 | FPR 0,616
    MSLG-CAE: AUROC 0,9838 | F2 0,9800 | Precision 0,938 | FPR 0,203

FPR 0,62 nghĩa là để đạt Recall cao, ngưỡng phải hạ tới mức báo động gần 2/3 số request
lành tính. F2 = 0,946 cũng chỉ nhỉnh hơn mức "báo tất cả là tấn công" (0,9397).

Giả thuyết: không phải do kiến trúc mà do **cách chấm điểm**. `cnn_cfg` đang đặt

    score_fraction = 1.0        -> lấy trung bình lỗi trên TOÀN BỘ chuỗi
    score_length_power = -0.8   -> nhân điểm với (độ dài / max_len)^(-0,8)

trong khi MSLG-CAE dùng 0,06 và LSTM-AE dùng 0,2. Payload tấn công thường chỉ chiếm vài
chục ký tự trong một request dài, nên lấy trung bình toàn chuỗi sẽ **pha loãng** tín hiệu.

Thí nghiệm: huấn luyện CNN-AE ĐÚNG MỘT LẦN cho mỗi seed, rồi chấm điểm lại nhiều kiểu
trên cùng mô hình đó. Khác biệt quan sát được vì thế chỉ đến từ cách chấm điểm.

    python src/python/week8/chan_doan_cnn_ae.py            # 3 seed mặc định

Ghi ra: ket_qua/chan_doan_cnn_ae.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in ("week3", "week5", "week6", "week7"):
    sys.path.insert(0, os.path.join(ROOT, "src", "python", p))

from dataloader import create_dataloaders
from pilot_check import nguong_toi_da_F1, nguong_toi_da_F2
from doi_chieu_cong_bang import nap_tu_notebook
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)

TRAIN_N, VAL_N, EPOCHS, BATCH = 15_000, 15_000, 3, 128
SEEDS = (7, 99, 2024)
KET_QUA = os.path.join(HERE, "ket_qua")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Các kiểu chấm điểm đem so. "bản của SV1" là cấu hình đang dùng trong notebook.
CACH_CHAM = {
    "bản của SV1 (toàn chuỗi, mũ độ dài -0,8)": dict(fraction=1.0, temperature=1.7, length_power=-0.8),
    "toàn chuỗi, bỏ mũ độ dài": dict(fraction=1.0, temperature=1.7, length_power=0.0),
    "top 20% (như LSTM-AE)": dict(fraction=0.2, temperature=1.0, length_power=0.0),
    "top 6% (như MSLG-CAE)": dict(fraction=0.06, temperature=1.25, length_power=0.0),
    "top 5% (như PILOT Tuần 6)": dict(fraction=0.05, temperature=2.0, length_power=0.0),
}


@torch.no_grad()
def cham_diem(model, loader, fraction, temperature, length_power):
    """Điểm bất thường: trung bình `fraction` phần trăm token có lỗi CE cao nhất."""
    model.eval()
    scores, labels = [], []
    for input_ids, y in loader:
        input_ids = input_ids.to(DEV)
        logits = model(input_ids)
        errors = F.cross_entropy(logits / temperature, input_ids, ignore_index=0,
                                 reduction="none").masked_fill(input_ids.eq(0), 0)
        lengths = input_ids.ne(0).sum(1).clamp_min(1)
        counts = (lengths * fraction).ceil().long().clamp_min(1)
        top = errors.sort(1, descending=True).values.cumsum(1)
        diem = top.gather(1, (counts - 1)[:, None]).squeeze(1) / counts
        if length_power:
            diem = diem * (lengths / input_ids.shape[1]).pow(length_power)
        scores.append(diem.cpu().numpy()); labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels)


def do_chi_so(labels, scores):
    T1, T2 = nguong_toi_da_F1(labels, scores), nguong_toi_da_F2(labels, scores)
    p1, p2 = (scores >= T1).astype(int), (scores >= T2).astype(int)
    am = labels == 0
    return {"AUROC": float(roc_auc_score(labels, scores)),
            "AUPRC": float(average_precision_score(labels, scores)),
            "T_sao_F1": float(T1), "F1": float(f1_score(labels, p1)),
            "Precision": float(precision_score(labels, p1)),
            "Recall": float(recall_score(labels, p1)),
            "FPR": float(((scores >= T1) & am).sum() / am.sum()),
            "T_sao_F2": float(T2), "F2_tai_T_F2": float(fbeta_score(labels, p2, beta=2)),
            "Precision_tai_T_F2": float(precision_score(labels, p2)),
            "FPR_tai_T_F2": float(((scores >= T2) & am).sum() / am.sum())}


def chay_mot_seed(seed, train_sub, val_sub, vocab_size, G, denoising=0.0):
    bat_dau = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(train_sub, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    vloader = DataLoader(val_sub, batch_size=256, shuffle=False)

    # Đúng kiến trúc CNN-AE của SV1: một nhánh, kernel 17, width 576, không Gate
    model = G["MS1DCNNAE"](vocab_size, 32, (576,), (768, 69), (17,), use_gate=False).to(DEV)
    model.pad_index = 0
    ce = G["CharCE"]()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tong = n = 0
        for input_ids, _ in loader:
            input_ids = input_ids.to(DEV)
            # Denoising: che ngẫu nhiên một tỉ lệ ký tự thành <UNK> rồi bắt mô hình khôi phục
            # bản gốc. MSLG-CAE được huấn luyện kiểu này (denoising 0,05), CNN-AE thì không.
            dau_vao = G["mask_chars"](input_ids, denoising) if denoising else input_ids
            optimizer.zero_grad(set_to_none=True)
            loss = ce(model(dau_vao), input_ids)
            loss.backward(); optimizer.step()
            tong += loss.item() * len(input_ids); n += len(input_ids)
        print(f"  [CNN-AE denoising={denoising} seed={seed}] ep{epoch}/{EPOCHS} L_rec={tong / n:.5f} "
              f"({time.perf_counter() - bat_dau:.0f}s)", flush=True)

    ket = []
    for ten, cfg in CACH_CHAM.items():
        scores, labels = cham_diem(model, vloader, **cfg)
        ket.append({"cach_cham": ten, "seed": seed, "denoising": denoising,
                    "L_rec_cuoi": tong / n, **cfg, **do_chi_so(labels, scores)})
        r = ket[-1]
        print(f"    {ten:42s} AUROC={r['AUROC']:.5f} F2={r['F2_tai_T_F2']:.5f} "
              f"FPR(T*F2)={r['FPR_tai_T_F2']:.3f}", flush=True)
    print(f"  -> xong seed {seed} ({time.perf_counter() - bat_dau:.0f}s)\n", flush=True)
    return ket


if __name__ == "__main__":
    bo_phan_tich = argparse.ArgumentParser()
    bo_phan_tich.add_argument("seeds", type=int, nargs="*", default=list(SEEDS))
    bo_phan_tich.add_argument("--denoising", type=float, default=0.0,
                              help="tỉ lệ ký tự bị che khi huấn luyện (MSLG-CAE dùng 0.05)")
    tham_so = bo_phan_tich.parse_args()
    SEEDS, DENOISING = tuple(tham_so.seeds), tham_so.denoising
    torch.set_num_threads(os.cpu_count() or 4)
    print(f"Thiết bị: {DEV} | seeds={SEEDS} | denoising={DENOISING}", flush=True)
    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
        batch_size=BATCH, seed=523)
    rng = np.random.default_rng(0)   # trùng thứ tự bốc mẫu của pilot_check.py
    train_sub = Subset(train_loader.dataset,
                       rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset,
                     rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())
    G = nap_tu_notebook("class MS1DCNNAE", "class CharCE")
    G.update(nap_tu_notebook("def mask_chars"))

    os.makedirs(KET_QUA, exist_ok=True)
    duong_dan = os.path.join(KET_QUA, "chan_doan_cnn_ae.json")
    ket_qua = json.load(open(duong_dan, encoding="utf-8")) if os.path.exists(duong_dan) else []
    da_co = {(r["seed"], r.get("denoising", 0.0)) for r in ket_qua}
    for seed in SEEDS:
        if (seed, DENOISING) in da_co:
            print(f"Bỏ qua seed {seed} (đã có).", flush=True)
            continue
        ket_qua.extend(chay_mot_seed(seed, train_sub, val_sub, info["vocab_size"], G, DENOISING))
        json.dump(ket_qua, open(duong_dan, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print(f"TRUNG BÌNH THEO CÁCH CHẤM ĐIỂM (denoising={DENOISING}):")
    for ten in CACH_CHAM:
        rows = [r for r in ket_qua if r["cach_cham"] == ten and r.get("denoising", 0.0) == DENOISING]
        if not rows:
            continue
        f = lambda k: np.mean([r[k] for r in rows])
        print(f"  {ten:42s} AUROC {f('AUROC'):.5f} | F2(T*F2) {f('F2_tai_T_F2'):.5f} | "
              f"FPR(T*F2) {f('FPR_tai_T_F2'):.3f} | {len(rows)} seed")
    print("DONE", flush=True)
