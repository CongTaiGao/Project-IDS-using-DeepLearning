"""Kiểm chứng độc lập LSTM-AE ở quy mô rút gọn (phần baseline của SV2, Tuần 7).

Vì sao cần: kết quả 5 split của SV1 cho thấy LSTM-AE ngang/nhỉnh hơn MSLG-CAE. Đó là
lần chạy trên Colab với rất nhiều thứ khác nhau cùng lúc (2 giai đoạn huấn luyện, chấm
điểm khác nhau). Ở đây so lại trong điều kiện TỐI GIẢN và ĐỒNG NHẤT:

    - cùng tập con 15.000 mẫu Train / 15.000 mẫu Validation như PILOT CHECK Tuần 6
    - cùng 3 epoch, cùng seed
    - cùng hàm chấm điểm `cham_diem` (trung bình 5% token sai nhất, nhiệt độ 2,0)
    - điểm của MSLG-CAE lấy lại từ file đã lưu Tuần 6 (không huấn luyện lại)

Nhờ vậy khác biệt quan sát được chỉ đến từ KIẾN TRÚC, không phải từ cách chấm điểm
hay ngân sách huấn luyện.

    python src/python/week7/kiem_chung_lstm.py            # 3 seed mặc định
    python src/python/week7/kiem_chung_lstm.py 7 99       # chỉ định seed

Ghi ra: ket_qua/lstm_rut_gon.json và ket_qua/diem_tho/LSTM_seed<seed>.npz
"""

import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week3"))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week5"))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week6"))
sys.path.insert(0, HERE)

from dataloader import create_dataloaders
from mo_hinh_tham_chieu import cham_diem
from pilot_check import nguong_toi_da_F1, nguong_toi_da_F2
from doi_chieu_cong_bang import nap_tu_notebook
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)

# Giữ đúng quy mô của PILOT CHECK Tuần 6 để so sánh được với điểm đã lưu.
TRAIN_N, VAL_N, EPOCHS, BATCH = 15_000, 15_000, 3, 128
SEEDS = (7, 99, 2024)
LR, CLIP, TOP_FRACTION, TEMPERATURE = 3e-3, 5.0, 0.05, 2.0   # LR/CLIP theo lstm_cfg của SV1
KET_QUA = os.path.join(HERE, "ket_qua")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chay_mot_seed(seed, train_sub, val_sub, vocab_size, G):
    bat_dau = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(train_sub, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    vloader = DataLoader(val_sub, batch_size=256, shuffle=False)

    model = G["LSTMAE"](vocab_size).to(DEV)
    model.reconstruction_loss = G["CharCE"]()
    model.score_top_fraction, model.score_temperature = TOP_FRACTION, TEMPERATURE
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    so_tham_so = sum(p.numel() for p in model.parameters())

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tong = n = 0
        for input_ids, _ in loader:
            input_ids = input_ids.to(DEV)
            optimizer.zero_grad(set_to_none=True)
            loss = model.reconstruction_loss(model(input_ids), input_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
            tong += loss.item() * len(input_ids); n += len(input_ids)
        print(f"  [LSTM-AE seed={seed}] ep{epoch}/{EPOCHS} L_rec={tong / n:.5f} "
              f"({time.perf_counter() - bat_dau:.0f}s)", flush=True)

    scores, labels = cham_diem(model, vloader, DEV)
    ket = {"cau_hinh": "LSTM", "seed": seed, "so_tham_so": so_tham_so,
           "giay": time.perf_counter() - bat_dau}
    for ten, nguong in (("", nguong_toi_da_F1), ("_tai_T_F2", nguong_toi_da_F2)):
        T = nguong(labels, scores)
        pred = (scores >= T).astype(int)
        ket.update({f"T_sao{ten}": T,
                    f"Precision{ten}": precision_score(labels, pred),
                    f"Recall{ten}": recall_score(labels, pred),
                    f"F1{ten}": f1_score(labels, pred),
                    f"F2{ten}": fbeta_score(labels, pred, beta=2)})
    ket.update({"AUROC": roc_auc_score(labels, scores),
                "AUPRC": average_precision_score(labels, scores),
                "FPR": float(((scores >= ket["T_sao"]) & (labels == 0)).sum() / (labels == 0).sum())})
    os.makedirs(os.path.join(KET_QUA, "diem_tho"), exist_ok=True)
    np.savez_compressed(os.path.join(KET_QUA, "diem_tho", f"LSTM_seed{seed}.npz"),
                        scores=scores, labels=labels)
    print(f"  -> F1={ket['F1']:.4f} F2={ket['F2']:.4f} AUROC={ket['AUROC']:.4f} "
          f"F2(T*F2)={ket['F2_tai_T_F2']:.4f} ({ket['giay']:.0f}s)\n", flush=True)
    return ket


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SEEDS = tuple(int(a) for a in sys.argv[1:])
    torch.set_num_threads(os.cpu_count() or 4)
    print(f"Thiết bị: {DEV} | torch {torch.__version__} | seeds={SEEDS}", flush=True)

    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
        batch_size=BATCH, seed=523)
    # Lặp lại ĐÚNG thứ tự bốc mẫu của pilot_check.py để trùng tập con
    rng = np.random.default_rng(0)
    train_sub = Subset(train_loader.dataset,
                       rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset,
                     rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())

    G = nap_tu_notebook("class CharCE", "class LSTMAE")
    duong_dan = os.path.join(KET_QUA, "lstm_rut_gon.json")
    ket_qua = json.load(open(duong_dan, encoding="utf-8")) if os.path.exists(duong_dan) else []
    da_co = {r["seed"] for r in ket_qua}
    for seed in SEEDS:
        if seed in da_co:
            print(f"Bỏ qua seed {seed} (đã có).", flush=True)
            continue
        ket_qua.append(chay_mot_seed(seed, train_sub, val_sub, info["vocab_size"], G))
        json.dump(ket_qua, open(duong_dan, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("DONE", flush=True)
