"""Vì sao Isolation Forest có Precision/FPR dao động rất mạnh giữa các split? (SV2, Tuần 7)

Quan sát từ bảng 5 split của SV1 (tập Test):
    F2   = 0,96522 ± 0,00085   -> gần như không đổi
    FPR  = 0,31514 ± 0,18240   -> split 1 và 5 lên tới ~0,51, ba split còn lại ~0,18
    T*   = 0,0235 ± 0,0344     -> hai split có ngưỡng ÂM, ba split dương

Giả thuyết: đường F2 theo ngưỡng của IF rất PHẲNG quanh cực đại, nên `argmax F2` trên
Validation có thể nhảy rất xa mà F2 gần như không đổi — kéo theo FPR nhảy theo.

Thí nghiệm ở đây (quy mô rút gọn, chạy được trên CPU):
    - đặc trưng: dùng lại `extract_features` của SV1 (tần suất ký tự + tỉ lệ độ dài +
      cờ mẫu tấn công). BỎ phần n-gram + PCA + QuantileTransformer vì quá nặng cho CPU,
      nên con số tuyệt đối sẽ thấp hơn bản đầy đủ — mục tiêu là đo ĐỘ PHẲNG, không phải
      tái lập điểm số.
    - cùng tập con 15.000 mẫu của PILOT CHECK Tuần 6 -> so trực tiếp được với MSLG-CAE
      qua điểm thô đã lưu.

Đo "vùng phẳng": tập các ngưỡng cho F2 >= F2_max - 0,001 (tức là gần như không phân biệt
được với cực đại), rồi xem FPR trải rộng bao nhiêu trong vùng đó.

    python src/python/week7/if_on_dinh.py

Ghi ra: ket_qua/if_on_dinh.json
"""

import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import fbeta_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week3"))
sys.path.insert(0, HERE)

from dataloader import create_dataloaders
from doi_chieu_cong_bang import nap_tu_notebook

TRAIN_N, VAL_N, BATCH = 15_000, 15_000, 128
SEEDS = (7, 42, 99, 523, 2024)
KET_QUA = os.path.join(HERE, "ket_qua")
DIEM_MSLG = os.path.join(ROOT, "src", "python", "week6", "ket_qua", "diem_tho")


def vung_phang(labels, scores, dung_sai=0.001):
    """Trả về F2 cực đại, ngưỡng tại cực đại, và độ trải của FPR trong vùng F2 gần cực đại."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    p_, r_ = precision[:-1], recall[:-1]
    mau = 4 * p_ + r_
    f2 = np.divide(5 * p_ * r_, mau, out=np.zeros_like(mau), where=mau > 0)
    dinh = int(np.argmax(f2))
    gan_dinh = np.flatnonzero(f2 >= f2[dinh] - dung_sai)
    am = labels == 0
    fpr = lambda t: float(((scores >= t) & am).sum() / am.sum())
    fpr_min, fpr_max = fpr(thresholds[gan_dinh[-1]]), fpr(thresholds[gan_dinh[0]])
    return {"F2_max": float(f2[dinh]), "T_sao": float(thresholds[dinh]),
            "FPR_tai_dinh": fpr(thresholds[dinh]),
            "so_nguong_gan_dinh": int(len(gan_dinh)),
            "ty_le_nguong_gan_dinh": float(len(gan_dinh) / len(thresholds)),
            "FPR_thap_nhat_trong_vung": fpr_min, "FPR_cao_nhat_trong_vung": fpr_max,
            "do_trai_FPR": fpr_max - fpr_min,
            "T_thap_nhat_trong_vung": float(thresholds[gan_dinh[0]]),
            "T_cao_nhat_trong_vung": float(thresholds[gan_dinh[-1]])}


if __name__ == "__main__":
    print(f"torch {torch.__version__}", flush=True)
    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
        batch_size=BATCH, seed=523)
    rng = np.random.default_rng(0)   # trùng thứ tự bốc mẫu của pilot_check.py
    train_sub = Subset(train_loader.dataset,
                       rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset,
                     rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())

    vocab = json.load(open(os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
                           encoding="utf-8"))
    G = nap_tu_notebook("def extract_features")
    lay = lambda sub: G["extract_features"](DataLoader(sub, batch_size=BATCH, shuffle=False), vocab)
    x_train, p_train, _ = lay(train_sub)
    x_val, p_val, y_val = lay(val_sub)
    X_train = np.column_stack((x_train, p_train))
    X_val = np.column_stack((x_val, p_val))
    giu = X_train.std(0) > 0
    X_train, X_val = X_train[:, giu], X_val[:, giu]
    print(f"Đặc trưng: {X_train.shape[1]} chiều | Train {X_train.shape[0]} | Val {X_val.shape[0]}",
          flush=True)

    ket_qua = {"thiet_lap": {"train_n": TRAIN_N, "val_n": VAL_N, "so_chieu": int(X_train.shape[1]),
                             "ghi_chu": "đặc trưng rút gọn: không n-gram/PCA/Quantile"},
               "isolation_forest": [], "mslg_cae_doi_chieu": []}
    for seed in SEEDS:
        bat_dau = time.perf_counter()
        model = IsolationForest(n_estimators=800, max_samples=1.0, max_features=0.5,
                                contamination="auto", random_state=seed, n_jobs=2).fit(X_train)
        scores = -model.decision_function(X_val)
        row = {"seed": seed, "AUROC": float(roc_auc_score(y_val, scores)),
               **vung_phang(y_val, scores), "giay": time.perf_counter() - bat_dau}
        ket_qua["isolation_forest"].append(row)
        print(f"  IF seed={seed}: F2={row['F2_max']:.5f} AUROC={row['AUROC']:.5f} "
              f"T*={row['T_sao']:+.5f} FPR={row['FPR_tai_dinh']:.3f} | vùng F2 trong 0,001: "
              f"FPR {row['FPR_thap_nhat_trong_vung']:.3f}-{row['FPR_cao_nhat_trong_vung']:.3f} "
              f"({row['giay']:.0f}s)", flush=True)

    # Đối chiếu: cùng tập Validation con, điểm của MSLG-CAE (Cấu hình 2) đã lưu ở Tuần 6
    for ten in sorted(os.listdir(DIEM_MSLG)):
        if not ten.startswith("C2_"):
            continue
        with np.load(os.path.join(DIEM_MSLG, ten)) as d:
            s, y = d["scores"], d["labels"]
        row = {"file": ten, "AUROC": float(roc_auc_score(y, s)), **vung_phang(y, s)}
        ket_qua["mslg_cae_doi_chieu"].append(row)
        print(f"  MSLG-CAE {ten}: F2={row['F2_max']:.5f} | vùng F2 trong 0,001: "
              f"FPR {row['FPR_thap_nhat_trong_vung']:.3f}-{row['FPR_cao_nhat_trong_vung']:.3f}",
              flush=True)

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump(ket_qua, open(os.path.join(KET_QUA, "if_on_dinh.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    tb = lambda ds, k: float(np.mean([d[k] for d in ds]))
    print("\nTrung bình độ trải FPR trong vùng F2 gần cực đại:")
    print(f"  Isolation Forest : {tb(ket_qua['isolation_forest'], 'do_trai_FPR'):.3f}")
    print(f"  MSLG-CAE (C2)    : {tb(ket_qua['mslg_cae_doi_chieu'], 'do_trai_FPR'):.3f}")
    print("DONE")
