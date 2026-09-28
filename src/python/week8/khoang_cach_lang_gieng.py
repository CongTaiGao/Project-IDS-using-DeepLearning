"""Dữ liệu có bao nhiêu request gần trùng nhau? — SV2, Tuần 8.

Xuất phát từ một quan sát của SV1: LOF cho kết quả tốt nhất ở `n_neighbors = 1`, và thử
k = 2..35 đều kém hơn. Với LOF, k = 1 tốt nhất thường có nghĩa là mỗi mẫu cần đánh giá
có **một hàng xóm cực gần** trong tập Train — tức dữ liệu có nhiều mẫu gần trùng.

Điều này quan trọng với phần "hạn chế" của báo cáo: nếu phần lớn mẫu Test có bản gần
giống trong Train thì bài toán dễ hơn vẻ ngoài, và AUROC ~0,98 của mọi mô hình cần được
đọc trong bối cảnh đó.

Cách đo: lấy đặc trưng cơ bản (tần suất ký tự + tỉ lệ độ dài + cờ mẫu), tính khoảng cách
Euclid tới láng giềng gần nhất **trong tập Train (chỉ Benign)** cho từng mẫu Validation,
rồi tách theo nhãn Benign/Attack.

    python src/python/week8/khoang_cach_lang_gieng.py

Ghi ra: ket_qua/khoang_cach_lang_gieng.json
"""

import json
import os
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in ("week3", "week7"):
    sys.path.insert(0, os.path.join(ROOT, "src", "python", p))

from dataloader import create_dataloaders
from doi_chieu_cong_bang import nap_tu_notebook

TRAIN_N, VAL_N = 20_000, 20_000
KET_QUA = os.path.join(HERE, "ket_qua")


def thong_ke(d):
    return {"trung_binh": float(np.mean(d)), "trung_vi": float(np.median(d)),
            "ty_le_duoi_1e-6": float(np.mean(d < 1e-6)),
            "ty_le_duoi_0_01": float(np.mean(d < 0.01)),
            "phan_vi_10": float(np.percentile(d, 10)),
            "phan_vi_90": float(np.percentile(d, 90))}


if __name__ == "__main__":
    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
        batch_size=128, seed=523)
    vocab = json.load(open(os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
                           encoding="utf-8"))
    G = nap_tu_notebook("def extract_features")
    rng = np.random.default_rng(0)
    train_sub = Subset(train_loader.dataset,
                       rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset,
                     rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())
    lay = lambda sub: G["extract_features"](DataLoader(sub, batch_size=128, shuffle=False), vocab)
    x_tr, p_tr, _ = lay(train_sub)
    x_va, p_va, y_va = lay(val_sub)
    X_train = np.column_stack((x_tr, p_tr))
    X_val = np.column_stack((x_va, p_va))
    giu = X_train.std(0) > 0
    X_train, X_val = X_train[:, giu], X_val[:, giu]

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean", n_jobs=2).fit(X_train)
    d, _ = nn.kneighbors(X_val)
    d = d.ravel()

    ket = {"thiet_lap": {"train_n": TRAIN_N, "val_n": VAL_N, "so_chieu": int(X_train.shape[1]),
                         "ghi_chu": "đặc trưng cơ bản, khoảng cách Euclid, Train chỉ gồm Benign"},
           "tat_ca": thong_ke(d), "benign": thong_ke(d[y_va == 0]), "attack": thong_ke(d[y_va == 1])}
    os.makedirs(KET_QUA, exist_ok=True)
    json.dump(ket, open(os.path.join(KET_QUA, "khoang_cach_lang_gieng.json"), "w",
                        encoding="utf-8"), indent=1, ensure_ascii=False)

    print(f"Khoảng cách tới láng giềng gần nhất trong Train ({X_train.shape[1]} chiều):")
    for ten in ("benign", "attack", "tat_ca"):
        r = ket[ten]
        print(f"  {ten:8s} trung vị {r['trung_vi']:.5f} | trung bình {r['trung_binh']:.5f} | "
              f"trùng khít (<1e-6): {r['ty_le_duoi_1e-6']:.1%} | rất gần (<0,01): {r['ty_le_duoi_0_01']:.1%}")
    print("DONE")
