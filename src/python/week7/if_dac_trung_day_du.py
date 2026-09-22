"""Isolation Forest với pipeline đặc trưng ĐẦY ĐỦ, quy mô rút gọn (SV2, Tuần 7).

Bản `if_on_dinh.py` chỉ dùng đặc trưng cơ bản (tần suất ký tự + độ dài + cờ mẫu) và cho
AUROC ~0,82, kém xa 0,975 trong bảng 5 split của SV1. Script này thêm lại đúng các bước
còn thiếu trong `make_features` của SV1 để biết bước nào mới thực sự tạo ra sức mạnh:

    (1) cơ bản      : tần suất ký tự + tỉ lệ độ dài + 8 cờ mẫu tấn công
    (2) + n-gram    : CountVectorizer ký tự 2-3 gram, tối đa 1024 đặc trưng, chuẩn hoá theo độ dài
    (3) + PCA       : PCA (khử tương quan, bỏ thành phần phương sai ~0)
    (4) + Quantile  : QuantileTransformer đưa mọi chiều về phân phối đều

Mỗi mức chạy 5 seed trên cùng tập con 15.000 mẫu của PILOT CHECK Tuần 6.

Đồng thời đo ĐỘ PHẲNG của đường F2 theo ngưỡng (xem `if_on_dinh.py`) để kiểm tra giả
thuyết: FPR của IF dao động mạnh giữa các split vì `argmax F2` nằm trên vùng phẳng.

    python src/python/week7/if_dac_trung_day_du.py

Ghi ra: ket_qua/if_dac_trung_day_du.json
"""

import json
import os
import sys
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week3"))
sys.path.insert(0, HERE)

from dataloader import create_dataloaders
from doi_chieu_cong_bang import nap_tu_notebook
from if_on_dinh import vung_phang

TRAIN_N, VAL_N, BATCH = 15_000, 15_000, 128
SEEDS = (7, 42, 99, 523, 2024)
KET_QUA = os.path.join(HERE, "ket_qua")


def van_ban(sub):
    """Chuỗi ký tự giả cho CountVectorizer — cùng cách mã hoá như `make_features` của SV1."""
    X = sub.dataset.X[sub.dataset.indices][sub.indices]
    chars = np.asarray([chr(256 + i) for i in range(int(X.max()) + 1)])
    return ["".join(chars[row[row != 0]]) for row in X]


def dung_dac_trung(train_sub, val_sub, vocab, G):
    lay = lambda sub: G["extract_features"](DataLoader(sub, batch_size=BATCH, shuffle=False), vocab)
    (x_tr, p_tr, _), (x_va, p_va, y_va) = lay(train_sub), lay(val_sub)
    co_ban = [np.column_stack(pair) for pair in ((x_tr, p_tr), (x_va, p_va))]
    giu = co_ban[0].std(0) > 0
    co_ban = [x[:, giu] for x in co_ban]

    texts = [van_ban(train_sub), van_ban(val_sub)]
    vectorizer = CountVectorizer(analyzer="char", ngram_range=(2, 3), max_features=1024,
                                 lowercase=False, dtype=np.float32).fit(texts[0])
    ngrams = [vectorizer.transform(t).toarray()
              / np.maximum(np.array([len(s) - 1 for s in t], dtype=np.float32), 1)[:, None]
              for t in texts]
    co_ban_ngram = [np.column_stack(pair).astype(np.float64) for pair in zip(co_ban, ngrams)]

    pca = PCA(svd_solver="full").fit(co_ban_ngram[0])
    giu_pca = pca.explained_variance_ > 1e-12
    sau_pca = [pca.transform(x)[:, giu_pca] for x in co_ban_ngram]

    scaler = QuantileTransformer(n_quantiles=1000, output_distribution="uniform",
                                 subsample=None, random_state=523)
    sau_quantile = [scaler.fit_transform(sau_pca[0]), scaler.transform(sau_pca[1])]
    return {"1. cơ bản": co_ban, "2. + n-gram": co_ban_ngram,
            "3. + PCA": sau_pca, "4. + Quantile (bản của SV1)": sau_quantile}, y_va


if __name__ == "__main__":
    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
        batch_size=BATCH, seed=523)
    rng = np.random.default_rng(0)
    train_sub = Subset(train_loader.dataset,
                       rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset,
                     rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())
    vocab = json.load(open(os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
                           encoding="utf-8"))
    G = nap_tu_notebook("def extract_features")

    bat_dau = time.perf_counter()
    muc, y_val = dung_dac_trung(train_sub, val_sub, vocab, G)
    print(f"Dựng đặc trưng xong sau {time.perf_counter() - bat_dau:.0f}s", flush=True)

    ket_qua = {"thiet_lap": {"train_n": TRAIN_N, "val_n": VAL_N, "seeds": list(SEEDS),
                             "so_chieu": {k: int(v[0].shape[1]) for k, v in muc.items()}},
               "ket_qua": []}
    for ten, (X_tr, X_va) in muc.items():
        for seed in SEEDS:
            t0 = time.perf_counter()
            model = IsolationForest(n_estimators=800, max_samples=1.0, max_features=0.5,
                                    contamination="auto", random_state=seed, n_jobs=2).fit(X_tr)
            scores = -model.decision_function(X_va)
            row = {"muc_dac_trung": ten, "seed": seed, "so_chieu": int(X_tr.shape[1]),
                   "AUROC": float(roc_auc_score(y_val, scores)), **vung_phang(y_val, scores),
                   "giay": time.perf_counter() - t0}
            ket_qua["ket_qua"].append(row)
            print(f"  {ten:30s} seed={seed:<5d} AUROC={row['AUROC']:.5f} F2={row['F2_max']:.5f} "
                  f"T*={row['T_sao']:+.5f} FPR={row['FPR_tai_dinh']:.3f} "
                  f"| vùng phẳng FPR {row['FPR_thap_nhat_trong_vung']:.3f}-"
                  f"{row['FPR_cao_nhat_trong_vung']:.3f} ({row['giay']:.0f}s)", flush=True)

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump(ket_qua, open(os.path.join(KET_QUA, "if_dac_trung_day_du.json"), "w",
                            encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nTRUNG BÌNH THEO MỨC ĐẶC TRƯNG:")
    for ten in muc:
        rows = [r for r in ket_qua["ket_qua"] if r["muc_dac_trung"] == ten]
        auroc = [r["AUROC"] for r in rows]
        print(f"  {ten:30s} {rows[0]['so_chieu']:>5d} chiều | AUROC {np.mean(auroc):.5f} "
              f"± {np.std(auroc, ddof=1):.5f} | FPR tại đỉnh {np.mean([r['FPR_tai_dinh'] for r in rows]):.3f}"
              f" ± {np.std([r['FPR_tai_dinh'] for r in rows], ddof=1):.3f}")
    print("DONE")
