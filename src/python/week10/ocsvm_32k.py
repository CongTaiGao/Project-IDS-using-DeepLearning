"""One-Class SVM: huấn luyện trên toàn bộ Train benign  so với  32.000 mẫu ngẫu nhiên — SV2, Tuần 10.

Bối cảnh: commit eb56f3e của SV1 cho OCSVM chỉ học trên 32.000 / 59.563 mẫu để giảm thời gian
fit. Câu hỏi: baseline mất bao nhiêu chất lượng vì việc đó? (Nếu mất đáng kể thì khoảng cách
MSLG-CAE – OCSVM trong bảng RQ1 bị thổi phồng.)

Dùng đúng code của notebook (`make_loaders`, `extract_features`, `make_features`, `eval_t`,
cùng cách lấy mẫu `default_rng(seed + 7).permutation(...)[:32000]`), chạy trên CPU.

Script còn làm phép ĐỐI CHIẾU HAI MÁY: nhánh 32.000 mẫu ở đây chính là cấu hình SV1 đã chạy
trên máy SV1, nên số đo trên máy này phải trùng với dòng One-Class SVM trong
ket_qua/srbh_five_seed.csv (trích từ notebook của SV1).

Cách chạy (từ thư mục gốc repo):
    python src/python/week10/ocsvm_32k.py                 # cả 5 split, hai nhánh (~1,5 giờ trên laptop)
    python src/python/week10/ocsvm_32k.py 5 --chi-32k     # một split, chỉ nhánh 32.000 (~5 phút)
    python src/python/week10/ocsvm_32k.py --tong-ket      # chỉ in tổng kết từ CSV đã có

Ghi ra: ket_qua/ocsvm_32k.csv (gộp với dòng đã có), ket_qua/ocsvm_32k.json
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch  # noqa: F401  (code notebook dùng)
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA, TruncatedSVD  # noqa: F401
from sklearn.feature_extraction.text import CountVectorizer  # noqa: F401
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: F401
                             fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split  # noqa: F401
from sklearn.preprocessing import QuantileTransformer  # noqa: F401
from sklearn.svm import OneClassSVM
from torch.utils.data import DataLoader, Dataset  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
CSV = os.path.join(KET_QUA, "ocsvm_32k.csv")
SEEDS = (986923, 553058, 217872, 778667, 175094)
CHI_SO = ["AUROC", "AUPRC", "Recall", "Precision", "F1", "FPR"]


def nap_code_notebook():
    with open(os.path.join(ROOT, "src", "notebook.ipynb"), encoding="utf-8") as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    cell = lambda dau: next(c for c in cells if dau in c)
    g = dict(globals())
    exec(cell("class CharDataset(Dataset):").split("processed_dir =")[0], g)      # bỏ phần chạy ở cuối cell
    exec(cell("def extract_features("), g)
    exec(cell("def make_features(").split(chr(10) + "features = make_features(")[0], g)
    exec(cell("def eval_t("), g)
    return g


def chay(splits, chi_32k):
    g = nap_code_notebook()
    proc = os.path.join(ROOT, "datasets", "processed")
    with open(os.path.join(proc, "char_to_index.json"), encoding="utf-8") as f:
        g["vocab"] = json.load(f)
    rows = []
    for s in splits:
        sid = SEEDS[s - 1]
        tr, va, te, info = g["make_loaders"](os.path.join(proc, "char_level_dataset.npz"),
                                              os.path.join(proc, "char_to_index.json"), batch=256, seed=sid)
        g["data_info"] = info
        feat = g["make_features"]((tr, va, te), sid)
        x_tr, x_va, x_te = feat["svm"]
        _, y_va, y_te = feat["y"]
        ids = np.random.default_rng(sid + 7).permutation(len(x_tr))[:32000]
        nhanh = [("32.000", x_tr[ids])] if chi_32k else [("Toàn bộ", x_tr), ("32.000", x_tr[ids])]
        for ten, x in nhanh:
            m = OneClassSVM(kernel="rbf", gamma=1.5, nu=0.005, cache_size=2048)
            t0 = time.perf_counter()
            m.fit(x)
            t_fit = time.perf_counter() - t0
            _, r = g["eval_t"](y_va, -m.decision_function(x_va), y_te, -m.decision_function(x_te),
                               beta=1.0, max_fpr=0.10)
            rows.append({"Split": s, "Train": ten, "n_train": len(x), "Fit (s)": round(t_fit, 1),
                         **{c: float(r[1][c]) for c in CHI_SO}})
            print(rows[-1], flush=True)
    moi = pd.DataFrame(rows)
    if os.path.exists(CSV):
        cu = pd.read_csv(CSV)
        cu = cu[~cu.set_index(["Split", "Train"]).index.isin(moi.set_index(["Split", "Train"]).index)]
        moi = pd.concat([cu, moi]).sort_values(["Split", "Train"], ascending=[True, False])
    moi.to_csv(CSV, index=False)
    return pd.DataFrame(rows)


def tong_ket():
    d = pd.read_csv(CSV)
    ket = {"so_split": int(d["Split"].nunique()), "so_sanh": {}, "doi_chieu_hai_may": {}}
    print(f"\n== OCSVM: 32.000 mẫu so với toàn bộ ({ket['so_split']} split, ghép cặp) ==")
    for c in ["Recall", "AUROC", "F1", "FPR", "Fit (s)"]:
        p = d.pivot(index="Split", columns="Train", values=c).dropna()
        x = p["32.000"] - p["Toàn bộ"]
        ket["so_sanh"][c] = {"toan_bo": float(p["Toàn bộ"].mean()), "n32k": float(p["32.000"].mean()),
                             "delta": float(x.mean()), "so_split_giam": int((x < 0).sum()), "n": int(len(x)),
                             "p_ttest": float(ttest_rel(p["32.000"], p["Toàn bộ"]).pvalue)}
        k = ket["so_sanh"][c]
        print(f"  {c:8s} toàn bộ {k['toan_bo']:9.4f} | 32.000 {k['n32k']:9.4f} | chênh {k['delta']:+9.4f} "
              f"(giảm {k['so_split_giam']}/{k['n']}) p={k['p_ttest']:.2g}")
    sv1_csv = os.path.join(KET_QUA, "srbh_five_seed.csv")
    if os.path.exists(sv1_csv):
        sv1 = pd.read_csv(sv1_csv)
        sv1 = sv1[(sv1["Model"] == "One-Class SVM") & (sv1["Tập"] == "Test")].set_index("Split")
        may_nay = d[d["Train"] == "32.000"].set_index("Split")
        print("\n== ĐỐI CHIẾU HAI MÁY: laptop này (CPU)  vs  notebook SV1 — OCSVM 32.000 mẫu ==")
        for c in ("AUROC", "AUPRC", "Recall", "Precision", "FPR"):
            lech = (may_nay[c] - sv1[c]).abs().dropna()
            ket["doi_chieu_hai_may"][c] = {"lech_toi_da": float(lech.max()), "so_split": int(len(lech))}
            print(f"  {c:9s} lệch tối đa {lech.max():.2e} qua {len(lech)} split")
    with open(os.path.join(KET_QUA, "ocsvm_32k.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
    return ket


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--tong-ket" not in args:
        chay([int(a) for a in args if a.isdigit()] or [1, 2, 3, 4, 5], "--chi-32k" in args)
    tong_ket()
