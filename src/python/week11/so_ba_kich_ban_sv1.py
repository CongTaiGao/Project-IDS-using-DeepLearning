"""So ba kịch bản SV1 chạy ở Tuần 10, tính lại từ điểm thô — SV2, Tuần 11.

SV1 đẩy điểm thô của ba kịch bản vào docs/logs/week10/results/sv1_results/:
  case01  lượt 9/10: có fine-tune, chọn checkpoint theo Val CE, trần 30 epoch, OCSVM 32.000 mẫu,
          T* = F1 lớn nhất với FPR <= 0,10
  case02  bỏ fine-tune, chọn checkpoint theo Val AUROC (patience 8), trần 30 epoch, bộ ký tự chỉ lấy
          từ Train, OCSVM học toàn bộ, T* với FPR <= 0,122
  case03  như case02 nhưng Train giảm từ 70% xuống 25%

Ba kịch bản được SV1 báo cáo ở hai mức FPR khác nhau nên không so thẳng được. Script này chấm lại
CẢ BA ở CÙNG một mức (mặc định cả 0,10 lẫn 0,122) bằng đúng hàm eval_t của notebook, rồi kiểm định
ghép cặp MSLG-CAE với từng baseline.

Cách chạy (từ thư mục gốc repo):  python src/python/week11/so_ba_kich_ban_sv1.py
Ghi ra: src/python/week11/ket_qua/so_ba_kich_ban_sv1.json
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: F401
                             fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NGUON = os.path.join(ROOT, "docs", "logs", "week10", "results", "sv1_results")
KET_QUA = os.path.join(HERE, "ket_qua")
os.makedirs(KET_QUA, exist_ok=True)

KICH_BAN = {"case01": "sv1_case01_results", "case02": "sv1_case02_results", "case03": "sv1_case03_results"}
MO_TA = {"case01": "có fine-tune, chọn theo Val CE, Train 70%",
         "case02": "bỏ fine-tune, chọn theo Val AUROC, Train 70%",
         "case03": "bỏ fine-tune, chọn theo Val AUROC, Train 25%"}
BASELINE = ["LSTM-AE", "Isolation_Forest", "One-Class_SVM", "LOF", "CNN-AE"]
MUC_FPR = (0.10, 0.122)


def lay_eval_t():
    with open(os.path.join(ROOT, "src", "notebook.ipynb"), encoding="utf-8") as f:
        nb = json.load(f)
    ma = next("".join(c["source"]) for c in nb["cells"]
              if c["cell_type"] == "code" and "def eval_t(" in "".join(c["source"]))
    g = dict(globals())
    exec(ma, g)
    return g["eval_t"]


def cham(thu_muc, eval_t, fpr):
    rows = []
    for p in sorted(glob.glob(os.path.join(thu_muc, "raw_scores_split*_*.npz"))):
        ten = os.path.basename(p)[len("raw_scores_split"):-4]
        s, mo = int(ten[0]), ten[2:]
        z = np.load(p)
        _, r = eval_t(z["y_val"], z["s_val"], z["y_test"], z["s_test"], beta=1.0, max_fpr=fpr)
        rows.append({"Model": mo, "Split": s, **{c: float(r[1][c]) for c in ("Recall", "Precision", "F1", "AUROC", "FPR")},
                     "n_train_benign": None, "n_test": int(len(z["y_test"]))})
    return pd.DataFrame(rows)


def so_voi_baseline(df):
    pv = df.pivot(index="Split", columns="Model", values="Recall")
    au = df.pivot(index="Split", columns="Model", values="AUROC")
    ket = {}
    for b in BASELINE:
        if b not in pv:
            continue
        d, e = pv["MSLG-CAE"] - pv[b], au["MSLG-CAE"] - au[b]
        ket[b] = {"delta_recall": float(d.mean()), "so_split_thang": int((d > 0).sum()), "n": int(len(d)),
                  "p_recall": float(ttest_rel(pv["MSLG-CAE"], pv[b]).pvalue),
                  "delta_auroc": float(e.mean()), "p_auroc": float(ttest_rel(au["MSLG-CAE"], au[b]).pvalue)}
    return ket


if __name__ == "__main__":
    eval_t = lay_eval_t()
    ket = {"mo_ta": MO_TA, "muc_fpr": list(MUC_FPR), "kich_ban": {}}
    for kb, thu_muc in KICH_BAN.items():
        ket["kich_ban"][kb] = {}
        for fpr in MUC_FPR:
            df = cham(os.path.join(NGUON, thu_muc), eval_t, fpr)
            tb = df.groupby("Model")[["Recall", "Precision", "F1", "AUROC", "FPR"]].mean()
            ket["kich_ban"][kb][f"fpr<={fpr}"] = {
                "trung_binh": {m: {c: float(v) for c, v in r.items()} for m, r in tb.iterrows()},
                "mslg_so_voi": so_voi_baseline(df)}
    with open(os.path.join(KET_QUA, "so_ba_kich_ban_sv1.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    for fpr in MUC_FPR:
        print(f"\n===== T* = F1 lớn nhất với FPR <= {fpr} — Recall trên Test (mean 5 split) =====")
        print(f"{'':18s}" + "".join(f"{kb + ' (' + MO_TA[kb].split(',')[0] + ')':>30s}" for kb in KICH_BAN))
        for m in ["MSLG-CAE"] + BASELINE:
            print(f"{m:18s}" + "".join(f"{ket['kich_ban'][kb][f'fpr<={fpr}']['trung_binh'].get(m, {}).get('Recall', float('nan')):30.4f}" for kb in KICH_BAN))
        print("MSLG-CAE trừ baseline (ΔRecall, số split thắng, p):")
        for b in BASELINE:
            dong = f"  {b:16s}"
            for kb in KICH_BAN:
                k = ket["kich_ban"][kb][f"fpr<={fpr}"]["mslg_so_voi"].get(b)
                dong += f"{'%+.4f (%d/%d) p=%.4f' % (k['delta_recall'], k['so_split_thang'], k['n'], k['p_recall']):>30s}" if k else f"{'—':>30s}"
            print(dong)
