"""Recall trên Test ở nhiều mức báo động giả (FPR 1%, 5%, 10%) — SV2, Tuần 12.

Lý do: quy trình chốt báo cáo ở FPR <= 10%, mức này cao nếu triển khai thật (khoảng 1.276 báo động giả trên 12.764
request benign mỗi tập). Script tính thêm hai mức chặt hơn từ điểm thô, cùng cách làm: ngưỡng chọn trên Validation
sao cho FPR trên benign Validation không vượt mức, rồi áp nguyên cho Test.

Cách chạy (từ thư mục gốc repo):
    python src/python/week12/recall_nhieu_muc_fpr.py [thư mục lượt chạy]
Ghi ra: src/python/week12/ket_qua/recall_nhieu_muc_fpr_<tên lượt>.json
"""

import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MAC_DINH = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_02")
MUC = (0.01, 0.05, 0.10)


def recall_tai_fpr(y_val, s_val, y_test, s_test, fpr):
    neg = np.sort(s_val[y_val == 0])
    t = np.nextafter(neg[len(neg) - int(np.floor(len(neg) * fpr)) - 1], np.inf)
    return float((s_test[y_test == 1] >= t).mean()), float((s_test[y_test == 0] >= t).mean())


def tinh(tep):
    z = np.load(tep)
    return [recall_tai_fpr(z["y_val"], z["s_val"], z["y_test"], z["s_test"], f) for f in MUC]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    goc = sys.argv[1] if len(sys.argv) > 1 else MAC_DINH
    ket = {"nguon": os.path.relpath(goc, ROOT).replace("\\", "/"), "muc_fpr": MUC, "rq1": {}, "ablation": {}}
    for nhom, mau in (("rq1", "raw_scores_split[0-9]_*.npz"), ("ablation", "raw_scores_ablation_split[0-9]_*.npz")):
        tep = sorted(glob.glob(os.path.join(goc, mau)))
        ten = {p: re.fullmatch(r"raw_scores_(?:ablation_)?split\d+_(.+)\.npz", os.path.basename(p)).group(1) for p in tep}
        for m in sorted(set(ten.values())):
            a = np.array([tinh(p) for p in tep if ten[p] == m])
            ket[nhom][m] = {"so_split": len(a), **{f"fpr_{int(f * 100)}": {"recall": float(a[:, i, 0].mean()),
                                                                          "recall_std": float(a[:, i, 0].std(ddof=1)) if len(a) > 1 else 0.0,
                                                                          "fpr_test": float(a[:, i, 1].mean())}
                                                     for i, f in enumerate(MUC)}}
    ten_luot = os.path.basename(os.path.normpath(goc))
    with open(os.path.join(HERE, "ket_qua", f"recall_nhieu_muc_fpr_{ten_luot}.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
    print(f"Nguồn: {ket['nguon']} — Recall Test (FPR Test thực tế trong ngoặc)")
    for nhom in ("rq1", "ablation"):
        print(f"== {nhom}")
        for m, k in sorted(ket[nhom].items(), key=lambda kv: -kv[1]["fpr_1"]["recall"]):
            print(f"  {m:28s} " + " | ".join(f"@{int(f * 100):2d}% {k[f'fpr_{int(f * 100)}']['recall']:.4f} ({k[f'fpr_{int(f * 100)}']['fpr_test']:.3f})"
                                             for f in MUC) + f" | {k['so_split']} split")
