"""Kiểm định ghép cặp cho các cặp cấu hình của thí nghiệm cắt bỏ (Bảng 4.9 báo cáo giữa kỳ) — SV2, Tuần 12.

Kế hoạch Tuần 11 (phần SV2) yêu cầu kết luận rõ hai giả thuyết:
  H1: Gate có thể làm Recall giảm dù Precision tăng (MS-CAE so với MSLG-CAE chỉ có Gate).
  H2: Loss kết hợp (L_con + L_sparse) bù lại trade-off ở H1 (MSLG-CAE so với MSLG-CAE + L_con + L_sparse).
Script tính chênh lệch trung bình, số split tăng và paired t-test (3 split) trên tập Test cho đúng năm cặp của Bảng 4.9.
Với n = 3, t-test có độ nhạy thấp: p >= 0,05 nghĩa là "chưa đủ bằng chứng", không phải "không có tác dụng".

Cách chạy (từ thư mục gốc repo):
    python src/python/week12/kiem_dinh_ablation.py [thư mục lượt chạy có ablation_results.csv]
Ghi ra: src/python/week12/ket_qua/kiem_dinh_ablation.json
"""

import json
import os
import sys

import pandas as pd
from scipy.stats import ttest_rel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MAC_DINH = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_01")
CAP = [("CNN-AE: thêm Gate và hai mất mát", "CNN-AE", "CNN-AE + Gate + L_con + L_sparse"),
       ("MS-CAE: thêm Gate (H1)", "MS-CAE", "MSLG-CAE"),
       ("Có Gate: thêm L_con và L_sparse (H2)", "MSLG-CAE", "MSLG-CAE + L_con + L_sparse"),
       ("Đầy đủ: thêm trọng số thích nghi", "MSLG-CAE + L_con + L_sparse", "MSLG_CAE + L_con + Adaptive"),
       ("Đầy đủ: tinh chỉnh và đổi điểm", "MSLG-CAE + L_con + L_sparse", "MSLG-CAE + fine-tune")]
CHI_SO = ["Precision", "Recall", "F1", "AUROC"]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    goc = sys.argv[1] if len(sys.argv) > 1 else MAC_DINH
    df = pd.read_csv(os.path.join(goc, "ablation_results.csv"))
    df = df[df["Tập"] == "Test"]
    ket = {"nguon": os.path.relpath(goc, ROOT).replace("\\", "/"), "cap": {}}
    for ten, truoc, sau in CAP:
        a = df[df["Cấu hình"] == truoc].set_index("Split").sort_index()
        b = df[df["Cấu hình"] == sau].set_index("Split").sort_index()
        assert list(a.index) == list(b.index) and len(a) >= 2, (truoc, sau)
        ket["cap"][ten] = {"truoc": truoc, "sau": sau, "n": int(len(a))}
        for c in CHI_SO:
            d = b[c] - a[c]
            ket["cap"][ten][c] = {"chenh": float(d.mean()), "so_split_tang": int((d > 0).sum()),
                                  "p_ttest": float(ttest_rel(b[c], a[c]).pvalue)}
    with open(os.path.join(HERE, "ket_qua", "kiem_dinh_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
    print(f"Nguồn: {ket['nguon']} (Test)")
    for ten, k in ket["cap"].items():
        print(f"  {ten:40s} " + " | ".join(f"{c} {k[c]['chenh']:+.4f} ({k[c]['so_split_tang']}/{k['n']}) p={k[c]['p_ttest']:.3f}"
                                            for c in CHI_SO))
