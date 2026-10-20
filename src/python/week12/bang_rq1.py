"""Bảng RQ1 trên cả Validation và Test, kèm kiểm định ghép cặp — SV2, Tuần 12.

Dùng cho mọi lượt chạy có five_seed_results.csv theo định dạng notebook (mặc định: lượt GK_02 của SV1, trần
30 epoch cho cả ba mô hình học sâu, đúng quy trình chốt). Mô tả đề tài yêu cầu báo chỉ số trên cả hai tập.

Kiểm định: paired t-test theo split (5 cặp) cho MSLG-CAE với từng baseline, kèm số split MSLG-CAE cao hơn.
Quy ước gọi kết quả (quy trình chốt): p < 0,05 mới gọi là "hơn"/"kém", còn lại là "hoà".

Cách chạy (từ thư mục gốc repo):
    python src/python/week12/bang_rq1.py [thư mục lượt chạy]
Ghi ra: src/python/week12/ket_qua/bang_rq1.json
"""

import json
import os
import sys

import pandas as pd
from scipy.stats import ttest_rel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MAC_DINH = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_02")
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
DE_XUAT = "MSLG-CAE"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    goc = sys.argv[1] if len(sys.argv) > 1 else MAC_DINH
    df = pd.read_csv(os.path.join(goc, "five_seed_results.csv"))
    ket = {"nguon": os.path.relpath(goc, ROOT).replace("\\", "/"), "bang": {}, "kiem_dinh_test": {}}
    for tap in ("Validation", "Test"):
        x = df[df["Tập"] == tap]
        ket["bang"][tap] = {m: {c: {"mean": float(g[c].mean()), "std": float(g[c].std(ddof=1))} for c in CHI_SO}
                            for m, g in x.groupby("Model")}
    t = df[df["Tập"] == "Test"]
    for c in ("Recall", "F1", "AUROC"):
        bang = t.pivot(index="Split", columns="Model", values=c)
        ket["kiem_dinh_test"][c] = {}
        for m in bang.columns.drop(DE_XUAT):
            d = bang[DE_XUAT] - bang[m]
            p = float(ttest_rel(bang[DE_XUAT], bang[m]).pvalue)
            ket["kiem_dinh_test"][c][m] = {"chenh": float(d.mean()), "so_split_mslg_cao_hon": int((d > 0).sum()),
                                           "n": int(len(d)), "p_ttest": p,
                                           "ket_luan": ("hơn" if d.mean() > 0 else "kém") if p < 0.05 else "hoà"}
    with open(os.path.join(HERE, "ket_qua", "bang_rq1.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    print(f"Nguồn: {ket['nguon']}")
    for tap in ("Validation", "Test"):
        print(f"== {tap} (mean ± std, {df['Split'].nunique()} split)")
        for m, k in sorted(ket["bang"][tap].items(), key=lambda kv: -kv[1]["Recall"]["mean"]):
            print(f"  {m:17s} " + " | ".join(f"{c} {k[c]['mean']:.4f}±{k[c]['std']:.4f}" for c in ("Precision", "Recall", "F1", "AUROC", "FPR")))
    for c, k in ket["kiem_dinh_test"].items():
        print(f"== {DE_XUAT} so với baseline, {c} trên Test")
        for m, v in k.items():
            print(f"  {m:17s} {v['chenh']:+.4f} ({v['so_split_mslg_cao_hon']}/{v['n']}) p = {v['p_ttest']:.3f} -> {v['ket_luan']}")
