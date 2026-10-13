"""Bảng RQ1 kèm kiểm định, so lượt chạy mới với cũ, và Ablation kèm H1/H2 — SV2, Tuần 10.

Đầu vào (đều nằm trên git):
  - ket_qua/srbh_*.csv, ket_qua/csic_*.csv   <- trich_ket_qua_notebook.py
  - docs/logs/week8/results/sv1_results_test_F1_v0.2.1/raw_scores_split*.npz  (điểm thô lượt cũ)
  - docs/logs/week9/results/sv1_results_test_F2_v0.3.2/ablation_results.csv   (Ablation lượt cũ)
  - src/notebook.ipynb                        (lấy đúng hàm eval_t của SV1, không viết lại)

Tính năm thứ:
  1. Bảng RQ1 mean ± std và kiểm định ghép cặp MSLG-CAE với từng baseline (lượt chạy 9/10)
  2. Lượt mới so với lượt cũ, từng mô hình — lượt cũ được chấm lại bằng ĐÚNG chính sách ngưỡng
     mới (F1 lớn nhất với FPR <= 0,1) để chỉ còn khác biệt do huấn luyện
  3. Hai cách chốt ngưỡng (eval_t của SV1 và chot_nguong 'fpr<=0.10' của SV2) có cho cùng kết quả
  4. Ablation SR-BH: đóng góp từng thành phần + H1/H2, và đối chiếu AUROC với lượt cũ
  5. Ablation CSIC 2010: chỉ dùng AUROC (notebook đó còn chốt ngưỡng kiểu cũ)

Về phép kiểm định: dùng paired t-test theo split. Wilcoxon signed-rank với n = 5 có p hai phía
nhỏ nhất là 2/2^5 = 0,0625 nên không bao giờ đạt mức 0,05 — vẫn in ra để minh bạch.

Cách chạy (từ thư mục gốc repo):  python src/python/week10/rq1_va_ablation.py
Ghi ra: ket_qua/rq1_va_ablation.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: F401
                             fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week8"))
from chot_nguong import chot_nguong  # noqa: E402

DIEM_THO_CU = os.path.join(ROOT, "docs", "logs", "week8", "results", "sv1_results_test_F1_v0.2.1")
ABLATION_CU = os.path.join(ROOT, "docs", "logs", "week9", "results", "sv1_results_test_F2_v0.3.2",
                           "ablation_results.csv")
MO_HINH = ["MSLG-CAE", "LSTM-AE", "CNN-AE", "Isolation Forest", "One-Class SVM", "LOF"]
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
# (tên, cấu hình có thành phần, cấu hình không có)
THANH_PHAN = [
    ("Multi-Scale (mức nền)", "C1 Baseline", "CNN-AE"),
    ("Multi-Scale (mức đầy đủ)", "C3 + L_con", "CNN-AE + Gate + L_con"),
    ("Gate [H1]", "C2 + Gate", "C1 Baseline"),
    ("L_con [H2]", "C3 + L_con", "C2 + Gate"),
    ("Gate + L_con trên một tỉ lệ", "CNN-AE + Gate + L_con", "CNN-AE"),
    ("Adaptive", "C4 + Adaptive", "C3 + L_con"),
]


def lay_eval_t():
    """Lấy nguyên hàm eval_t từ notebook của SV1 để dùng đúng quy tắc chốt ngưỡng của bản chạy."""
    with open(os.path.join(ROOT, "src", "notebook.ipynb"), encoding="utf-8") as f:
        nb = json.load(f)
    ma = next("".join(c["source"]) for c in nb["cells"]
              if c["cell_type"] == "code" and "def eval_t(" in "".join(c["source"]))
    g = dict(globals())
    exec(ma, g)
    return g["eval_t"]


def ghep_cap(a, b):
    """So a với b theo từng split (hai Series cùng index). Hiệu = a - b."""
    a, b = a.sort_index(), b.sort_index()
    d = (a - b).to_numpy()
    kq = {"a": float(a.mean()), "b": float(b.mean()), "delta": float(d.mean()),
          "delta_std": float(d.std(ddof=1)), "n": int(len(d)), "so_split_tang": int((d > 0).sum())}
    if np.allclose(d, 0):
        kq.update(p_ttest=1.0, p_wilcoxon=1.0)
    else:
        kq["p_ttest"] = float(ttest_rel(a, b).pvalue)
        kq["p_wilcoxon"] = float(wilcoxon(a, b).pvalue) if len(d) >= 5 else None
    return kq


def bang_rq1(test):
    bang = {}
    for m in MO_HINH:
        x = test[test["Model"] == m]
        bang[m] = {c: {"mean": float(x[c].mean()), "std": float(x[c].std(ddof=1))}
                   for c in CHI_SO + ["Thời gian huấn luyện (s)"]}
        bang[m]["n_split"] = int(len(x))
    kd = {}
    for m in MO_HINH[1:]:
        kd[m] = {c: ghep_cap(test[test.Model == "MSLG-CAE"].set_index("Split")[c],
                             test[test.Model == m].set_index("Split")[c])
                 for c in ("Recall", "F1", "AUROC", "AUPRC")}
    return bang, kd


def cham_lai_luot_cu(eval_t):
    """Chấm lượt cũ bằng chính sách mới; đồng thời đối chiếu hai cách chốt ngưỡng."""
    rows, nguong = [], {}
    for m in MO_HINH:
        trung, lech_recall, lech_fpr = 0, [], []
        for s in range(1, 6):
            z = np.load(os.path.join(DIEM_THO_CU, f"raw_scores_split{s}_{m.replace(' ', '_')}.npz"))
            t_sv1, r = eval_t(z["y_val"], z["s_val"], z["y_test"], z["s_test"], beta=1.0, max_fpr=0.10)
            r = r[1]
            rows.append({"Model": m, "Split": s, **{c: r[c] for c in CHI_SO}})
            t_sv2 = chot_nguong(z["y_val"], z["s_val"], "fpr<=0.10")
            du_doan = z["s_test"] >= t_sv2
            recall_sv2 = du_doan[z["y_test"] == 1].mean()
            fpr_sv2 = du_doan[z["y_test"] == 0].mean()
            trung += int(np.isclose(t_sv1, t_sv2))
            lech_recall.append(abs(r["Recall"] - recall_sv2))
            lech_fpr.append(abs(r["FPR"] - fpr_sv2))
        nguong[m] = {"so_split_trung_nguong": trung, "lech_recall_toi_da": float(max(lech_recall)),
                     "lech_fpr_toi_da": float(max(lech_fpr))}
    return pd.DataFrame(rows), nguong


def phan_tich_ablation(ab, chi_so=("Precision", "Recall", "F1", "AUROC")):
    test = ab[ab["Tập"] == "Test"]
    bang = {c: {k: float(v) for k, v in test[test["Cấu hình"] == c][list(chi_so) + ["FPR"]].mean().items()}
            for c in test["Cấu hình"].unique()}
    tp = {}
    for ten, co, khong in THANH_PHAN:
        tp[ten] = {c: ghep_cap(test[test["Cấu hình"] == co].set_index("Split")[c],
                               test[test["Cấu hình"] == khong].set_index("Split")[c])
                   for c in chi_so}
    return bang, tp


if __name__ == "__main__":
    eval_t = lay_eval_t()
    moi = pd.read_csv(os.path.join(KET_QUA, "srbh_five_seed.csv"))
    moi = moi[moi["Tập"] == "Test"]
    assert len(moi) == 30, f"cần 6 mô hình x 5 split, có {len(moi)} dòng"

    bang, kiem_dinh = bang_rq1(moi)
    cu, nguong = cham_lai_luot_cu(eval_t)
    cu_moi = {m: {c: ghep_cap(moi[moi.Model == m].set_index("Split")[c], cu[cu.Model == m].set_index("Split")[c])
                  for c in ("AUROC", "Recall", "FPR")} for m in MO_HINH}

    ab = pd.read_csv(os.path.join(KET_QUA, "srbh_ablation.csv"))
    ab_bang, ab_tp = phan_tich_ablation(ab)
    ab_cu = pd.read_csv(ABLATION_CU)
    khoa = ["Cấu hình", "Split", "Tập"]
    gop = ab.merge(ab_cu, on=khoa, suffixes=("_moi", "_cu"))
    tai_hien = {"so_dong_so_duoc": int(len(gop)),
                "lech_AUROC_toi_da": float((gop["AUROC_moi"] - gop["AUROC_cu"]).abs().max()),
                "lech_AUPRC_toi_da": float((gop["AUPRC_moi"] - gop["AUPRC_cu"]).abs().max())}

    csic5 = pd.read_csv(os.path.join(KET_QUA, "csic_five_seed.csv"))
    csic5 = csic5[csic5["Tập"] == "Test"]
    csic_bang = {m: {c: float(csic5[csic5.Model == m][c].mean()) for c in ("AUROC", "AUPRC", "FPR", "Recall", "F1")}
                 for m in MO_HINH}
    csic_ab_bang, csic_ab_tp = phan_tich_ablation(pd.read_csv(os.path.join(KET_QUA, "csic_ablation.csv")),
                                                  chi_so=("AUROC",))

    with open(os.path.join(KET_QUA, "srbh_thong_tin.json"), encoding="utf-8") as f:
        thong_tin = json.load(f)
    dt = pd.DataFrame(thong_tin["do_tre"])
    do_tre = {m: {c: {"mean": float(dt[dt.Model == m][c].mean()), "std": float(dt[dt.Model == m][c].std(ddof=1)),
                      "min": float(dt[dt.Model == m][c].min()), "max": float(dt[dt.Model == m][c].max())}
                  for c in ("ms_request_b1", "ms_request_b256", "vram_b256_MB")}
              for m in ("MSLG-CAE", "CNN-AE", "LSTM-AE")} if len(dt) else {}

    ket = {"nguon_luot_moi": thong_tin["nguon"], "gpu": thong_tin["gpu"], "so_epoch": thong_tin["so_epoch"],
           "bang_rq1": bang, "kiem_dinh_rq1": kiem_dinh, "luot_moi_so_voi_cu": cu_moi,
           "doi_chieu_hai_cach_chot_nguong": nguong,
           "ablation_srbh": {"bang": ab_bang, "thanh_phan": ab_tp, "tai_hien_so_voi_luot_cu": tai_hien},
           "csic": {"bang_rq1_nguong_cu": csic_bang, "ablation_bang": csic_ab_bang, "ablation_thanh_phan": csic_ab_tp},
           "do_tre_rtx4060": do_tre}
    with open(os.path.join(KET_QUA, "rq1_va_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    sao = lambda p: "*" if p < 0.05 else " "
    print("== 1. BẢNG RQ1 (SR-BH, lượt 9/10, Test, mean ± std qua 5 split) ==")
    for m in MO_HINH:
        b = bang[m]
        print(f"  {m:17s} " + "  ".join(f"{c} {b[c]['mean']:.4f}±{b[c]['std']:.4f}" for c in ("Precision", "Recall", "F1", "AUROC", "FPR")))
    print("\n== MSLG-CAE so với từng baseline (ghép cặp theo split) ==")
    for m, k in kiem_dinh.items():
        print(f"  {m:17s} " + " | ".join(
            f"Δ{c} {k[c]['delta']:+.4f} ({k[c]['so_split_tang']}/5) t p={k[c]['p_ttest']:.4f}{sao(k[c]['p_ttest'])} W p={k[c]['p_wilcoxon']:.4f}"
            for c in ("Recall", "AUROC")))
    print("\n== 2. LƯỢT MỚI so với LƯỢT CŨ (cũ chấm lại bằng ngưỡng mới) ==")
    for m, k in cu_moi.items():
        print(f"  {m:17s} " + " | ".join(
            f"{c} {k[c]['b']:.4f} -> {k[c]['a']:.4f} ({k[c]['delta']:+.4f}, p={k[c]['p_ttest']:.3f}{sao(k[c]['p_ttest'])})"
            for c in ("AUROC", "Recall")))
    print("\n== 3. HAI CÁCH CHỐT NGƯỠNG (SV1 eval_t  vs  SV2 fpr<=0.10) trên điểm thô lượt cũ ==")
    for m, k in nguong.items():
        print(f"  {m:17s} trùng ngưỡng {k['so_split_trung_nguong']}/5 | lệch Recall tối đa {k['lech_recall_toi_da']:.5f} | lệch FPR tối đa {k['lech_fpr_toi_da']:.5f}")
    print(f"\n== 4. ABLATION SR-BH (3 split) — đối chiếu lượt cũ: {tai_hien} ==")
    for ten, k in ab_tp.items():
        print(f"  {ten:28s} " + " | ".join(
            f"Δ{c} {k[c]['delta']:+.4f} ({k[c]['so_split_tang']}/3) p={k[c]['p_ttest']:.3f}{sao(k[c]['p_ttest'])}"
            for c in ("Precision", "Recall", "AUROC")))
    print("\n== 5. ABLATION CSIC 2010 (3 split, chỉ AUROC) ==")
    for ten, k in csic_ab_tp.items():
        a = k["AUROC"]
        print(f"  {ten:28s} ΔAUROC {a['delta']:+.4f} ({a['so_split_tang']}/3) p={a['p_ttest']:.3f}{sao(a['p_ttest'])}")
    print("  RQ1 CSIC (ngưỡng kiểu cũ): " + " | ".join(f"{m} AUROC {v['AUROC']:.3f} FPR {v['FPR']:.2f}" for m, v in csic_bang.items()))
    if do_tre:
        print("\n== ĐỘ TRỄ trên RTX 4060 (module SV2 trong notebook) ==")
        for m, k in do_tre.items():
            print(f"  {m:9s} batch 1: {k['ms_request_b1']['mean']:.3f} ± {k['ms_request_b1']['std']:.3f} ms (min {k['ms_request_b1']['min']:.3f}, max {k['ms_request_b1']['max']:.3f})"
                  f" | batch 256: {k['ms_request_b256']['mean']:.4f} ms/mẫu | VRAM {k['vram_b256_MB']['mean']:.0f} MB")
