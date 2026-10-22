"""Biểu đồ mật độ anomaly score cho RQ3 trên lượt chạy chốt GK_02 (trần 30 epoch) — SV2, Tuần 12.

Làm lại phần KDE của tuần 11 (src/python/week11/kde_anomaly_score.py) trên lượt chạy dùng trong báo cáo
giữa kỳ, với ba thay đổi:
  1. Ngưỡng T* lấy đúng giá trị SV1 đã lưu trong five_seed_results.csv / ablation_results.csv (max F1 với
     FPR Val <= 10%), nên Recall trong hình khớp với Bảng 4.5 và 4.8 của báo cáo.
  2. Tính OVL, AUROC, Recall trên cả 5 split (baseline) và 3 split (ablation), báo trung bình ± độ lệch chuẩn;
     hình vẽ dùng split 1 làm minh hoạ.
  3. Điểm thô của Ablation đã có, nên so trực tiếp C1 (MS-CAE) -> C2 (+cổng) -> C3 (+L_con + L_sparse) và C4
     (+thích nghi): đúng ba cấu hình mục 3.7.2 của báo cáo dùng cho RQ3.

Chuẩn hoá điểm giữ như tuần 11: z = (s - trung vị benign Val) / IQR benign Val, rồi v = sign(z)·log(1+|z|).
Hai bước đơn điệu nên không đổi AUROC/Recall; OVL = tích phân min(f_thường, f_tấn công) trên thang v.

Cách chạy (từ thư mục gốc repo):
    python src/python/week12/kde_gk02.py
Ghi ra: src/python/week12/ket_qua/kde_gk02.json, docs/logs/week12/images/sv2_week12_kde_*.png
"""

import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week12", "images")
os.makedirs(KET_QUA, exist_ok=True)
os.makedirs(ANH, exist_ok=True)

# Lượt 30 epoch (baseline) và Ablation (giống hệt GK_01, đã có trong repo từ tuần 11)
BASE = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_02")  # bản SV1 đẩy lên main (commit 0de38ba)
ABL = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_01")

_spec = importlib.util.spec_from_file_location("kde_w11", os.path.join(ROOT, "src", "python", "week11", "kde_anomaly_score.py"))
w11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w11)

MO_HINH = ["MSLG-CAE", "LSTM-AE", "Isolation Forest", "One-Class SVM", "LOF", "CNN-AE"]
ABL_MA = {  # tên file -> (mã, tên trong ablation_results.csv)
    "ab_C1_Baseline": ("C1 · MS-CAE", "MS-CAE"),
    "ab_C2_Gate": ("C2 · + cổng", "MSLG-CAE"),
    "ab_C3_L_con": ("C3 · + L_con + L_sparse", "MSLG-CAE + L_con + L_sparse"),
    "ab_C4_Adaptive": ("C4 · + thích nghi", "MSLG_CAE + L_con + Adaptive"),
}
MAU_THUONG, MAU_TAN_CONG = w11.MAU_BENIGN, w11.MAU_ATTACK


def phan_tich(npz, t_star):
    """Trả về chỉ số và đường mật độ trên Test cho một bộ điểm thô và ngưỡng T*."""
    z = np.load(npz)
    sv, yv, st, yt = z["s_val"].astype(float), z["y_val"], z["s_test"].astype(float), z["y_test"]
    ben = sv[yv == 0]
    tam, rong = np.median(ben), max(np.subtract(*np.percentile(ben, [75, 25])), 1e-12)
    vt, t = w11.log_dau((st - tam) / rong), w11.log_dau((t_star - tam) / rong)
    luoi = np.linspace(vt.min(), vt.max(), 800)
    fb, fa = w11.mat_do(vt[yt == 0], luoi), w11.mat_do(vt[yt == 1], luoi)
    chi_so = {"auroc": float(roc_auc_score(yt, st)),
              "ovl": float(np.trapezoid(np.minimum(fb, fa), luoi)),
              "recall": float((st[yt == 1] >= t_star).mean()),
              "fpr": float((st[yt == 0] >= t_star).mean())}
    return chi_so, (luoi, fb, fa, t)


def tong_hop(ds):
    return {k: {"mean": float(np.mean([d[k] for d in ds])), "sd": float(np.std([d[k] for d in ds], ddof=1))}
            for k in ds[0]}


def ve(ax, duong, tieu_de, nhan=False):
    luoi, fb, fa, t = duong
    ax.fill_between(luoi, fb, color=MAU_THUONG, alpha=.35, lw=0, label="Mẫu thường")
    ax.fill_between(luoi, fa, color=MAU_TAN_CONG, alpha=.35, lw=0, label="Mẫu tấn công")
    ax.axvline(t, color="#333", lw=1, ls="--", label="Ngưỡng T*")
    ax.set_title(tieu_de, fontsize=9.5)
    ax.set_yticks([]); ax.grid(alpha=.25)
    ax.set_xlabel("Điểm bất thường (chuẩn hoá, thang log có dấu)", fontsize=8)
    if nhan:
        ax.legend(fontsize=8, loc="upper right")


def so_vn(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


if __name__ == "__main__":
    ket = {"nguon_baseline": os.path.relpath(BASE, ROOT).replace("\\", "/"),
           "nguon_ablation": os.path.relpath(ABL, ROOT).replace("\\", "/"), "baseline": {}, "ablation": {}}

    # ---- Phần 1: sáu mô hình, 5 split
    fs = pd.read_csv(os.path.join(BASE, "five_seed_results.csv"))
    fs = fs[fs["Tập"] == "Validation"].set_index(["Split", "Model"])["T*"]
    duong_s1 = {}
    for m in MO_HINH:
        theo_split = []
        for sp in range(1, 6):
            cs, duong = phan_tich(os.path.join(BASE, f"raw_scores_split{sp}_{m.replace(' ', '_')}.npz"), fs[(sp, m)])
            theo_split.append(cs)
            if sp == 1:
                duong_s1[m] = (cs, duong)
        ket["baseline"][m] = {"theo_split": theo_split, "tong_hop": tong_hop(theo_split)}

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0))
    for i, (ax, m) in enumerate(zip(axes.flat, MO_HINH)):
        cs, duong = duong_s1[m]
        ve(ax, duong, f"{m}\nAUROC {so_vn(cs['auroc'], 4)} · OVL {so_vn(cs['ovl'])} · Recall {so_vn(cs['recall'])}", i == 0)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week12_kde_sau_mo_hinh.png"), dpi=200); plt.close()

    # ---- Phần 2: Ablation C1 -> C4, 3 split
    ab = pd.read_csv(os.path.join(ABL, "ablation_results.csv"))
    ab = ab[ab["Tập"] == "Validation"].set_index(["Split", "Cấu hình"])["T*"]
    duong_ab = {}
    for f, (ma, ten) in ABL_MA.items():
        theo_split = []
        for sp in range(1, 4):
            cs, duong = phan_tich(os.path.join(ABL, f"raw_scores_ablation_split{sp}_{f}.npz"), ab[(sp, ten)])
            theo_split.append(cs)
            if sp == 1:
                duong_ab[ma] = (cs, duong)
        ket["ablation"][ma] = {"theo_split": theo_split, "tong_hop": tong_hop(theo_split)}

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    for i, (ax, (ma, (cs, duong))) in enumerate(zip(axes, duong_ab.items())):
        ve(ax, duong, f"{ma}\nAUROC {so_vn(cs['auroc'], 4)} · OVL {so_vn(cs['ovl'])} · Recall {so_vn(cs['recall'])}", i == 0)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week12_kde_ablation.png"), dpi=200); plt.close()

    # ---- Phần 3: MSLG-CAE (C3) split 1, tách mẫu thường theo payload trong URL
    z = np.load(os.path.join(BASE, "raw_scores_split1_MSLG-CAE.npz"))
    sv, yv, st, yt, ids = z["s_val"].astype(float), z["y_val"], z["s_test"].astype(float), z["y_test"], z["test_ids"]
    t_star = fs[(1, "MSLG-CAE")]
    ben = sv[yv == 0]
    tam, rong = np.median(ben), max(np.subtract(*np.percentile(ben, [75, 25])), 1e-12)
    vt, t = w11.log_dau((st - tam) / rong), w11.log_dau((t_star - tam) / rong)
    idx = np.flatnonzero(yt == 0)
    pay = np.zeros(len(yt), bool)
    pay[idx] = w11.co_payload_theo_id(ids[idx], yt[idx])
    nhom = {"Mẫu thường, URL sạch": (yt == 0) & ~pay, "Mẫu thường, URL có payload": (yt == 0) & pay, "Mẫu tấn công": yt == 1}
    luoi = np.linspace(vt.min(), vt.max(), 800)
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ket["mslg_theo_nhom"] = {}
    for (ten, mask), mau in zip(nhom.items(), (MAU_THUONG, w11.MAU_PAYLOAD, MAU_TAN_CONG)):
        so_mau = f"{int(mask.sum()):,}".replace(",", ".")
        ax.fill_between(luoi, w11.mat_do(vt[mask], luoi), color=mau, alpha=.33, lw=0, label=f"{ten} (n = {so_mau})")
        ket["mslg_theo_nhom"][ten] = {"n": int(mask.sum()), "ti_le_vuot_nguong": float((st[mask] >= t_star).mean())}
    ax.axvline(t, color="#333", lw=1, ls="--", label="Ngưỡng T*")
    ax.set_yticks([]); ax.grid(alpha=.25); ax.legend(fontsize=8.5)
    ax.set_xlabel("Điểm bất thường của MSLG-CAE (chuẩn hoá, thang log có dấu)")
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week12_kde_mslg_theo_nhom.png"), dpi=200); plt.close()

    with open(os.path.join(KET_QUA, "kde_gk02.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    print("Sáu mô hình, Test, 5 split (mean ± sd):")
    for m, k in ket["baseline"].items():
        th = k["tong_hop"]
        print(f"  {m:17s} " + " | ".join(f"{c} {th[c]['mean']:.4f}±{th[c]['sd']:.4f}" for c in ("auroc", "ovl", "recall", "fpr")))
    print("Ablation, Test, 3 split (mean ± sd):")
    for m, k in ket["ablation"].items():
        th = k["tong_hop"]
        print(f"  {m:26s} " + " | ".join(f"{c} {th[c]['mean']:.4f}±{th[c]['sd']:.4f}" for c in ("auroc", "ovl", "recall", "fpr")))
    for ten, k in ket["mslg_theo_nhom"].items():
        print(f"  MSLG-CAE split 1 · {ten:28s} n={k['n']:6d} | vượt ngưỡng {k['ti_le_vuot_nguong']:.4f}")
