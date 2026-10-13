"""Vẽ hình cho log/báo cáo Tuần 10 — SV2. Mọi số đọc từ ket_qua/, không nhập tay.

    python src/python/week10/ve_bieu_do.py

Ảnh ghi vào docs/logs/week10/images/.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week10", "images")
os.makedirs(ANH, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
XANH, CAM, DO, XAM, LUC, TIM = "#2E5C8A", "#C77A33", "#A83232", "#7A7A7A", "#3E8E5A", "#6A4C93"


def _doc(ten):
    p = os.path.join(KET_QUA, ten)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def _p(p, so=3):
    """p-value để in: không bao giờ in thành 0.000."""
    nguong = 10 ** -so
    return "p < {:.{so}f}".format(nguong, so=so) if p < nguong else "p = {:.{so}f}".format(p, so=so)


def hinh1_rq1(d):
    kd = d["kiem_dinh_rq1"]
    ten = sorted(kd, key=lambda m: -kd[m]["Recall"]["delta"])
    v = [kd[m]["Recall"]["delta"] for m in ten]
    p = [kd[m]["Recall"]["p_ttest"] for m in ten]
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.barh(range(len(ten)), v, color=[LUC if pi < .05 else XAM for pi in p], height=.6)
    for i, m in enumerate(ten):
        k = kd[m]["Recall"]
        ax.text(v[i] + .002, i, "{:+.4f}   {}/{} split   {}".format(
            k["delta"], k["so_split_tang"], k["n"], _p(k["p_ttest"], 4)), va="center", fontsize=8.4)
    ax.axvline(0, color="#333", lw=.9)
    ax.set_yticks(range(len(ten))); ax.set_yticklabels(ten, fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, max(v) * 1.6)
    ax.set_xlabel("Δ Recall trên tập Test (MSLG-CAE trừ baseline), ghép cặp theo split")
    ax.set_title("RQ1 trên SR-BH, lượt chạy 9/10, T* = F1 lớn nhất với FPR ≤ 10% — xanh là có ý nghĩa thống kê",
                 fontsize=9.6)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week10_rq1.png")); plt.close()


def hinh2_moi_cu(d):
    cm = d["luot_moi_so_voi_cu"]
    ly_do = {"CNN-AE": "thêm denoising 0,05", "LSTM-AE": "giới hạn 50 → 30 epoch",
             "One-Class SVM": "học trên 32.000 / 59.563 mẫu", "MSLG-CAE": "giới hạn 50 → 30 epoch",
             "Isolation Forest": "không đổi", "LOF": "không đổi"}
    ten = list(cm)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    for ax, c in zip(axes, ("Recall", "AUROC")):
        v = [cm[m][c]["delta"] for m in ten]
        p = [cm[m][c]["p_ttest"] for m in ten]
        mau = [(LUC if x > 0 else DO) if pi < .05 else XAM for x, pi in zip(v, p)]
        bien = max(abs(min(v)), max(v))
        ax.barh(range(len(ten)), v, color=mau, height=.6)
        for i, m in enumerate(ten):
            lech = bien * .06
            ax.text(v[i] + (lech if v[i] >= 0 else -lech), i,
                    "{:+.4f}  {}".format(v[i], _p(p[i])), va="center",
                    ha="left" if v[i] >= 0 else "right", fontsize=8)
        ax.axvline(0, color="#333", lw=.9)
        ax.set_yticks(range(len(ten)))
        ax.set_yticklabels(["{}\n({})".format(m, ly_do[m]) for m in ten], fontsize=8)
        ax.invert_yaxis(); ax.set_xlim(-bien * 2.2, bien * 2.2)
        ax.set_xlabel("Δ{} trên Test (lượt 9/10 trừ lượt trước)".format(c))
        ax.set_title("Thay đổi {} giữa hai lượt chạy".format(c), fontsize=9.8)
    fig.suptitle("Lượt trước được chấm lại bằng đúng chính sách ngưỡng mới, nên chênh lệch chỉ còn do huấn luyện. "
                 "Xanh/đỏ = có ý nghĩa, xám = chưa", fontsize=9.2)
    plt.tight_layout(w_pad=2.5); plt.savefig(os.path.join(ANH, "sv2_week10_luot_moi_cu.png")); plt.close()


def hinh3_ablation_hai_bo(d):
    a, b = d["ablation_srbh"]["thanh_phan"], d["csic"]["ablation_thanh_phan"]
    ten = list(a)
    y = np.arange(len(ten))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for lech, nguon, mau, nhan in ((-.2, a, XANH, "SR-BH 2020"), (.2, b, CAM, "CSIC 2010")):
        v = [nguon[t]["AUROC"]["delta"] for t in ten]
        ax.barh(y + lech, v, height=.36, color=mau, label=nhan)
        for i, t in enumerate(ten):
            k = nguon[t]["AUROC"]
            ax.text(v[i] + (.0015 if v[i] >= 0 else -.0015), i + lech,
                    "{:+.4f}  {}/{}  {}{}".format(k["delta"], k["so_split_tang"], k["n"], _p(k["p_ttest"]),
                                                        " *" if k["p_ttest"] < .05 else ""),
                    va="center", ha="left" if v[i] >= 0 else "right", fontsize=7.8)
    ax.axvline(0, color="#333", lw=.9)
    ax.set_yticks(y); ax.set_yticklabels(ten, fontsize=8.8); ax.invert_yaxis()
    ax.set_xlim(-.03, .11)
    ax.set_xlabel("ΔAUROC trên Test khi thêm thành phần (ghép cặp, 3 split; * là p < 0,05)")
    ax.set_title("Đóng góp từng thành phần trên hai bộ dữ liệu", fontsize=10)
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week10_ablation_hai_bo.png")); plt.close()


def hinh4_ocsvm():
    p = os.path.join(KET_QUA, "ocsvm_32k.csv")
    if not os.path.exists(p):
        return print("Bỏ qua Hình 4")
    d = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, c, nhan in zip(axes, ("Recall", "Fit (s)"), ("Recall tại FPR ≤ 10% (Test)", "Thời gian fit trên laptop (giây)")):
        pv = d.pivot(index="Split", columns="Train", values=c)
        for s, row in pv.iterrows():
            ax.plot([0, 1], [row["Toàn bộ"], row["32.000"]], "-o", color=TIM, lw=1.3, ms=5, alpha=.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Toàn bộ (59.563 mẫu)", "32.000 mẫu"])
        ax.set_xlim(-.35, 1.35); ax.set_ylabel(nhan)
        tb = pv.mean()
        dinh_dang = "{:.4f}" if c == "Recall" else "{:.0f}"
        ax.set_title("{}: {} → {} (trung bình 5 split)".format(
            c, dinh_dang.format(tb["Toàn bộ"]), dinh_dang.format(tb["32.000"])).replace(".", ","), fontsize=9.6)
    fig.suptitle("One-Class SVM: mỗi đường là một split — học trên ít dữ liệu hơn thì nhanh hơn nhưng mất Recall ở cả 5/5 split",
                 fontsize=9.4)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week10_ocsvm.png")); plt.close()


if __name__ == "__main__":
    d = _doc("rq1_va_ablation.json")
    if d:
        hinh1_rq1(d); hinh2_moi_cu(d); hinh3_ablation_hai_bo(d)
    hinh4_ocsvm()
    print("Đã ghi:", sorted(f for f in os.listdir(ANH) if f.startswith("sv2_week10")))
