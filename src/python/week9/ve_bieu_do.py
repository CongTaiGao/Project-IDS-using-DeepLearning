"""Vẽ hình cho log/báo cáo Tuần 9 — SV2. Mọi số đọc từ ket_qua/*.json, không nhập tay.

    python src/python/week9/ve_bieu_do.py

Ảnh ghi vào docs/logs/week9/images/.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week9", "images")
os.makedirs(ANH, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
XANH, CAM, DO, XAM, LUC, TIM = "#2E5C8A", "#C77A33", "#A83232", "#7A7A7A", "#3E8E5A", "#6A4C93"
MAU = {"MSLG-CAE": XANH, "MSLG-CAE base": "#8FAFD0", "LSTM-AE": CAM, "CNN-AE": LUC,
       "Isolation Forest": XAM, "One-Class SVM": TIM, "LOF": "#B07AA1"}


def _doc(ten):
    p = os.path.join(KET_QUA, ten)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def hinh1_thanh_phan():
    d = _doc("phan_tich_thanh_phan.json")
    if not d:
        return print("Bỏ qua Hình 1")
    bo = [k for k in d["ket_qua"] if "F2" in k] or list(d["ket_qua"])
    rows = d["ket_qua"][bo[0]]["ablation"]
    giai_doan = d["ket_qua"][bo[0]]["giai_doan"]
    ten = [r["buoc"] for r in rows] + ["Fine-tune (so với chỉ nền)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax, chi_so in zip(axes, ("F2", "AUROC")):
        gia_tri = [r[chi_so]["delta"] for r in rows] + [giai_doan[chi_so]["delta"]]
        p = [r[chi_so]["p_paired"] for r in rows] + [giai_doan[chi_so]["p_paired"]]
        thang = [r[chi_so]["so_seed_tang"] for r in rows] + [giai_doan[chi_so]["so_seed_tang"]]
        n = [r[chi_so]["n_seed"] for r in rows] + [giai_doan[chi_so]["n_seed"]]
        mau = [DO if (pi < .05 and v < 0) else (LUC if pi < .05 else XAM)
               for v, pi in zip(gia_tri, p)]
        bien = max(abs(min(gia_tri)), max(gia_tri))
        y = np.arange(len(ten))
        ax.barh(y, gia_tri, color=mau, height=.6)
        for i, (v, pi, t, ni) in enumerate(zip(gia_tri, p, thang, n)):
            lech = bien * 0.12
            ax.text(v + (lech if v >= 0 else -lech), i,
                    "{:+.4f}  {}/{} seed  p={:.3f}".format(v, t, ni, pi),
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.8)
        ax.axvline(0, color="#333", lw=.9)
        ax.set_yticks(y); ax.set_yticklabels(ten, fontsize=8.6)
        ax.invert_yaxis()
        ax.set_xlim(-bien * 3.2, bien * 3.2)
        ax.set_xlabel("Δ{} (ghép cặp)".format(chi_so))
        ax.set_title("Đóng góp từng thành phần theo {}".format(chi_so), fontsize=9.8)
    fig.suptitle("Xanh = có ý nghĩa và dương, đỏ = có ý nghĩa và âm, xám = chưa có ý nghĩa "
                 "(bản chạy thử v0.2)", fontsize=9.6)
    plt.tight_layout(w_pad=3.0); plt.savefig(os.path.join(ANH, "sv2_week9_thanh_phan.png")); plt.close()


def hinh2_diem_van_hanh():
    d = _doc("nguong_quy_mo_day_du.json")
    if not d:
        return print("Bỏ qua Hình 2")
    bo = list(d["ket_qua"])[0]
    rows = [r for r in d["ket_qua"][bo]["theo_chinh_sach"] if "chi_tiet" in r]
    mo_hinh = list(dict.fromkeys(r["mo_hinh"] for r in rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ten in mo_hinh:
        rieng = sorted((r for r in rows if r["mo_hinh"] == ten), key=lambda r: r["FPR"])
        ax1.plot([r["FPR"] for r in rieng], [r["Recall"] for r in rieng], "-o",
                 color=MAU.get(ten, "#555"), ms=4.5, lw=1.4, label=ten, alpha=.9)
    ax1.set_xlabel("FPR trên tập Test"); ax1.set_ylabel("Recall trên tập Test")
    ax1.set_xlim(0, .75); ax1.set_ylim(.25, 1.02)
    ax1.set_title("Mỗi điểm là một chính sách chốt ngưỡng\n(chốt trên Validation, đo trên Test)",
                  fontsize=9.8)
    ax1.legend(fontsize=8, loc="lower right")

    chinh_sach = ["fpr<=0.01", "fpr<=0.05", "fpr<=0.10", "fpr<=0.20", "max_f1", "max_f2"]
    mslg = {r["chinh_sach"]: r for r in rows if r["mo_hinh"] == "MSLG-CAE"}
    co = [c for c in chinh_sach if c in mslg]
    bao_nham = [mslg[c]["bao_dong_gia_moi_10k_benign"] for c in co]
    recall = [mslg[c]["Recall"] for c in co]
    mau = [DO if v > 1500 else LUC for v in bao_nham]
    ax2.bar(range(len(co)), bao_nham, color=mau, width=.6)
    for i, (v, r) in enumerate(zip(bao_nham, recall)):
        ax2.text(i, v, "{:,.0f}\nRecall {:.1%}".format(v, r).replace(",", "."),
                 ha="center", va="bottom", fontsize=8.2)
    ax2.set_xticks(range(len(co))); ax2.set_xticklabels(co, fontsize=8.6)
    ax2.set_ylabel("Báo động giả trên mỗi 10.000 request lành tính")
    ax2.set_ylim(0, max(bao_nham) * 1.3)
    ax2.set_title("MSLG-CAE: cái giá của từng chính sách", fontsize=9.8)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week9_diem_van_hanh.png")); plt.close()


def hinh3_rq1():
    d = _doc("nguong_quy_mo_day_du.json")
    if not d:
        return print("Bỏ qua Hình 3")
    bo = list(d["ket_qua"])[0]
    ss = [r for r in d["ket_qua"][bo]["so_sanh_ghep_cap"] if r["chinh_sach"] == "fpr<=0.10"]
    ss = sorted(ss, key=lambda r: -r["delta_Recall"])
    ten = [r["so_sanh"].replace("MSLG-CAE - ", "") for r in ss]
    v = [r["delta_Recall"] for r in ss]
    p = [r["p_paired"] for r in ss]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.barh(range(len(ten)), v, color=[LUC if pi < .05 else XAM for pi in p], height=.6)
    for i, (vi, pi, r) in enumerate(zip(v, p, ss)):
        ax.text(vi + .002, i, "{:+.4f}   {}/{} split   p = {:.4f}".format(
            vi, r["so_split_chuan_cao_hon"], r["n_split"], pi), va="center", fontsize=8.4)
    ax.axvline(0, color="#333", lw=.9)
    ax.set_yticks(range(len(ten))); ax.set_yticklabels(ten, fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(min(v) - .01, max(v) * 1.55)
    ax.set_xlabel("Δ Recall trên tập Test (MSLG-CAE trừ baseline)")
    ax.set_title("RQ1 tại điểm vận hành cố định FPR ≤ 10% — xanh là có ý nghĩa thống kê",
                 fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week9_rq1.png")); plt.close()


if __name__ == "__main__":
    hinh1_thanh_phan(); hinh2_diem_van_hanh(); hinh3_rq1()
    print("Đã ghi:", sorted(os.listdir(ANH)))
