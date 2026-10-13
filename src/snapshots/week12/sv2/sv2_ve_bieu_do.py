"""[BẢN LÀM TRƯỚC — nhánh test] Vẽ hình cho phân tích FP/FN Tuần 12. Mọi số đọc từ ket_qua/phan_tich_fp_fn.json.

    python src/snapshots/week12/sv2/sv2_ve_bieu_do.py        -> images/ cạnh file này
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANH = os.path.join(HERE, "images")
os.makedirs(ANH, exist_ok=True)
with open(os.path.join(HERE, "ket_qua", "phan_tich_fp_fn.json"), encoding="utf-8") as f:
    D = json.load(f)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
XANH, CAM, DO, XAM, LUC = "#2E5C8A", "#C77A33", "#A83232", "#7A7A7A", "#3E8E5A"
MAU = {"MSLG-CAE": XANH, "LSTM-AE": CAM, "CNN-AE": LUC, "Isolation Forest": XAM}


def hinh1_nhom():
    b = D["ti_le_bi_bao_theo_nhom"]
    nhom = list(b["MSLG-CAE"])
    x = np.arange(len(nhom)); rong = .26
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for k, m in enumerate(b):
        v = [b[m][n]["ti_le_bi_bao"] for n in nhom]
        ax.bar(x + (k - 1) * rong, v, rong, color=MAU[m], label=m,
               yerr=[b[m][n]["std"] for n in nhom], capsize=2.5, error_kw={"lw": .8})
        for i, vi in enumerate(v):
            ax.text(x[i] + (k - 1) * rong, vi + .025, "{:.1%}".format(vi).replace(".", ","), ha="center", fontsize=7.6)
    ax.set_xticks(x)
    so_mau = lambda n: "{:,.0f}".format(b["MSLG-CAE"][n]["so_mau_test_tb"]).replace(",", ".")
    ax.set_xticklabels(["{}\n(≈ {} mẫu Test)".format(n, so_mau(n)) for n in nhom], fontsize=8.6)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Tỉ lệ bị báo là tấn công")
    ax.axvline(1.5, color="#333", lw=.8, ls="--")
    ax.text(.5, 1.06, "nhãn NORMAL", ha="center", fontsize=9, weight="bold")
    ax.text(2.5, 1.06, "nhãn ATTACK", ha="center", fontsize=9, weight="bold")
    ax.set_title("Mô hình học theo NHÃN chứ không theo PAYLOAD: request Normal có payload gần như không bị báo", fontsize=9.8)
    ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(.0, .62))
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week12_nhom_nhan.png")); plt.close()


def hinh2_loai():
    r = D["recall_theo_loai"]
    ten = sorted(r, key=lambda t: r[t]["MSLG-CAE"]["recall"])
    y = np.arange(len(ten)); cao = .2
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for k, m in enumerate(MAU):
        ax.barh(y + (k - 1.5) * cao, [r[t][m]["recall"] for t in ten], cao, color=MAU[m], label=m)
    for i, t in enumerate(ten):
        ax.text(1.005, i - 1.5 * cao, "{:.3f}".format(r[t]["MSLG-CAE"]["recall"]).replace(".", ","), va="center", fontsize=7.6, color=XANH)
    ax.set_yticks(y)
    ax.set_yticklabels(["{}  (n ≈ {:,.0f})".format(t, r[t]["so_mau_test_tb"]).replace(",", ".") for t in ten], fontsize=8.4)
    ax.invert_yaxis(); ax.set_xlim(.4, 1.06); ax.set_xlabel("Recall trên Test tại FPR ≤ 10% (mean 5 split); số bên phải là của MSLG-CAE")
    ax.set_title("Recall theo loại tấn công — khó nhất là OS Command Injection", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=4, frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week12_recall_theo_loai.png")); plt.close()


def hinh3_auroc_va_chung():
    a, c = D["auroc_mslg"], D["mau_kho_chung"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ten = ["Nhãn gốc của\nbộ dữ liệu", "Bỏ nhóm Normal-có-payload\nkhỏi tập Test", "Coi Normal-có-payload\nlà tấn công"]
    v = [a["nhan_goc"]["mean"], a["bo_nhom_normal_co_payload"]["mean"], a["coi_normal_co_payload_la_tan_cong"]["mean"]]
    ax1.bar(range(3), v, color=[XANH, CAM, DO], width=.55)
    for i, vi in enumerate(v):
        ax1.text(i, vi + .004, "{:.4f}".format(vi).replace(".", ","), ha="center", fontsize=9)
    ax1.set_xticks(range(3)); ax1.set_xticklabels(ten, fontsize=8.6); ax1.set_ylim(.8, 1.0)
    ax1.set_ylabel("AUROC của MSLG-CAE trên Test"); ax1.set_title("AUROC phụ thuộc vào việc tin nhãn Normal tới đâu", fontsize=9.8)

    ten2 = ["Cả ba mô hình học sâu\ncùng bỏ sót", "Chỉ MSLG-CAE\nbỏ sót", "MSLG-CAE sót,\nLSTM-AE bắt được", "LSTM-AE sót,\nMSLG-CAE bắt được"]
    v2 = [c["ca_ba_cung_sot"], c["chi_mslg_sot"], c["lstm_bat_duoc"], c["mslg_bat_duoc_ma_lstm_sot"]]
    ax2.bar(range(4), v2, color=[DO, XAM, CAM, XANH], width=.55)
    for i, vi in enumerate(v2):
        ax2.text(i, vi + 15, "{:,.0f}".format(vi).replace(",", "."), ha="center", fontsize=9)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(ten2, fontsize=8.2); ax2.set_ylim(0, max(v2) * 1.15)
    ax2.set_ylabel("Số mẫu tấn công mỗi split (trung bình)")
    ax2.set_title("Lỗi bỏ sót của MSLG-CAE ({:,.0f} mẫu/split) và LSTM-AE bù nhau".format(c["fn_mslg"]).replace(",", "."), fontsize=9.8)
    plt.tight_layout(w_pad=2.5); plt.savefig(os.path.join(ANH, "sv2_week12_auroc_va_mau_kho.png")); plt.close()


if __name__ == "__main__":
    hinh1_nhom(); hinh2_loai(); hinh3_auroc_va_chung()
    print("Đã ghi:", sorted(os.listdir(ANH)))
