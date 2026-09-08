"""Vẽ 5 hình minh họa cho báo cáo/log Tuần 5 — SV2.

Đọc dữ liệu từ `ket_qua/*.json` (do `thi_nghiem_adaptive.py` sinh ra) và chạy
`test_composite_loss.py` để lấy output cho Hình 1. Ảnh ghi đè vào
`docs/logs/week5/images/`.

    python src/python/week5/ve_bieu_do.py

Không cần GPU, không cần dataset — chỉ đọc JSON. Chạy vài giây.
"""

import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week5", "images")
os.makedirs(ANH, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
XANH, CAM, DO, XAM, LUC = "#2E5C8A", "#C77A33", "#A83232", "#7A7A7A", "#3E8E5A"


def hinh1_unittest():
    """Ảnh kiểu terminal của output unit test."""
    res = subprocess.run([sys.executable, os.path.join(HERE, "test_composite_loss.py")],
                         capture_output=True, text=True, encoding="utf-8")
    txt = res.stdout.strip()
    n = txt.count("\n") + 1
    fig, ax = plt.subplots(figsize=(9.2, n * 0.185 + .5))
    fig.patch.set_facecolor("#1C1C1C"); ax.set_facecolor("#1C1C1C"); ax.axis("off")
    for i, dong in enumerate(txt.split("\n")):
        mau = "#E8E8E8"
        if "[DAT ]" in dong: mau = "#7CC47C"
        elif "[HONG]" in dong: mau = "#E06C6C"
        elif dong.startswith("NHOM") or "KET QUA" in dong: mau = "#7EB6E8"
        ax.text(.012, 1 - i / n, dong, transform=ax.transAxes, family="DejaVu Sans Mono",
                fontsize=8.2, color=mau, va="top", ha="left")
    plt.tight_layout(pad=.3)
    plt.savefig(os.path.join(ANH, "sv2_week5_unittest.png"), facecolor=fig.get_facecolor())
    plt.close()


def hinh2_chiphi():
    """Chi phí/bước — số đo cứng, cập nhật tay nếu đo lại trên máy khác."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ten = ["Fixed", "Adaptive\n(update_every=1)", "Adaptive\n(update_every=10)"]
    giay = [1.196, 1.586, 1.248]
    bars = ax.bar(ten, giay, color=[XANH, DO, CAM], width=.55)
    for bar, g, boi in zip(bars, giay, ["", "×1,33", "×1,04"]):
        ax.text(bar.get_x() + bar.get_width() / 2, g + .03, f"{g:.3f} s\n{boi}", ha="center", fontsize=9)
    ax.set_ylabel("Giây / bước"); ax.set_ylim(0, 1.95)
    ax.set_title("Chi phí tính toán (CPU, batch 64, mô hình 879.079 tham số)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week5_chiphi.png")); plt.close()


def hinh3_quy_dao(H):
    a = H["adaptive"]; s = [x["step"] for x in a]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    ax1.plot(s, [x["G_rec"] for x in a], "o-", color=XANH, ms=3.5, label="$G_{rec}$ (Reconstruction)")
    ax1.plot(s, [x["G_con"] for x in a], "s-", color=CAM, ms=3.5, label="$G_{con}$ (Consistency)")
    ax1.set_yscale("log"); ax1.set_xlabel("Bước huấn luyện"); ax1.set_ylabel("Chuẩn Frobenius (log)")
    ax1.set_title("(a) Gradient của hai thành phần loss\nchênh nhau khoảng 2 bậc", fontsize=10)
    ax1.legend(fontsize=8.5)
    lam_cuoi = a[-1]["lambda_con"]
    ax2.plot(s, [x["lambda_hat"] for x in a], "^--", color=XAM, ms=3.5, alpha=.75, label=r"$\hat{\lambda}$ (tỉ số thô)")
    ax2.plot(s, [x["lambda_con"] for x in a], "o-", color=DO, ms=3.5, lw=2, label=r"$\lambda_{con}$ (sau EMA)")
    ax2.axhline(0.1, color=XANH, ls=":", lw=2, label=r"$\lambda_{con}=0{,}1$ (Fixed của SV1)")
    ax2.set_yscale("log"); ax2.set_xlabel("Bước huấn luyện"); ax2.set_ylabel(r"$\lambda_{con}$ (log)")
    ax2.set_title(rf"(b) $\lambda_{{con}}$ leo tới ~{lam_cuoi:.0f} — gấp hơn {lam_cuoi/0.1:,.0f} lần".replace(",", ".")
                  + "\ngiá trị cố định đang dùng", fontsize=10)
    ax2.legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week5_quydao_lambda.png")); plt.close()


def hinh4_gate(H):
    s = [x["step"] for x in H["adaptive"]]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(s, [x["g_mean"] for x in H["fixed"]], "o-", color=XANH, ms=3.5, label="Fixed ($\\lambda=0{,}1$)")
    ax.plot(s, [x["g_mean"] for x in H["adaptive"]], "s-", color=DO, ms=3.5, label="Adaptive")
    ax.axhline(.95, color="#B03030", ls="--", lw=1.6)
    ax.text(12, .962, "Ngưỡng cảnh báo 0,95 — Gate mở hết", color="#B03030", fontsize=8.5, ha="center")
    ax.set_ylim(.35, 1.02); ax.set_xlabel("Bước huấn luyện"); ax.set_ylabel("$g$ trung bình")
    lo = min(x["g_mean"] for h in H.values() for x in h)
    hi = max(x["g_mean"] for h in H.values() for x in h)
    ax.set_title(f"Sanity check Gate: $g$ nằm quanh {lo:.2f}–{hi:.2f} → 0 cảnh báo".replace(".", ","), fontsize=10)
    ax.legend(fontsize=8.5, loc="center right")
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week5_gate.png")); plt.close()


def hinh5_so_sanh(R):
    nhom = {}
    for x in R: nhom.setdefault(x["cau_hinh"], []).append(x)
    nhan = {"fixed": "Fixed\n$\\lambda=0{,}1$", "adaptive": "Adaptive\nkhông chặn",
            "adaptive_clamp1": "Adaptive\nchặn $\\lambda\\leq1$"}
    khoa = [k for k in ("fixed", "adaptive", "adaptive_clamp1") if k in nhom]
    so_seed = len(nhom[khoa[0]])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    for ax, m in zip(axes, ["AUROC", "AUPRC", "F1"]):
        mu = [np.mean([x[m] for x in nhom[k]]) for k in khoa]
        sd = [np.std([x[m] for x in nhom[k]], ddof=1) if so_seed > 1 else 0 for k in khoa]
        bars = ax.bar([nhan[k] for k in khoa], mu, yerr=sd, capsize=5, color=[XANH, DO, LUC][:len(khoa)], width=.58)
        for bar, v, e in zip(bars, mu, sd):
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + .0025, f"{v:.4f}", ha="center", fontsize=8.6)
        ax.set_ylim(min(m_ - s_ for m_, s_ in zip(mu, sd)) - .022, max(m_ + s_ for m_, s_ in zip(mu, sd)) + .014)
        ax.set_title(m, fontsize=11); ax.tick_params(labelsize=8.5)
    seeds = ", ".join(str(x["seed"]) for x in nhom[khoa[0]])
    fig.suptitle(f"So sánh 3 cấu hình trọng số — trung bình ± độ lệch chuẩn qua {so_seed} seed ({seeds})",
                 fontsize=10.5, y=1.0)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week5_sosanh.png")); plt.close()


if __name__ == "__main__":
    H = json.load(open(os.path.join(KET_QUA, "lich_su_lambda.json"), encoding="utf-8"))
    R = json.load(open(os.path.join(KET_QUA, "ss_adaptive.json"), encoding="utf-8"))
    for i, (ten, ham) in enumerate([("unittest", lambda: hinh1_unittest()), ("chiphi", lambda: hinh2_chiphi()),
                                    ("quydao_lambda", lambda: hinh3_quy_dao(H)), ("gate", lambda: hinh4_gate(H)),
                                    ("sosanh", lambda: hinh5_so_sanh(R))], start=1):
        ham()
        print(f"{i}/5  sv2_week5_{ten}.png")
    print(f"\nĐã ghi vào {ANH}")
