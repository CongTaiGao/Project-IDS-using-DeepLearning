"""Vẽ hình minh họa cho báo cáo/log Tuần 6 — SV2.

Nguồn dữ liệu (không nhập tay số của SV2):
    - Hình 1: chạy thật `week5/test_composite_loss.py`, lấy phần Nhóm 4.
    - Hình 3, 4: đọc `ket_qua/pilot_check.json` (do `pilot_check.py` sinh ra).
    - Hình 5, 6: đọc thẳng output đã lưu trong `src/notebook.ipynb` của SV1
      (bảng Ablation ở cell có `ablation_summary`, ảnh Gradient Norm ở cell `plot_w6`).
      Nếu SV1 chạy lại notebook, hình sẽ cập nhật theo.

    python src/python/week6/ve_bieu_do.py

Không cần GPU, không cần dataset. Ảnh ghi vào `docs/logs/week6/images/`.
"""

import base64
import json
import os
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
NOTEBOOK = os.path.join(ROOT, "src", "notebook.ipynb")
ANH = os.path.join(ROOT, "docs", "logs", "week6", "images")
os.makedirs(ANH, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
XANH, CAM, DO, XAM, LUC = "#2E5C8A", "#C77A33", "#A83232", "#7A7A7A", "#3E8E5A"
TEN = {"C1": "C1\nKhông Gate", "C2": "C2 — A\ng ⊙ z", "C2p": "C2' — A'\nHighway"}
MAU = {"C1": XAM, "C2": XANH, "C2p": CAM}


def hinh1_unittest():
    """Ảnh kiểu terminal: chỉ phần Nhóm 4 (Tuần 6) + dòng tổng."""
    res = subprocess.run([sys.executable, os.path.join(ROOT, "src", "python", "week5", "test_composite_loss.py")],
                         capture_output=True, text=True, encoding="utf-8")
    dong = res.stdout.strip().split("\n")
    bat_dau = next(i for i, d in enumerate(dong) if d.startswith("NHOM 4"))
    tong = next(i for i, d in enumerate(dong) if "KET QUA" in d)
    txt = [d for d in dong[bat_dau:tong - 1] if d.strip()] + [""] + dong[tong - 1:tong + 3]
    n = len(txt)
    fig, ax = plt.subplots(figsize=(9.2, n * 0.2 + .4))
    fig.patch.set_facecolor("#1C1C1C"); ax.set_facecolor("#1C1C1C"); ax.axis("off")
    for i, d in enumerate(txt):
        mau = "#E8E8E8"
        if "[DAT ]" in d: mau = "#7CC47C"
        elif "[HONG]" in d: mau = "#E06C6C"
        elif d.startswith("NHOM") or "KET QUA" in d: mau = "#7EB6E8"
        ax.text(.012, 1 - i / n, d, transform=ax.transAxes, family="DejaVu Sans Mono",
                fontsize=8.4, color=mau, va="top", ha="left")
    plt.tight_layout(pad=.3)
    plt.savefig(os.path.join(ANH, "sv2_week6_unittest.png"), facecolor=fig.get_facecolor())
    plt.close()


def hinh2_so_do():
    """Sơ đồ luồng quyết định chuyển sang Fallback Loss."""
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.3)

    def hop(x, y, w, h, chu, mau, co=9.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=mau, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, chu, ha="center", va="center", fontsize=co)

    def mui_ten(x1, y1, x2, y2, chu="", lech=(0, .12)):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#333"))
        if chu:
            ax.text((x1 + x2) / 2 + lech[0], (y1 + y2) / 2 + lech[1], chu, ha="center", fontsize=8.6, color="#333")

    hop(0.1, 1.75, 2.0, 0.9, "Huấn luyện với\nAdaptive Loss\n(mỗi bước)", "#DCE6F2")
    hop(3.0, 1.45, 2.9, 1.5, "is_adaptive_unstable()\n① L_total NaN / Inf\n② L_total > 5× TB 5 bước trước\n③ λ_con ≥ 90% lambda_max",
        "#FBE9D0", 8.8)
    hop(7.0, 2.85, 2.8, 1.0, "fallback_loss()\nL = L_rec + λ·L_con\n(λ cố định, không L_sparse)", "#F4D6D6", 8.8)
    hop(7.0, 0.35, 2.8, 1.0, "Tiếp tục Adaptive", "#D9EAD9")
    hop(7.0, 1.72, 2.8, 0.75, "GateActivationMonitor\ntheo dõi g (bắt buộc)", "#EEEEEE", 8.4)

    mui_ten(2.1, 2.2, 3.0, 2.2)
    mui_ten(5.9, 2.6, 7.0, 3.35, "bất ổn → ghi lý do", (-.15, .18))
    mui_ten(5.9, 1.8, 7.0, 0.85, "ổn định", (-.1, -.32))
    ax.annotate("", xy=(8.4, 2.47), xytext=(8.4, 2.85), arrowprops=dict(arrowstyle="->", lw=1.1, color="#555"))
    ax.annotate("", xy=(1.1, 1.75), xytext=(7.0, 0.85),
                arrowprops=dict(arrowstyle="->", lw=1.0, color=LUC, connectionstyle="arc3,rad=-0.25"))
    ax.set_title("Luồng chuyển sang Fallback Loss khi Adaptive mất ổn định", fontsize=10.5)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week6_so_do_fallback.png")); plt.close()


def _p_welch(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def hinh3_pilot(R):
    """F2 từng seed ở hai cách chọn ngưỡng."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=False)
    cau_hinh = ("C1", "C2", "C2p")
    for ax, khoa, tieu_de in [(axes[0], "F2", "(a) T* tối đa F1 — quy tắc gốc của kế hoạch"),
                              (axes[1], "F2_tai_T_F2", "(b) T* tối đa F2 — kiểm tra chéo")]:
        gia_tri = {ch: [r[khoa] for r in R if r["cau_hinh"] == ch and khoa in r] for ch in cau_hinh}
        seeds = sorted({r["seed"] for r in R if khoa in r})
        for i, ch in enumerate(cau_hinh):
            v = np.array(gia_tri[ch])
            x = i + np.linspace(-.12, .12, len(v))
            ax.scatter(x, v, color=MAU[ch], s=34, zorder=3, alpha=.85)
            ax.hlines(v.mean(), i - .28, i + .28, color=MAU[ch], lw=2.4, zorder=4)
            ax.text(i, v.max() + .0025, f"{v.mean():.4f}", ha="center", fontsize=8.8, color=MAU[ch], weight="bold")
            if ch != "C1":
                p = _p_welch(v, gia_tri["C1"])
                ax.text(i, v.min() - .0045, f"p = {p:.2f}", ha="center", fontsize=8.6, color="#333")
        ax.set_xticks(range(3)); ax.set_xticklabels([TEN[c] for c in cau_hinh])
        ax.set_ylabel("F2 (tập Validation con 15.000 mẫu)")
        ax.set_title(f"{tieu_de}\n{len(seeds)} seed: {', '.join(map(str, seeds))}", fontsize=9.8)
        lo = min(min(v) for v in gia_tri.values()); hi = max(max(v) for v in gia_tri.values())
        ax.set_ylim(lo - .009, hi + .007)
    fig.suptitle("Pilot Check: gạch ngang = trung bình; p = Welch t-test so với C1", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week6_pilot_f2.png")); plt.close()


def hinh4_gate(R):
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for i, ch in enumerate(("C2", "C2p")):
        v = np.array([r["g_cuoi"] for r in R if r["cau_hinh"] == ch])
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=MAU[ch], width=.5, capsize=5, alpha=.9)
        ax.scatter(i + np.linspace(-.1, .1, len(v)), v, color="black", s=14, zorder=3)
        ax.text(i + .3, v.mean(), f"{v.mean():.3f} ± {v.std(ddof=1):.3f}", va="center", fontsize=9)
    ax.axhline(.95, color=DO, ls="--", lw=1.2, label="Ngưỡng cảnh báo Gate mở hết (0,95)")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["C2 — A: z̃ = g ⊙ z\n(g≈1 = giữ z)", "C2' — A': Highway\n(g≈0 = giữ z)"])
    ax.set_ylim(0, 1.08); ax.set_ylabel("g trung bình, epoch cuối"); ax.set_xlim(-.5, 1.9)
    ax.set_title("Độ mở Gate sau huấn luyện (5 seed) — cả hai đều gần như\ngiữ nguyên z, rất ít biến đổi", fontsize=9.8)
    ax.legend(fontsize=8.3, loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week6_gate.png")); plt.close()


def _doc_notebook():
    return json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]


def _bang_ablation(cells):
    """Parse bảng mean/std đã in trong notebook SV1 (cell hiển thị `ablation_summary`)."""
    for c in cells:
        if "ablation_summary = " in "".join(c["source"]):
            txt = "".join("".join(o.get("text", o.get("data", {}).get("text/plain", ""))) for o in c.get("outputs", []))
            khoi = [k for k in txt.split("\n\n") if "C1 Baseline" in k]
            bang = {}
            for k in khoi:
                dong = k.strip().split("\n")
                ten_cot = [t for t in dong[0].replace("\\", "").split()]
                for d in dong[3:]:
                    m = re.match(r"(C\d [^\d]+?)\s{2,}([\d.\s]+)$", d.strip())
                    if not m:
                        continue
                    so = [float(x) for x in m.group(2).split()]
                    bang.setdefault(m.group(1).strip(), {}).update(
                        {ten: (so[2 * j], so[2 * j + 1]) for j, ten in enumerate(ten_cot)})
            return bang
    raise RuntimeError("Không tìm thấy bảng Ablation trong notebook")


def hinh5_ablation(cells):
    B = _bang_ablation(cells)
    thu_tu = ["C1 Baseline", "C2 + Gate", "C3 + L_con", "C4 + Adaptive"]
    mau = [XAM, XANH, LUC, CAM]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, chi_so in zip(axes, ("F2", "AUROC")):
        tb = [B[c][chi_so][0] for c in thu_tu]; sd = [B[c][chi_so][1] for c in thu_tu]
        ax.bar(range(4), tb, yerr=sd, color=mau, capsize=5, width=.6)
        for i in range(1, 4):
            (m1, s1), (m0, s0) = B[thu_tu[i]][chi_so], B[thu_tu[i - 1]][chi_so]
            p = stats.ttest_ind_from_stats(m1, s1, 3, m0, s0, 3, equal_var=False).pvalue
            dam = p < .05
            ax.text(i, m1 + s1 + .0016, f"{m1 - m0:+.4f}\np = {p:.3f}", ha="center", fontsize=8.5,
                    color=DO if dam else "#333", weight="bold" if dam else "normal")
        ax.set_xticks(range(4)); ax.set_xticklabels([c.replace(" + ", "\n+ ") for c in thu_tu], fontsize=9)
        ax.set_ylim(min(tb) - .012, max(tb) + .014); ax.set_ylabel(f"{chi_so} (mean ± std, 3 seed)")
        ax.set_title(f"{chi_so}: chênh lệch so với cấu hình liền trước", fontsize=9.8)
    fig.suptitle("Ablation của SV1 (đủ dữ liệu, 30 epoch, 3 seed) — chữ đỏ: có ý nghĩa thống kê (Welch, p < 0,05)",
                 fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week6_ablation_sv1.png")); plt.close()


def hinh6_trich_gradnorm(cells):
    """Trích nguyên ảnh 'Gradient Norm của các thành phần Loss' từ notebook SV1."""
    for c in cells:
        if "plot_w6(seed_result)" in "".join(c["source"]):
            anh = [o["data"]["image/png"] for o in c.get("outputs", []) if "image/png" in o.get("data", {})]
            open(os.path.join(ANH, "sv1_week6_gradnorm_trich.png"), "wb").write(base64.b64decode(anh[-1]))
            return
    raise RuntimeError("Không tìm thấy ảnh plot_w6 trong notebook")


if __name__ == "__main__":
    R = json.load(open(os.path.join(KET_QUA, "pilot_check.json"), encoding="utf-8"))
    cells = _doc_notebook()
    hinh1_unittest(); hinh2_so_do(); hinh3_pilot(R); hinh4_gate(R); hinh5_ablation(cells); hinh6_trich_gradnorm(cells)
    print("Đã ghi:", sorted(os.listdir(ANH)))
