"""Vẽ hình minh họa cho báo cáo/log Tuần 6 — SV2.

Nguồn dữ liệu (không nhập tay số của SV2):
    - Hình 1: chạy thật `week5/test_composite_loss.py`, lấy phần Nhóm 4.
    - Hình 3, 4: đọc `ket_qua/pilot_check.json` (do `pilot_check.py` sinh ra).
    - Hình 5: đọc `ket_qua/ablation_results_v0.1.csv` (giá trị từng seed do SV1 xuất),
      kiểm định paired t-test, ghi bảng ra `ket_qua/kiem_dinh_ablation.json`.
    - Hình 6: trích ảnh Gradient Norm đã lưu trong `src/notebook.ipynb` của SV1 (cell `plot_w6`).

    python src/python/week6/ve_bieu_do.py

Không cần GPU, không cần dataset. Ảnh ghi vào `docs/logs/week6/images/`.
"""

import base64
import json
import os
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


ABLATION_CSV = os.path.join(KET_QUA, "ablation_results_v0.1.csv")
THU_TU = ["C1 Baseline", "C2 + Gate", "C3 + L_con", "C4 + Adaptive"]
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]


def kiem_dinh_ablation():
    """Paired t-test giữa hai cấu hình liền nhau, ghép theo seed (SV1 dùng cùng bộ seed cho cả 4 cấu hình).

    Đọc giá trị từng seed do SV1 xuất (`ablation_results_v0.1.csv`), ghi bảng kết quả ra
    `ket_qua/kiem_dinh_ablation.json` để log/báo cáo trích số từ một nguồn duy nhất.
    Welch t-test giữ lại để đối chiếu với con số đã ghi trước khi có dữ liệu từng seed.
    """
    import pandas as pd
    df = pd.read_csv(ABLATION_CSV)
    assert set(df["Tập"]) == {"Validation"} and len(df) == 12
    bang = df.pivot(index="Seed", columns="Cấu hình", values=CHI_SO)
    assert not bang.isna().any().any(), "thiếu cặp (seed, cấu hình)"
    ket_qua = []
    for truoc, sau in zip(THU_TU[:-1], THU_TU[1:]):
        for m in CHI_SO:
            x, y = bang[m][sau], bang[m][truoc]
            d = x - y
            ket_qua.append({"buoc": f"{truoc} -> {sau}", "chi_so": m, "delta": float(d.mean()),
                            "delta_tung_seed": {str(k): float(v) for k, v in d.items()},
                            "so_seed_tang": int((d > 0).sum()), "so_seed_giam": int((d < 0).sum()),
                            "p_paired": float(stats.ttest_rel(x, y).pvalue),
                            "p_welch": float(stats.ttest_ind(x, y, equal_var=False).pvalue)})
    json.dump({"nguon": os.path.basename(ABLATION_CSV), "n_seed": int(bang.shape[0]),
               "seeds": [int(v) for v in bang.index], "so_phep_kiem_dinh": len(ket_qua),
               "nguong_bonferroni": 0.05 / len(ket_qua), "ket_qua": ket_qua},
              open(os.path.join(KET_QUA, "kiem_dinh_ablation.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    return bang, ket_qua


def hinh5_ablation():
    bang, kq = kiem_dinh_ablation()
    tra = {(r["buoc"].split(" -> ")[1], r["chi_so"]): r for r in kq}
    mau = [XAM, XANH, LUC, CAM]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, chi_so in zip(axes, ("F2", "AUROC")):
        v = bang[chi_so][THU_TU]
        tb = v.mean().values
        ax.bar(range(4), tb, color=mau, width=.6, alpha=.55)
        for seed, dong in v.iterrows():  # mỗi đường = một seed, để thấy từng cặp tăng/giảm
            ax.plot(range(4), dong.values, "-o", color="#222", lw=.8, ms=3.5, alpha=.7)
        for i in range(1, 4):
            r = tra[(THU_TU[i], chi_so)]
            dam = r["p_paired"] < .05
            huong = r["so_seed_tang"] if r["delta"] > 0 else r["so_seed_giam"]
            ax.text(i, v.iloc[:, i].max() + .0018,
                    f"{r['delta']:+.4f}\n{huong}/3 seed\np = {r['p_paired']:.3f}", ha="center", fontsize=8.3,
                    color=DO if dam else "#333", weight="bold" if dam else "normal")
        ax.set_xticks(range(4)); ax.set_xticklabels([c.replace(" + ", "\n+ ") for c in THU_TU], fontsize=9)
        ax.set_ylim(v.values.min() - .01, v.values.max() + .017)
        ax.set_ylabel(f"{chi_so} (cột = trung bình, đường = từng seed)")
        ax.set_title(f"{chi_so}: chênh lệch so với cấu hình liền trước", fontsize=9.8)
    fig.suptitle("Ablation của SV1 (đủ dữ liệu, 30 epoch, 3 seed, tập Validation) — "
                 "chữ đỏ: paired t-test p < 0,05", fontsize=10)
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
    hinh1_unittest(); hinh2_so_do(); hinh3_pilot(R); hinh4_gate(R); hinh5_ablation(); hinh6_trich_gradnorm(cells)
    print("Đã ghi:", sorted(os.listdir(ANH)))
