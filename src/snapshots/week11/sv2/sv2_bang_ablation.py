"""[BẢN LÀM TRƯỚC — nhánh test] Bảng Ablation hoàn chỉnh cho RQ2 và kết luận H1/H2 — SV2, Tuần 11.

Kế hoạch Tuần 11: "Bảng Ablation BẮT BUỘC có cột riêng Precision, Recall, F1, F2 cho mỗi cấu hình ...
kèm 1-2 câu kết luận rõ ràng về H1/H2 dù kết quả đúng hay không đúng như giả thuyết."

ĐẦU VÀO (nhánh main): src/python/week10/ket_qua/srbh_ablation.csv và csic_ablation.csv — số trích từ
notebook của SV1 (SR-BH: lượt 9/10, commit 2e50be7; CSIC 2010: nhánh test, commit 5fd02f9).
Khi SV1 đẩy file ablation_results.csv thật thì trỏ sang file đó (cùng tên cột).

SẢN PHẨM (ghi cạnh file này):
  ket_qua/bang_ablation.json    mọi con số
  bang_ablation.md              bảng mean ± std cho Validation và Test + kết luận H1/H2
  bang_ablation.tex             bảng LaTeX (tập Test) để đưa vào Chương 4
  images/sv2_week11_ablation.png

Quy tắc kết luận được viết thành code để không phụ thuộc cảm tính:
  H1 ("Gate làm giảm Recall dù Precision có thể tăng") được ủng hộ khi ΔRecall(C2 - C1) < 0 với p < 0,05.
  H2 ("L_con bù lại") chỉ có nghĩa khi H1 xảy ra; ngoài ra báo cáo tác dụng trực tiếp của L_con (C3 - C2).

Cách chạy (từ thư mục gốc của checkout main):  python src/snapshots/week11/sv2/sv2_bang_ablation.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA, ANH = os.path.join(HERE, "ket_qua"), os.path.join(HERE, "images")
os.makedirs(KET_QUA, exist_ok=True); os.makedirs(ANH, exist_ok=True)


def tim_goc():
    if os.environ.get("IDS_ROOT"):
        return os.environ["IDS_ROOT"]
    d = HERE
    for _ in range(8):
        if os.path.isfile(os.path.join(d, "src", "python", "week10", "ket_qua", "srbh_ablation.csv")):
            return d
        d = os.path.dirname(d)
    raise SystemExit("Không thấy src/python/week10/ket_qua/srbh_ablation.csv — chạy từ checkout main, hoặc đặt IDS_ROOT.")


ROOT = tim_goc()
NGUON = os.path.join(ROOT, "src", "python", "week10", "ket_qua")
CAU_HINH = ["CNN-AE", "CNN-AE + Gate + L_con", "C1 Baseline", "C2 + Gate", "C3 + L_con", "C4 + Adaptive"]
MO_TA = {"CNN-AE": "một tỉ lệ", "CNN-AE + Gate + L_con": "một tỉ lệ + Gate + L_con",
         "C1 Baseline": "đa tỉ lệ (Cấu hình 1)", "C2 + Gate": "+ Gate (Cấu hình 2)",
         "C3 + L_con": "+ L_con (Cấu hình 3)", "C4 + Adaptive": "+ Adaptive (Cấu hình 4)"}
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
BUOC = [("Multi-Scale (mức nền)", "C1 Baseline", "CNN-AE"),
        ("Multi-Scale (mức đầy đủ)", "C3 + L_con", "CNN-AE + Gate + L_con"),
        ("Gate", "C2 + Gate", "C1 Baseline"),
        ("L_con", "C3 + L_con", "C2 + Gate"),
        ("Gate + L_con trên một tỉ lệ", "CNN-AE + Gate + L_con", "CNN-AE"),
        ("Adaptive", "C4 + Adaptive", "C3 + L_con")]

so = lambda v, n=4: f"{v:.{n}f}".replace(".", ",")
dau = lambda v, n=4: f"{v:+.{n}f}".replace(".", ",").replace("-", "−")


def p_(p, n=3):
    return "< " + so(10 ** -n, n) if p < 10 ** -n else so(p, n)


def ghep_cap(df, co, khong, c):
    a = df[df["Cấu hình"] == co].set_index("Split")[c].sort_index()
    b = df[df["Cấu hình"] == khong].set_index("Split")[c].sort_index()
    d = (a - b).to_numpy()
    return {"delta": float(d.mean()), "so_split_tang": int((d > 0).sum()), "n": int(len(d)),
            "p_ttest": 1.0 if np.allclose(d, 0) else float(ttest_rel(a, b).pvalue)}


def phan_tich(csv, chi_so=CHI_SO):
    df = pd.read_csv(csv)
    ket = {"n_split": int(df["Split"].nunique()), "bang": {}, "buoc": {}}
    for tap in ("Validation", "Test"):
        x = df[df["Tập"] == tap]
        ket["bang"][tap] = {c: {"so_tham_so": int(x[x["Cấu hình"] == c]["Số tham số"].iloc[0]),
                                "thoi_gian_s": float(x[x["Cấu hình"] == c]["Thời gian huấn luyện (s)"].mean()),
                                **{m: {"mean": float(x[x["Cấu hình"] == c][m].mean()),
                                       "std": float(x[x["Cấu hình"] == c][m].std(ddof=1))} for m in chi_so}}
                            for c in CAU_HINH}
        ket["buoc"][tap] = {ten: {m: ghep_cap(x, co, khong, m) for m in chi_so} for ten, co, khong in BUOC}
    return ket


def ket_luan_h1_h2(buoc):
    g, l = buoc["Gate"], buoc["L_con"]
    h1 = g["Recall"]["delta"] < 0 and g["Recall"]["p_ttest"] < .05
    cau_h1 = ("H1 — Gate tạo trade-off (Recall giảm dù Precision có thể tăng): **{}**. Thêm Gate, Recall đổi {} "
              "({}/{} split tăng, p = {}) và Precision đổi {} (p = {}).").format(
        "dữ liệu ủng hộ" if h1 else "dữ liệu KHÔNG ủng hộ", dau(g["Recall"]["delta"]), g["Recall"]["so_split_tang"],
        g["Recall"]["n"], p_(g["Recall"]["p_ttest"]), dau(g["Precision"]["delta"]), p_(g["Precision"]["p_ttest"]))
    y_nghia = l["Recall"]["p_ttest"] < .05
    cau_h2 = ("H2 — L_con bù lại trade-off ở H1: {}. Thêm L_con, Recall đổi {} ({}/{} split tăng, p = {}), "
              "Precision đổi {} (p = {}), AUROC đổi {} (p = {}).").format(
        "**đúng như giả thuyết**" if h1 and y_nghia and l["Recall"]["delta"] > 0 else
        ("**phát biểu gốc không còn đối tượng vì H1 không xảy ra**; tác dụng đo được của L_con là tăng Recall "
         "ở cùng mức báo động giả" if y_nghia and l["Recall"]["delta"] > 0 else "**dữ liệu không ủng hộ**"),
        dau(l["Recall"]["delta"]), l["Recall"]["so_split_tang"], l["Recall"]["n"], p_(l["Recall"]["p_ttest"]),
        dau(l["Precision"]["delta"]), p_(l["Precision"]["p_ttest"]), dau(l["AUROC"]["delta"]), p_(l["AUROC"]["p_ttest"]))
    return {"H1_duoc_ung_ho": bool(h1), "H1": cau_h1, "H2": cau_h2}


def viet_md(srbh, csic, kl):
    ms = lambda b, c, m: "{} ± {}".format(so(b[c][m]["mean"]), so(b[c][m]["std"]))
    L = ["# Bảng Ablation cho RQ2 — bản làm trước Tuần 11 (SV2)", "",
         "> Bản nháp trên nhánh `test`. Số trích từ output notebook của SV1 (SR-BH: lượt 9/10, commit `2e50be7`), "
         "{} split, 30 epoch, T\\* = F1 lớn nhất với FPR ≤ 10% chốt trên Validation.".format(srbh["n_split"]), ""]
    for tap in ("Test", "Validation"):
        b = srbh["bang"][tap]
        L += [f"## SR-BH 2020 — tập {tap} (mean ± std)", "",
              "| Cấu hình | Số tham số | Precision | Recall | F1 | F2 | AUROC | AUPRC | FPR |",
              "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for c in CAU_HINH:
            L.append("| {} — {} | {} | {} |".format(c, MO_TA[c], f"{b[c]['so_tham_so']:,}".replace(",", "."),
                                                 " | ".join(ms(b, c, m) for m in CHI_SO)))
        L.append("")
    L += ["## Đóng góp từng thành phần trên Test (ghép cặp theo split)", "",
          "| Thành phần | ΔPrecision | ΔRecall | ΔF1 | ΔF2 | ΔAUROC |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    o = lambda k: "{} ({}/{}), p = {}".format(dau(k["delta"]), k["so_split_tang"], k["n"], p_(k["p_ttest"]))
    for ten, _, _ in BUOC:
        k = srbh["buoc"]["Test"][ten]
        L.append("| {} | {} |".format(ten, " | ".join(o(k[m]) for m in ("Precision", "Recall", "F1", "F2", "AUROC"))))
    L += ["", "## Kết luận hai giả thuyết", "", "- " + kl["H1"], "- " + kl["H2"], "",
          "## Bộ dữ liệu thứ hai (CSIC 2010) — chỉ AUROC", "",
          "Notebook CSIC 2010 còn chốt ngưỡng kiểu cũ nên chỉ so AUROC (không phụ thuộc ngưỡng).", "",
          "| Thành phần | ΔAUROC trên SR-BH | ΔAUROC trên CSIC 2010 |", "| :--- | :---: | :---: |"]
    for ten, _, _ in BUOC:
        L.append("| {} | {} | {} |".format(ten, o(srbh["buoc"]["Test"][ten]["AUROC"]), o(csic["buoc"]["Test"][ten]["AUROC"])))
    with open(os.path.join(HERE, "bang_ablation.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def viet_tex(srbh):
    b = srbh["bang"]["Test"]
    tot = {m: max(CAU_HINH, key=lambda c: b[c][m]["mean"]) for m in ("Precision", "Recall", "F1", "F2", "AUROC")}

    def o(c, m):
        t = "{} $\\pm$ {}".format(so(b[c][m]["mean"]), so(b[c][m]["std"]))
        return "\\textbf{" + t + "}" if tot[m] == c else t
    L = ["% Sinh tự động bởi sv2_bang_ablation.py — không sửa tay", "\\begin{table}[htbp]", "\\centering",
         "\\caption{Kết quả Ablation trên tập Test của SR-BH 2020 (mean $\\pm$ std qua %d split; "
         "$T^*$ chốt trên Validation với FPR $\\leq$ 10\\%%)}" % srbh["n_split"],
         "\\label{tab:ablation}", "\\small", "\\begin{tabular}{lrccccc}", "\\hline",
         "Cấu hình & Tham số & Precision & Recall & F1 & F2 & AUROC \\\\", "\\hline"]
    for c in CAU_HINH:
        L.append("{} & {} & {} \\\\".format(c.replace("_", "\\_"), f"{b[c]['so_tham_so']:,}".replace(",", "."),
                                           " & ".join(o(c, m) for m in ("Precision", "Recall", "F1", "F2", "AUROC"))))
    L += ["\\hline", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(HERE, "bang_ablation.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def ve(srbh):
    b = srbh["bang"]["Test"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=False)
    mau = ["#9FBFA8", "#3E8E5A", "#A9C1DB", "#7A9CC6", "#2E5C8A", "#C77A33"]
    for ax, m in zip(axes, ("Precision", "Recall", "F1", "AUROC")):
        v = [b[c][m]["mean"] for c in CAU_HINH]; e = [b[c][m]["std"] for c in CAU_HINH]
        ax.bar(range(len(CAU_HINH)), v, yerr=e, color=mau, capsize=3, error_kw={"lw": .9})
        for i, vi in enumerate(v):
            ax.text(i, vi + e[i] + max(e) * .25, so(vi, 3), ha="center", fontsize=7.6)
        ax.set_xticks(range(len(CAU_HINH)))
        ax.set_xticklabels(["CNN-AE", "CNN-AE\n+Gate\n+L_con", "C1", "C2\n+Gate", "C3\n+L_con", "C4\n+Adapt."], fontsize=7.8)
        lo = min(v) - max(e) * 4
        ax.set_ylim(lo, max(v) + max(e) * 4); ax.set_title(m, fontsize=10); ax.grid(axis="x", alpha=0)
    fig.suptitle("Ablation trên Test của SR-BH (mean ± std, {} split): Precision gần như không đổi, khác biệt nằm ở Recall".format(srbh["n_split"]), fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week11_ablation.png"), dpi=150); plt.close()


if __name__ == "__main__":
    srbh = phan_tich(os.path.join(NGUON, "srbh_ablation.csv"))
    csic = phan_tich(os.path.join(NGUON, "csic_ablation.csv"), chi_so=["AUROC", "AUPRC"])
    kl = ket_luan_h1_h2(srbh["buoc"]["Test"])
    with open(os.path.join(KET_QUA, "bang_ablation.json"), "w", encoding="utf-8") as f:
        json.dump({"srbh": srbh, "csic": csic, "ket_luan": kl}, f, ensure_ascii=False, indent=1)
    viet_md(srbh, csic, kl); viet_tex(srbh); ve(srbh)

    print(f"SR-BH: {srbh['n_split']} split x {len(CAU_HINH)} cấu hình = {srbh['n_split'] * len(CAU_HINH)} lượt huấn luyện (kế hoạch yêu cầu 12)")
    b = srbh["bang"]["Test"]
    for c in CAU_HINH:
        print(f"  {c:22s} " + "  ".join(f"{m} {b[c][m]['mean']:.4f}±{b[c][m]['std']:.4f}" for m in ("Precision", "Recall", "F1", "F2", "AUROC")))
    print("\n" + kl["H1"].replace("**", "") + "\n" + kl["H2"].replace("**", ""))
    print("\nĐã ghi: bang_ablation.md, bang_ablation.tex, ket_qua/bang_ablation.json, images/sv2_week11_ablation.png")
