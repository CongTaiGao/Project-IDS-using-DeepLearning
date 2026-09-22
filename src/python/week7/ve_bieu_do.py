"""Vẽ hình minh họa cho log/báo cáo Tuần 7 — SV2.

Mọi số đều đọc từ file kết quả, không nhập tay:
    - Hình 1, 2: ket_qua/ket_qua_5split.csv + kiem_dinh_5split.json (trích từ notebook SV1)
    - Hình 3   : ket_qua/theo_loai_tan_cong.csv
    - Hình 4   : ket_qua/doi_chieu_cong_bang.json + ket_qua_5split.csv
    - Hình 5   : ket_qua/if_dac_trung_day_du.json
    - Hình 6   : ket_qua/lstm_rut_gon.json + week6/ket_qua/pilot_check.json

    python src/python/week7/ve_bieu_do.py

Ảnh ghi vào docs/logs/week7/images/.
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
W6 = os.path.join(ROOT, "src", "python", "week6", "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week7", "images")
os.makedirs(ANH, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
XANH, CAM, DO, XAM, LUC, TIM = "#2E5C8A", "#C77A33", "#A83232", "#7A7A7A", "#3E8E5A", "#6A4C93"
MO_HINH = ("MSLG-CAE", "LSTM-AE", "Isolation Forest", "One-Class SVM", "LOF")
MAU = dict(zip(MO_HINH, (XANH, CAM, LUC, XAM, TIM)))


def _doc(ten):
    return json.load(open(os.path.join(KET_QUA, ten), encoding="utf-8"))


def hinh1_tong_quan(df, kd):
    tra = {(r["so_sanh"].split(" - ")[1], r["chi_so"]): r for r in kd["ket_qua"]}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, chi_so in zip(axes, ("F2", "AUROC")):
        for i, ten in enumerate(MO_HINH):
            v = df[df["Model"] == ten].sort_values("Split")[chi_so].to_numpy()
            ax.bar(i, v.mean(), color=MAU[ten], width=.6, alpha=.6)
            ax.scatter(np.full(len(v), i) + np.linspace(-.13, .13, len(v)), v,
                       color="#222", s=16, zorder=3)
            if ten != "MSLG-CAE":
                r = tra[(ten, chi_so)]
                ax.text(i, v.max() + .0016,
                        "Δ {:+.4f}\np = {:.3f}".format(-r["delta"], r["p_paired"]),
                        ha="center", fontsize=8.2,
                        color=DO if r["p_paired"] < .05 else "#333",
                        weight="bold" if r["p_paired"] < .05 else "normal")
        ax.set_xticks(range(len(MO_HINH)))
        ax.set_xticklabels([t.replace(" ", "\n") for t in MO_HINH], fontsize=8.6)
        lo, hi = df[chi_so].min(), df[chi_so].max()
        ax.set_ylim(lo - .006, hi + .014)
        ax.set_ylabel("{} trên tập Test".format(chi_so))
        ax.set_title("{}: cột = trung bình 5 split, chấm = từng split".format(chi_so), fontsize=9.8)
    fig.suptitle("5 shared split — Δ là chênh lệch so với MSLG-CAE (dương = baseline cao hơn), "
                 "p: paired t-test theo split", fontsize=9.8)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week7_tong_quan.png")); plt.close()


def hinh2_mslg_vs_lstm(df, kd):
    tra = {(r["so_sanh"].split(" - ")[1], r["chi_so"]): r for r in kd["ket_qua"]}
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.1))
    for ax, m in zip(axes, ("Precision", "Recall", "F1", "F2")):
        bang = df.pivot(index="Split", columns="Model", values=m)
        for split in bang.index:
            ax.plot([0, 1], [bang.loc[split, "MSLG-CAE"], bang.loc[split, "LSTM-AE"]],
                    "-o", color="#333", lw=.9, ms=4, alpha=.75)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["MSLG-CAE", "LSTM-AE"], fontsize=9)
        ax.set_xlim(-.35, 1.35)
        r = tra[("LSTM-AE", m)]
        ax.set_title("{}\nΔ (LSTM − MSLG) {:+.4f}; hơn {}/5 split\np = {:.3f}".format(
            m, -r["delta"], 5 - r["so_split_MSLG_thang"], r["p_paired"]), fontsize=9)
    fig.suptitle("Từng split: nối MSLG-CAE với LSTM-AE trên cùng một split (tập Test)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week7_mslg_vs_lstm.png")); plt.close()


def hinh3_theo_loai():
    df = pd.read_csv(os.path.join(KET_QUA, "theo_loai_tan_cong.csv"))
    recall = df.pivot(index="Attack", columns="Model", values="Recall")
    std = df.pivot(index="Attack", columns="Model", values="Recall std")
    n = df.groupby("Attack")["N attack"].max().sort_values()
    recall, std = recall.loc[n.index], std.loc[n.index]
    y = np.arange(len(n))
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for ten, lech in (("MSLG-CAE", -.19), ("LSTM-AE", .19)):
        ax.barh(y + lech, recall[ten], height=.36, xerr=std[ten], color=MAU[ten],
                label=ten, capsize=2.5, alpha=.9)
    ax.set_yticks(y)
    ax.set_yticklabels(["{}\n(n≈{:,})".format(a.split(" - ")[-1], int(v)).replace(",", ".")
                        for a, v in n.items()], fontsize=8.4)
    ax.set_xlim(.6, 1.02); ax.set_xlabel("Recall trên tập Test (trung bình 5 split)")
    ax.set_title("Recall theo loại tấn công — MSLG-CAE so với LSTM-AE", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week7_theo_loai.png")); plt.close()


def hinh4_chi_phi(df):
    cp = _doc("doi_chieu_cong_bang.json")
    ten_hai = ("MSLG-CAE", "LSTM-AE")
    f2 = {t: df[df["Model"] == t]["F2"].mean() for t in ten_hai}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for ax, (khoa, nhan, don_vi, he_so) in zip(axes, (
            ("tong_tham_so", "Số tham số", "", 1),
            ("giay_moi_buoc_cpu", "Thời gian một bước huấn luyện (CPU, batch 64)", " ms", 1000))):
        cao = [cp[t][khoa] * he_so for t in ten_hai]
        for i, t in enumerate(ten_hai):
            ax.bar(i, cao[i], color=MAU[t], width=.55)
            ax.text(i, cao[i], "{:,.0f}{}".format(cao[i], don_vi).replace(",", "."),
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["{}\nF2 = {:.4f}".format(t, f2[t]) for t in ten_hai], fontsize=9)
        ax.set_title(nhan, fontsize=9.8); ax.set_ylim(0, max(cao) * 1.25)
    fig.suptitle("Chi phí hai mô hình học sâu (F2 lấy từ 5 split trên tập Test)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week7_chi_phi.png")); plt.close()


def hinh5_if_dac_trung():
    df = pd.DataFrame(_doc("if_dac_trung_day_du.json")["ket_qua"])
    muc = list(dict.fromkeys(df["muc_dac_trung"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    tb = [df[df["muc_dac_trung"] == m]["AUROC"].mean() for m in muc]
    sd = [df[df["muc_dac_trung"] == m]["AUROC"].std(ddof=1) for m in muc]
    ax1.bar(range(len(muc)), tb, yerr=sd, capsize=4,
            color=[XAM, XANH, LUC, CAM][:len(muc)], width=.6)
    for i, m in enumerate(muc):
        v = df[df["muc_dac_trung"] == m]
        ax1.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v["AUROC"],
                    color="#222", s=14, zorder=3)
        ax1.text(i, tb[i] + sd[i] + .016, "{:.4f}\n{} chiều".format(tb[i], int(v["so_chieu"].iloc[0])),
                 ha="center", fontsize=8.4)
    ax1.set_xticks(range(len(muc)))
    ax1.set_xticklabels([m.replace(" (", "\n(") for m in muc], fontsize=8.2)
    ax1.set_ylabel("AUROC (Validation con 15.000 mẫu)")
    ax1.set_ylim(min(tb) - .06, max(tb) + .10)
    ax1.set_title("Isolation Forest: AUROC theo mức đặc trưng (5 seed)", fontsize=9.8)

    cuoi = df[df["muc_dac_trung"] == muc[-1]]
    ax2.bar(range(len(cuoi)), cuoi["FPR_tai_dinh"], color=CAM, width=.55, alpha=.85,
            label="FPR tại ngưỡng tối đa F2")
    for i, (_, r) in enumerate(cuoi.iterrows()):
        ax2.vlines(i, r["FPR_thap_nhat_trong_vung"], r["FPR_cao_nhat_trong_vung"],
                   color=DO, lw=2.4, zorder=3)
    ax2.vlines([], [], [], color=DO, lw=2.4, label="dải FPR khi F2 chỉ giảm ≤ 0,001")
    ax2.set_xticks(range(len(cuoi)))
    ax2.set_xticklabels(["seed\n{}".format(s) for s in cuoi["seed"]], fontsize=8.4)
    ax2.set_ylabel("FPR"); ax2.set_ylim(0, 1.05)
    ax2.set_title("Vùng phẳng của F2: ngưỡng xê dịch nhiều mà F2 gần như không đổi",
                  fontsize=9.8)
    ax2.legend(fontsize=8.2, loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week7_if_dac_trung.png")); plt.close()


def hinh6_lstm_rut_gon():
    lstm = pd.DataFrame(_doc("lstm_rut_gon.json"))
    pilot = pd.DataFrame(json.load(open(os.path.join(W6, "pilot_check.json"), encoding="utf-8")))
    c2 = pilot[pilot["cau_hinh"] == "C2"]
    seeds = sorted(set(lstm["seed"]) & set(c2.dropna(subset=["F2_tai_T_F2"])["seed"]))
    mslg = c2[c2["seed"].isin(seeds)].sort_values("seed")
    lstm = lstm[lstm["seed"].isin(seeds)].sort_values("seed")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
    for ax, (khoa, nhan) in zip(axes, (("AUROC", "AUROC"), ("F1", "F1 (T* tối đa F1)"),
                                       ("F2_tai_T_F2", "F2 (T* tối đa F2)"))):
        for s in seeds:
            a = float(mslg[mslg["seed"] == s][khoa].iloc[0])
            b = float(lstm[lstm["seed"] == s][khoa].iloc[0])
            ax.plot([0, 1], [a, b], "-o", color="#333", lw=.9, ms=4, alpha=.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["MSLG-CAE\n(C2, Tuần 6)", "LSTM-AE"], fontsize=8.6)
        ax.set_xlim(-.35, 1.35)
        d = float(lstm[khoa].mean() - mslg[khoa].mean())
        ax.set_title("{}\nΔ (LSTM − MSLG) = {:+.4f}".format(nhan, d), fontsize=9.2)
    fig.suptitle("Quy mô rút gọn, đúng giao thức PILOT Tuần 6 (15.000 mẫu, 3 epoch, "
                 "{} seed, cùng hàm chấm điểm)".format(len(seeds)), fontsize=9.8)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week7_lstm_rut_gon.png")); plt.close()


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(KET_QUA, "ket_qua_5split.csv"))
    df = df[df["Tập"] == "Test"]
    kd = _doc("kiem_dinh_5split.json")
    hinh1_tong_quan(df, kd); hinh2_mslg_vs_lstm(df, kd); hinh3_theo_loai(); hinh4_chi_phi(df)
    for ten, ham in (("if_dac_trung_day_du.json", hinh5_if_dac_trung),
                     ("lstm_rut_gon.json", hinh6_lstm_rut_gon)):
        if os.path.exists(os.path.join(KET_QUA, ten)):
            ham()
        else:
            print("Bỏ qua {}: chưa có {}".format(ham.__name__, ten))
    print("Đã ghi:", sorted(os.listdir(ANH)))
