"""Kết quả ba phương pháp đối chứng học một lớp (Deep SVDD, MemAE, NeuTraL AD) — SV2, Tuần 12.

Nguồn:
  - docs/logs/week12/results/sv1_results/SOTA_SV2_MemAE_DeepSVDD_5seeds, SOTA_SV2_NeuTraLAD_5seeds: lượt GPU của SV1
    (RTX 4060 Laptop, 23–24/10/2026), code sv2_sota_mo_hinh.py / sv2_neutral_ad.py (nhánh test), đủ 5 split.
  - docs/logs/week11/results/sv1_results/results_w11_GK_02: lượt chính thức của 6 mô hình (MSLG-CAE để kiểm định).
  - docs/logs/week12/results/sv2_results/neutral_ad_colab_kiem_tra: hai lượt kiểm tra 2 epoch trên Colab (T4, split 1)
    của NeuTraL AD "residual" (cấu hình cũ) và "mul" (config_characters.yml của paper), kèm số đo chẩn đoán.

Tính:
  - Bảng Validation/Test (mean ± std, 5 split) của ba phương pháp, cùng cách tính với bang_rq1.py.
  - Kiểm tra cùng mẫu: nhãn y_val, y_test và ID mẫu giống nhau giữa các mô hình ở từng split.
  - Paired t-test MSLG-CAE với từng phương pháp (Recall, F1, AUROC trên Test), ghép theo split seed. Hiệu chỉnh Holm
    trên họ 8 phép so sánh mỗi chỉ số (5 mô hình ở Bảng 4.10 + 3 phương pháp đối chứng); in thêm họ 5 cũ để đối chiếu.
  - Chẩn đoán MemAE (loss benign của Validation theo split) và NeuTraL AD (khoảng cách tới đáy lý thuyết DCL, tỉ lệ điểm
    sát đáy theo lớp, số đo phụ thuộc đầu vào từ hai lượt Colab).

Cách chạy (từ thư mục gốc repo):  python src/python/week12/doi_chung_sota.py
Ghi ra: src/python/week12/ket_qua/doi_chung_sota.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from hieu_chinh_holm import holm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
W12 = os.path.join(ROOT, "docs", "logs", "week12", "results")
NGUON = {"Deep SVDD": os.path.join(W12, "sv1_results", "SOTA_SV2_MemAE_DeepSVDD_5seeds"),
         "MemAE": os.path.join(W12, "sv1_results", "SOTA_SV2_MemAE_DeepSVDD_5seeds"),
         "NeuTraL AD": os.path.join(W12, "sv1_results", "SOTA_SV2_NeuTraLAD_5seeds")}
GK02 = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_02")
COLAB = os.path.join(W12, "sv2_results", "neutral_ad_colab_kiem_tra")
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
SAT_DAY = 1e-3  # điểm cách đáy lý thuyết DCL dưới mức này coi là "sát đáy"


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.concat([pd.read_csv(os.path.join(NGUON[m], "sota_results.csv")).query("Model == @m") for m in NGUON])
    gk = pd.read_csv(os.path.join(GK02, "five_seed_results.csv"))
    ket = {"nguon": {m: rel(p) for m, p in NGUON.items()} | {"MSLG-CAE": rel(GK02), "colab": rel(COLAB)},
           "bang": {}, "kiem_dinh_test": {}, "holm_8": {}, "holm_5_cu": {}, "chi_phi": {}, "theo_split": {}}

    # ---- Bảng Validation/Test
    for tap in ("Validation", "Test"):
        x = df[df["Tập"] == tap]
        ket["bang"][tap] = {m: {c: {"mean": float(g[c].mean()), "std": float(g[c].std(ddof=1))} for c in CHI_SO}
                            for m, g in x.groupby("Model")}

    # ---- Cùng mẫu giữa các mô hình (ID và nhãn) ở từng split
    so_mau = {}
    for s in range(1, 6):
        goc = None
        for m, p in NGUON.items():
            z = np.load(os.path.join(p, f"raw_scores_split{s}_{m.replace(' ', '_')}.npz"))
            khoa = (z["val_ids"].tobytes(), z["test_ids"].tobytes(), z["y_val"].tobytes(), z["y_test"].tobytes())
            goc = goc or khoa
            assert khoa == goc, f"split {s}: {m} khác mẫu"
            assert not (np.isnan(z["s_val"]).any() or np.isnan(z["s_test"]).any()), f"NaN ở {m} split {s}"
        so_mau[s] = {"val": len(z["y_val"]), "test": len(z["y_test"])}
    ket["so_mau"] = so_mau

    # ---- Kiểm định MSLG-CAE trừ từng phương pháp (Test), ghép theo split seed
    t_gk = gk[gk["Tập"] == "Test"]
    t_sota = df[df["Tập"] == "Test"]
    rq1 = json.load(open(os.path.join(HERE, "ket_qua", "bang_rq1.json"), encoding="utf-8"))["kiem_dinh_test"]
    for c in ("Recall", "F1", "AUROC"):
        mslg = t_gk[t_gk["Model"] == "MSLG-CAE"].set_index("Split Seed")[c]
        ket["kiem_dinh_test"][c] = {}
        for m in NGUON:
            b = t_sota[t_sota["Model"] == m].set_index("Split Seed")[c].reindex(mslg.index)
            assert b.notna().all()
            d = mslg - b
            ket["kiem_dinh_test"][c][m] = {"chenh": float(d.mean()), "so_split_mslg_cao_hon": int((d > 0).sum()),
                                           "n": int(len(d)), "p_ttest": float(ttest_rel(mslg, b).pvalue)}
        goc = {m: v["p_ttest"] for m, v in rq1[c].items()} | {m: v["p_ttest"] for m, v in ket["kiem_dinh_test"][c].items()}
        hc = holm(goc)
        ket["holm_8"][c] = {m: {"p_goc": goc[m], "p_holm": hc[m]} for m in goc}
        cu = holm({m: v["p_ttest"] for m, v in rq1[c].items()})
        ket["holm_5_cu"][c] = cu

    # ---- Chi phí, theo split
    g = t_gk[t_gk["Model"] == "MSLG-CAE"]
    ket["mslg_chi_phi"] = {"params": float(g["Số tham số"].mean()), "train_s": float(g["Thời gian huấn luyện (s)"].mean())}
    ket["cnn_ae_auroc_theo_split"] = {int(r["Split"]): float(r["AUROC"]) for _, r in t_gk[t_gk["Model"] == "CNN-AE"].iterrows()}
    for m, g in t_sota.groupby("Model"):
        ket["chi_phi"][m] = {"train_s_mean": float(g["Train Seconds"].mean()), "train_s_std": float(g["Train Seconds"].std()),
                             "params_min": int(g["Params"].min()), "params_max": int(g["Params"].max()),
                             "epoch_chon": g.sort_values("Split")["Selected Epoch"].astype(int).tolist()}
        ket["theo_split"][m] = {}
        for _, r in g.sort_values("Split").iterrows():
            s = int(r["Split"])
            h = pd.read_csv(os.path.join(NGUON[m], f"history_split{s}_{m.replace(' ', '_')}.csv"))
            if "Giai đoạn" in h:
                h = h[h["Giai đoạn"] == m]
            ket["theo_split"][m][s] = {"Recall": float(r["Recall"]), "AUROC": float(r["AUROC"]), "F1": float(r["F1"]),
                                       "epoch_chon": int(r["Selected Epoch"]),
                                       "val_loss_epoch1": float(h["Val loss benign"].iloc[0]),
                                       "val_loss_tot_nhat": float(h["Val loss benign"].min())}

    # ---- NeuTraL AD: đáy lý thuyết DCL và tỉ lệ điểm sát đáy
    colab = {k: json.load(open(os.path.join(COLAB, k, f), encoding="utf-8")) for k, f in
             (("kiem_tra_residual", "tom_tat_split1_NeuTraL_AD.json"), ("kiem_tra_nhanh", "tom_tat_split1_NeuTraL_AD_mul.json"))}
    day = colab["kiem_tra_residual"]["dcl_day_ly_thuyet"]
    sat = {"benign": [], "tan_cong": []}
    for s in range(1, 6):
        z = np.load(os.path.join(NGUON["NeuTraL AD"], f"raw_scores_split{s}_NeuTraL_AD.npz"))
        for ten, lop in (("benign", 0), ("tan_cong", 1)):
            sat[ten].append(float(np.mean(z["s_test"][z["y_test"] == lop] - day < SAT_DAY)))
    ket["neutral"] = {"dcl_day_residual": day, "dcl_day_mul": colab["kiem_tra_nhanh"]["dcl_day_ly_thuyet"],
                      "nguong_sat_day": SAT_DAY, "ti_le_sat_day_test": sat,
                      "colab": {("residual" if k == "kiem_tra_residual" else "mul"): {
                          "cau_hinh": v["cau_hinh"], "gpu": v["gpu"],
                          "lich_su": pd.read_csv(os.path.join(COLAB, k, f"history_split1_NeuTraL_AD{'' if k == 'kiem_tra_residual' else '_mul'}.csv")).to_dict("records"),
                          "chan_doan": v["chan_doan_val_benign"],
                          "test": {c: v["ket_qua"][1][c] for c in ("Recall", "AUROC", "FPR")}} for k, v in colab.items()}}

    with open(os.path.join(HERE, "ket_qua", "doi_chung_sota.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    # ---- In tóm tắt
    for tap in ("Validation", "Test"):
        print(f"== {tap}")
        for m, k in ket["bang"][tap].items():
            print(f"  {m:11s} " + " | ".join(f"{c} {k[c]['mean']:.4f}±{k[c]['std']:.4f}" for c in CHI_SO))
    for c in ("Recall", "F1", "AUROC"):
        print(f"== {c}: MSLG-CAE trừ đối chứng | p gốc -> Holm 8 (Holm 5 cũ)")
        for m, v in ket["holm_8"][c].items():
            k = ket["kiem_dinh_test"][c].get(m) or rq1[c][m]
            cu = ket["holm_5_cu"][c].get(m)
            print(f"  {m:17s} {k['chenh']:+.4f} ({k['so_split_mslg_cao_hon']}/5) p {v['p_goc']:.4f} -> {v['p_holm']:.4f}"
                  + (f" ({cu:.4f})" if cu is not None else ""))
    for m, v in ket["theo_split"].items():
        print(f"== {m}: " + " | ".join(f"s{s} R {x['Recall']:.3f} AUROC {x['AUROC']:.3f} ep {x['epoch_chon']} "
                                        f"val {x['val_loss_epoch1']:.4f}->{x['val_loss_tot_nhat']:.4f}" for s, x in v.items()))
    print("== chi phí", json.dumps(ket["chi_phi"], ensure_ascii=False))
    print(f"== NeuTraL: đáy {day:.6f}; sát đáy benign {np.round(sat['benign'], 3)} tấn công {np.round(sat['tan_cong'], 3)}")
