"""Baseline nên chạy trần 30 hay 50 epoch? — SV2, Tuần 12 (trả lời câu hỏi của SV1 ngày 19/10).

Lượt chạy GK_01 của SV1: bảng RQ1 trần 50 epoch, Ablation trần 30 epoch, cùng patience 10, chọn
checkpoint theo loss tổng trên mẫu benign của Validation. Cấu hình C3 trong Ablation khác MSLG-CAE của
RQ1 ĐÚNG MỘT ĐIỂM là trần epoch (30 so với 50), nên có hai cách đo tác dụng của 20 epoch thêm:

  A. Mô phỏng trên lịch sử từng epoch của lượt 50 epoch: nếu trần là 30 thì quy tắc dừng sớm sẽ giữ
     checkpoint nào, và Val AUROC ở đó kém bao nhiêu so với checkpoint thực tế. Làm được cho cả ba mô
     hình học sâu (MSLG-CAE, LSTM-AE, CNN-AE), 5 split. Chỉ có Val AUROC (lịch sử không có Test).
  B. So trực tiếp trên Test: C3 (30 epoch) với MSLG-CAE (50 epoch) ở 3 split chung, từ điểm thô.
     Kiểm tra trước: 30 epoch đầu của hai lượt phải trùng nhau (cùng seed, cùng cấu hình).

Cách chạy:  python src/python/week12/so_30_50_epoch.py docs/logs/week11/results/sv1_results/results_w11_GK_01
Ghi ra: src/python/week12/ket_qua/so_30_50_epoch.json
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA = os.path.join(HERE, "ket_qua")
os.makedirs(KET_QUA, exist_ok=True)
MO_HINH = {"MSLG-CAE": "mslg_c3_benign", "LSTM-AE": "lstm_ae_benign", "CNN-AE": "cnn_ae_benign"}
SEEDS = [986923, 553058, 217872, 778667, 175094]


def chon_checkpoint(val_total, patience, tran):
    """Mô phỏng dừng sớm theo loss nhỏ nhất (min_delta = 0). Trả về (epoch giữ, epoch dừng), đếm từ 1."""
    tot, giu, cho = np.inf, None, 0
    for e, v in enumerate(val_total[:tran], 1):
        if v < tot:
            tot, giu, cho = v, e, 0
        else:
            cho += 1
            if cho >= patience:
                return giu, e
    return giu, min(tran, len(val_total))


def recall_tai_fpr(y_val, s_val, y_test, s_test, fpr=0.10):
    neg = np.sort(s_val[y_val == 0])
    k = int(np.floor(len(neg) * fpr))
    t = np.nextafter(neg[len(neg) - k - 1], np.inf)
    return float((s_test[y_test == 1] >= t).mean()), float((s_test[y_test == 0] >= t).mean())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    goc = sys.argv[1]
    cfg = json.load(open(os.path.join(goc, "run_config.json"), encoding="utf-8"))
    ket = {"nguon": os.path.basename(os.path.normpath(goc)), "commit": cfg.get("commit"), "A_mo_phong": {}, "B_test": {}}

    # ---------------- A. mô phỏng trần 30 trên lịch sử lượt 50 epoch
    for mo, tien_to in MO_HINH.items():
        pat = cfg["models"][mo]["patience"]
        rows = []
        for s, seed in enumerate(SEEDS, 1):
            h = pd.read_csv(os.path.join(goc, f"{tien_to}_split_{seed}_seed_{seed}_history.csv"))
            vt, au = h["Val Total"].to_numpy(), h["Val AUROC"].to_numpy()
            e50, d50 = chon_checkpoint(vt, pat, 50)
            e30, d30 = chon_checkpoint(vt, pat, 30)
            rows.append({"split": s, "so_epoch_chay": int(len(h)), "epoch_giu_tran50": e50, "dung_tran50": d50,
                         "epoch_giu_tran30": e30, "val_auroc_tran50": float(au[e50 - 1]), "val_auroc_tran30": float(au[e30 - 1]),
                         "val_auroc_cao_nhat": float(au.max()), "epoch_val_auroc_cao_nhat": int(au.argmax() + 1)})
        df = pd.DataFrame(rows)
        d = df["val_auroc_tran50"] - df["val_auroc_tran30"]
        ket["A_mo_phong"][mo] = {"tung_split": rows, "so_split_giu_sau_epoch30": int((df["epoch_giu_tran50"] > 30).sum()),
                                 "delta_val_auroc": float(d.mean()), "delta_val_auroc_min": float(d.min()), "delta_val_auroc_max": float(d.max())}

    # ---------------- B. C3 (30) với MSLG-CAE (50) trên Test, 3 split chung
    trung = []
    for s, seed in enumerate(SEEDS[:3], 1):
        h50 = pd.read_csv(os.path.join(goc, f"mslg_c3_benign_split_{seed}_seed_{seed}_history.csv"))
        h30 = pd.read_csv(glob.glob(os.path.join(goc, f"ab_C3_L_con_split_{seed}_seed_{seed}_history.csv"))[0])
        n = min(len(h30), len(h50), 30)
        trung.append(float(np.abs(h50["Val Total"].to_numpy()[:n] - h30["Val Total"].to_numpy()[:n]).max()))
    rows = []
    for s in (1, 2, 3):
        z50 = np.load(os.path.join(goc, f"raw_scores_split{s}_MSLG-CAE.npz"))
        z30 = np.load(os.path.join(goc, f"raw_scores_ablation_split{s}_ab_C3_L_con.npz"))
        assert (z50["test_ids"] == z30["test_ids"]).all() and (z50["val_ids"] == z30["val_ids"]).all()
        r50, f50 = recall_tai_fpr(z50["y_val"], z50["s_val"], z50["y_test"], z50["s_test"])
        r30, f30 = recall_tai_fpr(z30["y_val"], z30["s_val"], z30["y_test"], z30["s_test"])
        rows.append({"split": s, "auroc_50": float(roc_auc_score(z50["y_test"], z50["s_test"])),
                     "auroc_30": float(roc_auc_score(z30["y_test"], z30["s_test"])), "recall_50": r50, "recall_30": r30,
                     "fpr_50": f50, "fpr_30": f30})
    df = pd.DataFrame(rows)
    ket["B_test"] = {"lech_val_total_30_epoch_dau_toi_da": max(trung), "tung_split": rows}
    for c in ("auroc", "recall"):
        d = df[f"{c}_50"] - df[f"{c}_30"]
        ket["B_test"][c] = {"tran50": float(df[f"{c}_50"].mean()), "tran30": float(df[f"{c}_30"].mean()),
                            "delta": float(d.mean()), "so_split_tang": int((d > 0).sum()),
                            "p_ttest": float(ttest_rel(df[f"{c}_50"], df[f"{c}_30"]).pvalue)}
    with open(os.path.join(KET_QUA, "so_30_50_epoch.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    print(f"Nguồn: {ket['nguon']} | commit {str(ket['commit'])[:7]}")
    print("\n== A. Mô phỏng trần 30 trên lịch sử lượt 50 epoch (chọn theo loss benign, patience 10) ==")
    for mo, k in ket["A_mo_phong"].items():
        print(f"  {mo}: giữ checkpoint sau epoch 30 ở {k['so_split_giu_sau_epoch30']}/5 split | ΔVal AUROC (50 trừ 30) "
              f"trung bình {k['delta_val_auroc']:+.4f} (từ {k['delta_val_auroc_min']:+.4f} tới {k['delta_val_auroc_max']:+.4f})")
        for r in k["tung_split"]:
            print(f"      split {r['split']}: chạy {r['so_epoch_chay']:2d} epoch | trần 50 giữ epoch {r['epoch_giu_tran50']:2d} (Val AUROC {r['val_auroc_tran50']:.4f})"
                  f" | trần 30 giữ epoch {r['epoch_giu_tran30']:2d} ({r['val_auroc_tran30']:.4f}) | Val AUROC cao nhất {r['val_auroc_cao_nhat']:.4f} ở epoch {r['epoch_val_auroc_cao_nhat']}")
    b = ket["B_test"]
    print(f"\n== B. Test: C3 trần 30 với MSLG-CAE trần 50 (3 split chung) — 30 epoch đầu hai lượt lệch Val Total tối đa {b['lech_val_total_30_epoch_dau_toi_da']:.2e} ==")
    for c in ("auroc", "recall"):
        k = b[c]
        print(f"  {c.upper():7s} trần 30 {k['tran30']:.4f} -> trần 50 {k['tran50']:.4f} | chênh {k['delta']:+.4f} ({k['so_split_tang']}/3 tăng) p = {k['p_ttest']:.3f}")
