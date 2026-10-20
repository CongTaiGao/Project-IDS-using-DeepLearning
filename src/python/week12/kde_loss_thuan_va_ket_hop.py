"""RQ3 — mật độ anomaly score: loss thuần với loss kết hợp — SV2, Tuần 12 (kế hoạch xlsx tuần 13, phần SV2).

Kế hoạch: "Vẽ đồ thị phân bố Loss (KDE Plot) so sánh khả năng phân tách Anomaly Score giữa MSE Loss thuần vs
Composite Loss." Loss tái tạo của nhóm là cross-entropy theo ký tự (không phải MSE), nên "loss thuần" ở đây là
L_rec một mình.

Cặp so sánh chính: C2 (MSLG-CAE: đa tỉ lệ + Gate, chỉ L_rec) với C3 (cùng kiến trúc, L_rec + L_con + L_sparse).
Hai cấu hình chỉ khác nhau ở hàm mất mát nên khác biệt về mật độ là do loss. C1 (đa tỉ lệ, không Gate, L_rec) vẽ
kèm để tham khảo. Dữ liệu: điểm thô Ablation của lượt GK_01 (SV1, 19/10, trần 30 epoch, 3 split).

Cách chuẩn hoá điểm, cách đo OVL, ngưỡng T* (FPR <= 10% trên Validation) dùng lại đúng hàm của
src/python/week11/kde_anomaly_score.py.

Cách chạy (từ thư mục gốc repo):
    python src/python/week12/kde_loss_thuan_va_ket_hop.py [thư mục lượt chạy]
Ghi ra: src/python/week12/ket_qua/kde_loss_thuan_va_ket_hop.json, docs/logs/week12/images/sv2_week12_kde_*.png
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week11"))
from kde_anomaly_score import (MAU_ATTACK, MAU_BENIGN, MAU_PAYLOAD, co_payload_theo_id, log_dau,  # noqa: E402
                               mat_do, nguong_fpr)

KET_QUA = os.path.join(HERE, "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week12", "images")
os.makedirs(KET_QUA, exist_ok=True)
os.makedirs(ANH, exist_ok=True)
MAC_DINH = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_01")
CAU_HINH = {"C1 · đa tỉ lệ, L_rec": "ab_C1_Baseline", "C2 · + Gate, L_rec (loss thuần)": "ab_C2_Gate",
            "C3 · + Gate, L_rec + L_con + L_sparse (loss kết hợp)": "ab_C3_L_con"}


def do_mot(z):
    """Chuẩn hoá theo benign Val rồi đo AUROC, OVL, Recall tại T*; trả về cả dữ liệu để vẽ."""
    sv, yv, st, yt = z["s_val"].astype(float), z["y_val"], z["s_test"].astype(float), z["y_test"]
    ben = sv[yv == 0]
    tam, rong = np.median(ben), max(np.subtract(*np.percentile(ben, [75, 25])), 1e-12)
    zt, t_z = (st - tam) / rong, (nguong_fpr(sv, yv) - tam) / rong
    vt, t = log_dau(zt), log_dau(t_z)
    luoi = np.linspace(vt.min(), vt.max(), 800)
    fb, fa = mat_do(vt[yt == 0], luoi), mat_do(vt[yt == 1], luoi)
    so = {"auroc_test": float(roc_auc_score(yt, st)), "ovl_test": float(np.trapezoid(np.minimum(fb, fa), luoi)),
          "recall_tai_fpr10": float((zt[yt == 1] >= t_z).mean()), "fpr_test": float((zt[yt == 0] >= t_z).mean()),
          "trung_vi_z_benign": float(np.median(zt[yt == 0])), "trung_vi_z_attack": float(np.median(zt[yt == 1])),
          "khoang_cach_trung_vi": float(np.median(vt[yt == 1]) - np.median(vt[yt == 0])),
          # vị trí đuôi so với ngưỡng T*, trên thang log: âm là nằm dưới ngưỡng
          "attack_p5_tru_nguong": float(np.percentile(vt[yt == 1], 5) - t),
          "attack_p10_tru_nguong": float(np.percentile(vt[yt == 1], 10) - t),
          "benign_p95_tru_nguong": float(np.percentile(vt[yt == 0], 95) - t)}
    return so, (vt, yt, t, luoi, fb, fa, zt, t_z)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    goc = sys.argv[1] if len(sys.argv) > 1 else MAC_DINH
    ket = {"nguon": os.path.relpath(goc, ROOT).replace("\\", "/"), "cau_hinh": {}, "so_sanh_C2_C3": {}}
    ve = {}
    for ten, tep in CAU_HINH.items():
        rows = []
        for s in (1, 2, 3):
            so, du_lieu = do_mot(np.load(os.path.join(goc, f"raw_scores_ablation_split{s}_{tep}.npz")))
            rows.append({"split": s, **so})
            if s == 1:
                ve[ten] = du_lieu
        tb = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "split"}
        ket["cau_hinh"][ten] = {"tep": tep, "tung_split": rows, "trung_binh": tb}

    c2, c3 = (ket["cau_hinh"][k]["tung_split"] for k in list(CAU_HINH)[1:])
    for k in ("ovl_test", "auroc_test", "recall_tai_fpr10", "khoang_cach_trung_vi",
              "attack_p5_tru_nguong", "attack_p10_tru_nguong", "benign_p95_tru_nguong"):
        a, b = np.array([r[k] for r in c2]), np.array([r[k] for r in c3])
        ket["so_sanh_C2_C3"][k] = {"C2": float(a.mean()), "C3": float(b.mean()), "chenh": float((b - a).mean()),
                                   "so_split_C3_tot_hon": int(((b < a) if k in ("ovl_test", "benign_p95_tru_nguong") else (b > a)).sum()),
                                   "p_ttest": float(ttest_rel(a, b).pvalue)}

    # ---- hình 1: ba cấu hình, split 1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1), sharey=False)
    for ax, (ten, (vt, yt, t, luoi, fb, fa, _, _)) in zip(axes, ve.items()):
        ax.fill_between(luoi, fb, color=MAU_BENIGN, alpha=.35, label="Benign")
        ax.fill_between(luoi, fa, color=MAU_ATTACK, alpha=.35, label="Attack")
        ax.axvline(t, color="#333", lw=1, ls="--", label="T* (FPR ≤ 10%)")
        k = ket["cau_hinh"][ten]["tung_split"][0]
        so = f"AUROC {k['auroc_test']:.4f} · OVL {k['ovl_test']:.3f} · Recall {k['recall_tai_fpr10']:.3f}".replace(".", ",")
        ax.set_title(f"{ten}\n{so}", fontsize=9)
        ax.set_yticks([]); ax.grid(alpha=.25)
        ax.set_xlabel("anomaly score (chuẩn hoá theo benign Val, thang log có dấu)", fontsize=8)
    axes[0].legend(fontsize=8)
    fig.suptitle("RQ3 · Mật độ anomaly score trên Test (split 1, lượt GK_01): loss thuần (C1, C2) và loss kết hợp (C3)",
                 fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week12_kde_loss_thuan_ket_hop.png"), dpi=150); plt.close()

    # ---- hình 2: C2 và C3 tách lớp Normal theo payload (nếu id khớp dữ liệu trên máy)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.0))
        ket["theo_nhom"] = {}
        for ax, ten in zip(axes, list(CAU_HINH)[1:]):
            vt, yt, t, _, _, _, zt, t_z = ve[ten]
            ids = np.load(os.path.join(goc, f"raw_scores_ablation_split1_{CAU_HINH[ten]}.npz"))["test_ids"]
            idx = np.flatnonzero(yt == 0)
            pay = np.zeros(len(yt), bool)
            pay[idx] = co_payload_theo_id(ids[idx], yt[idx])
            luoi = np.linspace(vt.min(), vt.max(), 800)
            ket["theo_nhom"][ten] = {}
            for (nhom, mask), mau in zip({"Normal, URL sạch": (yt == 0) & ~pay, "Normal, URL có payload": (yt == 0) & pay,
                                          "Attack": yt == 1}.items(), (MAU_BENIGN, MAU_PAYLOAD, MAU_ATTACK)):
                ax.fill_between(luoi, mat_do(vt[mask], luoi), color=mau, alpha=.33,
                                label=f"{nhom} (n = {format(int(mask.sum()), ',').replace(',', '.')})")
                ket["theo_nhom"][ten][nhom] = {"n": int(mask.sum()), "trung_vi_z": float(np.median(zt[mask])),
                                               "ti_le_vuot_nguong": float((zt[mask] >= t_z).mean())}
            ax.axvline(t, color="#333", lw=1, ls="--", label="T* (FPR ≤ 10%)")
            ax.set_title(ten, fontsize=9); ax.set_yticks([]); ax.grid(alpha=.25); ax.legend(fontsize=7.5)
            ax.set_xlabel("anomaly score (chuẩn hoá theo benign Val, thang log có dấu)", fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week12_kde_c2_c3_theo_nhom.png"), dpi=150); plt.close()
    except SystemExit as e:
        plt.close("all")
        ket["theo_nhom"] = {"bo_qua": str(e)}

    with open(os.path.join(KET_QUA, "kde_loss_thuan_va_ket_hop.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    print(f"Nguồn: {ket['nguon']} (Test, trung bình 3 split)")
    for ten, k in ket["cau_hinh"].items():
        tb = k["trung_binh"]
        print(f"  {ten:52s} AUROC {tb['auroc_test']:.4f} | OVL {tb['ovl_test']:.3f} | Recall@FPR10 {tb['recall_tai_fpr10']:.4f}"
              f" | trung vị z benign {tb['trung_vi_z_benign']:+.2f} attack {tb['trung_vi_z_attack']:+.2f}")
    print("  C3 so với C2:")
    for k, v in ket["so_sanh_C2_C3"].items():
        print(f"    {k:22s} C2 {v['C2']:.4f} -> C3 {v['C3']:.4f} | chênh {v['chenh']:+.4f} | C3 tốt hơn {v['so_split_C3_tot_hon']}/3 | p = {v['p_ttest']:.3f}")
    for ten, nhom in ket["theo_nhom"].items():
        if isinstance(nhom, dict):
            for n, k in nhom.items():
                print(f"  {ten[:2]} · {n:24s} n={k['n']:6d} | trung vị z {k['trung_vi_z']:+.2f} | vượt ngưỡng {k['ti_le_vuot_nguong']:.3f}")
        else:
            print("  theo nhóm:", nhom)
