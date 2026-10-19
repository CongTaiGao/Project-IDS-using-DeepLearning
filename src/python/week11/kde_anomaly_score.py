"""Biểu đồ mật độ anomaly score cho RQ3 — SV2, Tuần 11 (kế hoạch: Tuần 13, nay là yêu cầu chính thức).

Mô tả đề tài chính thức: RQ3 hỏi "biểu diễn trong không gian ẩn và PHÂN BỐ ANOMALY SCORE thể hiện khả năng
phân tách truy vấn bình thường với truy vấn tấn công ra sao", khảo sát bằng "biểu đồ giảm chiều và biểu đồ
mật độ". Phần giảm chiều (t-SNE) do SV1 làm; script này làm phần mật độ.

Script vẽ, với mỗi mô hình, mật độ (KDE) của anomaly score trên tập Test, tách theo nhãn, và đo mức tách:
  - AUROC                                   (không phụ thuộc ngưỡng)
  - Hệ số chồng lấn OVL = tích phân min(f_benign, f_attack)   (0 = tách hẳn, 1 = trùng hoàn toàn)
  - Recall tại ngưỡng T* chốt trên Validation với FPR <= 10%   (vẽ thành vạch dọc)

Vì mỗi mô hình có thang điểm riêng và phần đuôi rất dài (LOF có điểm tới 1e13), điểm được đưa về:
    z = (s - trung vị benign Val) / IQR benign Val,   rồi   v = sign(z) * log(1 + |z|)
Cả hai bước đều đơn điệu nên không đổi AUROC hay Recall; OVL về lý thuyết cũng bất biến với biến đổi
đơn điệu, còn trên thực tế ước lượng KDE trên thang log ổn định hơn nhiều so với thang gốc.

Thêm một hình riêng cho mô hình đề xuất, tách lớp Normal làm hai nhóm theo việc URL có chứa payload tấn
công hay không (xem phát hiện ở nhánh test, src/snapshots/week12/sv2/README.md), để thấy nhóm
"Normal có payload" nằm ở đâu trên trục anomaly score.

ĐẦU VÀO: một thư mục điểm thô raw_scores_split{n}_{mô hình}.npz (mặc định: kịch bản 2 của SV1 — bỏ
fine-tune, gần mô tả chính thức nhất). Khi có lượt chạy chốt thì truyền thư mục đó vào.
GIỚI HẠN HIỆN TẠI: kế hoạch muốn so "MSE thuần" với "Composite Loss" (C1 và C3 của Ablation), nhưng điểm
thô của các cấu hình Ablation chưa được lưu. Tạm dùng CNN-AE (chỉ loss tái tạo) đặt cạnh MSLG-CAE (loss kết
hợp); hai mô hình còn khác nhau ở đa tỉ lệ và gate, nhưng Ablation cho thấy hai thành phần đó gần như không
đóng góp. Quy trình chốt đã yêu cầu lưu điểm thô Ablation để thay thế.

Cách chạy (từ thư mục gốc repo):
    python src/python/week11/kde_anomaly_score.py [thư mục điểm thô] [split]
Ghi ra: src/python/week11/ket_qua/kde_anomaly_score.json, docs/logs/week11/images/sv2_week11_kde*.png
"""

import glob
import json
import os
import re
import sys
from urllib.parse import unquote_plus

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week11", "images")
os.makedirs(KET_QUA, exist_ok=True)
os.makedirs(ANH, exist_ok=True)

MAC_DINH = os.path.join(ROOT, "docs", "logs", "week10", "results", "sv1_results", "sv1_case02_results")
THU_TU = ["MSLG-CAE", "LSTM-AE", "CNN-AE", "Isolation_Forest", "One-Class_SVM", "LOF"]
MAU_BENIGN, MAU_ATTACK, MAU_PAYLOAD = "#2E5C8A", "#C0392B", "#C77A33"
# Cùng bộ chữ ký thận trọng với src/snapshots/week12/sv2/sv2_phan_tich_fp_fn.py (nhánh test)
PAYLOAD = re.compile(
    r"/etc/passwd|\bcat\s+/|[;|&`]\s*sleep\s+\d|\bsleep\s*\(\s*\d|\bwaitfor\s+delay|%systemroot%|win\.ini|"
    r"union\s+(all\s+)?select|\bselect\b.+\bfrom\b|pg_sleep|benchmark\s*\(|information_schema|"
    r"\bcase\s+when\b|randomblob|"
    r"<\s*script|javascript:|onerror\s*=|alert\s*\(|<\?php|\$\{[^}]*\}|"
    r"\.\./|\.\.\\|"
    r"[\r\n]\s*set-cookie|"
    r"owasp\.org|zaproxy|x-zap", re.I | re.S)


def nguong_fpr(s_val, y_val, fpr=0.10):
    """Ngưỡng thấp nhất trên Validation mà FPR <= fpr."""
    neg = np.sort(s_val[y_val == 0])
    k = int(np.floor(len(neg) * fpr))
    return np.nextafter(neg[len(neg) - k - 1], np.inf) if k < len(neg) else -np.inf


def log_dau(z):
    return np.sign(z) * np.log1p(np.abs(z))


def mat_do(x, luoi):
    x = x[np.isfinite(x)]
    return gaussian_kde(x)(luoi) if len(np.unique(x)) > 1 else np.zeros_like(luoi)


def co_payload_theo_id(ids, y_ky_vong):
    """Giải mã request theo id và dò payload trong URL (chỉ cho các id cần).

    Điểm thô có thể đến từ một lượt tiền xử lý khác với file dữ liệu trên máy. Trước khi giải mã, kiểm tra
    nhãn theo id phải khớp hoàn toàn; nếu không, thứ tự dòng đã khác và việc giải mã sẽ sai.
    """
    with np.load(os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz")) as d:
        X, y = d["X"][ids], d["y_binary"][ids]
    lech = int((y != y_ky_vong).sum())
    if lech:
        raise SystemExit(f"Nhãn theo id lệch ở {lech}/{len(ids)} mẫu: điểm thô dùng thứ tự dòng khác với "
                         "datasets/processed trên máy này — không giải mã được, cần file dữ liệu của lượt chạy đó.")
    with open(os.path.join(ROOT, "datasets", "processed", "char_to_index.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    bang = np.array([""] * (max(vocab.values()) + 1), dtype=object)
    for c, i in vocab.items():
        bang[i] = c if len(c) == 1 else ""
    return np.array([bool(PAYLOAD.search(unquote_plus(unquote_plus("".join(bang[r[r != 0]]))))) for r in X])


if __name__ == "__main__":
    thu_muc = sys.argv[1] if len(sys.argv) > 1 else MAC_DINH
    split = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    co = {os.path.basename(p)[len(f"raw_scores_split{split}_"):-4]: p
          for p in glob.glob(os.path.join(thu_muc, f"raw_scores_split{split}_*.npz"))}
    mo_hinh = [m for m in THU_TU if m in co]
    assert mo_hinh, f"không thấy điểm thô split {split} trong {thu_muc}"

    ket = {"nguon": os.path.relpath(thu_muc, ROOT).replace("\\", "/"), "split": split, "mo_hinh": {}}
    tong_hop = {}
    for m in mo_hinh:
        z = np.load(co[m])
        sv, yv, st, yt = z["s_val"].astype(float), z["y_val"], z["s_test"].astype(float), z["y_test"]
        ben = sv[yv == 0]
        tam, rong = np.median(ben), max(np.subtract(*np.percentile(ben, [75, 25])), 1e-12)
        zt = (st - tam) / rong
        t_z = (nguong_fpr(sv, yv) - tam) / rong
        vt, t = log_dau(zt), log_dau(t_z)
        lo, hi = vt.min(), vt.max()
        luoi = np.linspace(lo, hi, 800)
        fb, fa = mat_do(vt[yt == 0], luoi), mat_do(vt[yt == 1], luoi)
        ovl = float(np.trapezoid(np.minimum(fb, fa), luoi))
        ket["mo_hinh"][m] = {"auroc_test": float(roc_auc_score(yt, st)), "ovl_test": ovl,
                             "recall_tai_fpr10": float((zt[yt == 1] >= t_z).mean()),
                             "fpr_test": float((zt[yt == 0] >= t_z).mean()),
                             "trung_vi_z": {"benign": float(np.median(zt[yt == 0])), "attack": float(np.median(zt[yt == 1]))}}
        tong_hop[m] = (luoi, fb, fa, t)

    # ---- hình 1: mật độ theo nhãn cho từng mô hình
    n = len(mo_hinh)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(5.0 * ((n + 1) // 2), 7.4), squeeze=False)
    for ax, m in zip(axes.flat, mo_hinh):
        luoi, fb, fa, t = tong_hop[m]
        ax.fill_between(luoi, fb, color=MAU_BENIGN, alpha=.35, label="Benign")
        ax.fill_between(luoi, fa, color=MAU_ATTACK, alpha=.35, label="Attack")
        ax.axvline(t, color="#333", lw=1, ls="--", label="T* (FPR ≤ 10%)")
        k = ket["mo_hinh"][m]
        ax.set_title(f"{m.replace('_', ' ')}\nAUROC {k['auroc_test']:.4f} · OVL {k['ovl_test']:.3f} · Recall {k['recall_tai_fpr10']:.3f}".replace(".", ","), fontsize=9.2)
        ax.set_yticks([]); ax.grid(alpha=.25)
        ax.set_xlabel("anomaly score (chuẩn hoá theo benign Val, thang log có dấu)", fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Mật độ anomaly score trên Test (split {split}) — OVL càng nhỏ, hai lớp càng tách", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week11_kde_theo_mo_hinh.png"), dpi=150); plt.close()

    # ---- hình 2: mô hình đề xuất, tách Normal theo payload
    m = "MSLG-CAE"
    if m in co:
        z = np.load(co[m])
        sv, yv, st, yt, ids = z["s_val"].astype(float), z["y_val"], z["s_test"].astype(float), z["y_test"], z["test_ids"]
        ben = sv[yv == 0]
        tam, rong = np.median(ben), max(np.subtract(*np.percentile(ben, [75, 25])), 1e-12)
        zt, t_z = (st - tam) / rong, (nguong_fpr(sv, yv) - tam) / rong
        vt, t = log_dau(zt), log_dau(t_z)
        idx_ben = np.flatnonzero(yt == 0)
        pay = np.zeros(len(yt), bool)
        pay[idx_ben] = co_payload_theo_id(ids[idx_ben], yt[idx_ben])
        nhom = {"Normal, URL sạch": (yt == 0) & ~pay, "Normal, URL có payload": (yt == 0) & pay, "Attack": yt == 1}
        luoi = np.linspace(vt.min(), vt.max(), 800)
        fig, ax = plt.subplots(figsize=(9.5, 4.3))
        ket["mslg_theo_nhom"] = {}
        for (ten, mask), mau in zip(nhom.items(), (MAU_BENIGN, MAU_PAYLOAD, MAU_ATTACK)):
            f = mat_do(vt[mask], luoi)
            so_mau = f"{int(mask.sum()):,}".replace(",", ".")
            ax.fill_between(luoi, f, color=mau, alpha=.33, label=f"{ten} (n = {so_mau})")
            ket["mslg_theo_nhom"][ten] = {"n": int(mask.sum()), "trung_vi_z": float(np.median(zt[mask])),
                                         "ti_le_vuot_nguong": float((zt[mask] >= t_z).mean())}
        ax.axvline(t, color="#333", lw=1, ls="--", label="T* (FPR ≤ 10%)")
        ax.set_yticks([]); ax.grid(alpha=.25); ax.legend(fontsize=8.5)
        ax.set_xlabel("anomaly score của MSLG-CAE (chuẩn hoá theo benign Val, thang log có dấu)")
        ax.set_title("MSLG-CAE: nhóm Normal có payload nằm cùng phía với Normal sạch, không phải phía Attack", fontsize=9.8)
        plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week11_kde_mslg_theo_nhom.png"), dpi=150); plt.close()

    with open(os.path.join(KET_QUA, "kde_anomaly_score.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
    print(f"Nguồn: {ket['nguon']} | split {split}")
    for m, k in ket["mo_hinh"].items():
        print(f"  {m:17s} AUROC {k['auroc_test']:.4f} | OVL {k['ovl_test']:.3f} | Recall@FPR10 {k['recall_tai_fpr10']:.4f} (FPR Test {k['fpr_test']:.3f})"
              f" | trung vị z: benign {k['trung_vi_z']['benign']:+.2f}, attack {k['trung_vi_z']['attack']:+.2f}")
    for ten, k in ket.get("mslg_theo_nhom", {}).items():
        print(f"  MSLG-CAE · {ten:24s} n={k['n']:6d} | trung vị z {k['trung_vi_z']:+.2f} | vượt ngưỡng {k['ti_le_vuot_nguong']:.3f}")
