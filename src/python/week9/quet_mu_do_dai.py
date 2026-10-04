"""Mũ độ dài của CNN-AE nên để bao nhiêu? — quét ở quy mô đầy đủ, không huấn luyện lại.

Bối cảnh: SV2 đo ở quy mô rút gọn thấy `score_length_power = -0,8` làm giảm AUROC so với 0
(+0,0059, 3/3 seed, p = 0,011) nên đã sửa thành 0 trên nhánh chính. SV1 chạy thử bên mình
thì thấy ngược lại. Hai bên đang nói về hai lần đo khác nhau, cần một phép đo dứt điểm.

Mẹo để không phải huấn luyện lại: mũ độ dài chỉ là **một phép nhân hậu kỳ**

    điểm = điểm_gốc × (độ_dài / max_len) ^ p

Biết `p` đã dùng (−0,8) và biết độ dài từng mẫu (lấy lại qua `test_ids` trong file điểm
thô), có thể **khôi phục điểm gốc** rồi áp lại bất kỳ `p` nào khác:

    điểm_gốc = điểm / (độ_dài / max_len) ^ (−0,8)

Nhờ vậy quét được cả dải `p` trên **5 split quy mô đầy đủ** chỉ trong vài giây.

    python src/python/week9/quet_mu_do_dai.py <thư mục kết quả của SV1>

Ghi ra: ket_qua/quet_mu_do_dai.json
"""

import json
import os
import re
import sys

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
DU_LIEU = os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz")

MU_DANG_DUNG = -0.8          # giá trị trong cnn_cfg của bản chạy thử
DAI_MU = (-0.8, -0.4, -0.2, 0.0, 0.15, 0.3, 0.5)
MO_HINH = "CNN-AE"


def nap_do_dai():
    with np.load(DU_LIEU) as d:
        X = d["X"]
        max_len = int(d["max_len"][0])
    return (X != 0).sum(1).astype(np.float64), max_len


def ap_mu(diem_goc, ty_le, p):
    return diem_goc * ty_le ** p


if __name__ == "__main__":
    goc = sys.argv[1] if len(sys.argv) > 1 else "."
    thu_muc = [d for d in sorted(os.listdir(goc)) if os.path.isdir(os.path.join(goc, d))]
    assert thu_muc, f"không thấy thư mục kết quả trong {goc}"
    do_dai, max_len = nap_do_dai()
    print(f"Dữ liệu: {len(do_dai)} mẫu, max_len = {max_len}\n")

    tong = {}
    for ten_bo in thu_muc:
        duong_dan = os.path.join(goc, ten_bo)
        files = sorted(f for f in os.listdir(duong_dan)
                       if re.match(rf"raw_scores_split\d+_{MO_HINH}\.npz$", f))
        if not files:
            continue
        theo_split = []
        for f in files:
            with np.load(os.path.join(duong_dan, f)) as d:
                s_test, y_test, test_ids = d["s_test"], d["y_test"], d["test_ids"]
            ty_le = do_dai[test_ids] / max_len
            diem_goc = s_test / ty_le ** MU_DANG_DUNG      # gỡ mũ đang dùng ra
            hang = {"file": f}
            for p in DAI_MU:
                hang[str(p)] = float(roc_auc_score(y_test, ap_mu(diem_goc, ty_le, p)))
            # kiểm tra lại: áp đúng mũ cũ phải ra đúng AUROC gốc
            hang["kiem_tra_khop_goc"] = bool(
                abs(hang[str(MU_DANG_DUNG)] - roc_auc_score(y_test, s_test)) < 1e-9)
            theo_split.append(hang)

        assert all(h["kiem_tra_khop_goc"] for h in theo_split), \
            "khôi phục điểm gốc không khớp — công thức mũ độ dài có thể đã khác"
        goc_mu = [h[str(MU_DANG_DUNG)] for h in theo_split]
        bang = {"n_split": len(theo_split), "theo_split": theo_split, "so_sanh": []}
        print(f"===== {ten_bo} — {MO_HINH}, AUROC trên tập Test theo mũ độ dài "
              f"({len(theo_split)} split) =====")
        print(f"{'mũ độ dài':>12}{'AUROC trung bình':>20}{'Δ so với -0,8':>16}"
              f"{'số split tốt hơn':>20}{'p (ghép cặp)':>14}")
        for p in DAI_MU:
            v = [h[str(p)] for h in theo_split]
            d = np.array(v) - np.array(goc_mu)
            p_val = (float(stats.ttest_rel(v, goc_mu).pvalue) if p != MU_DANG_DUNG else float("nan"))
            bang["so_sanh"].append({"mu": p, "AUROC_tb": float(np.mean(v)),
                                    "delta_so_voi_mu_dang_dung": float(d.mean()),
                                    "so_split_tot_hon": int((d > 0).sum()), "p_paired": p_val})
            danh_dau = "  <- đang dùng" if p == MU_DANG_DUNG else ""
            print(f"{p:>12.2f}{np.mean(v):>20.5f}{d.mean():>+16.5f}"
                  f"{int((d > 0).sum()):>14d}/{len(v)}"
                  f"{'' if p == MU_DANG_DUNG else f'{p_val:>14.4f}'}{danh_dau}")
        tot = max(bang["so_sanh"], key=lambda r: r["AUROC_tb"])
        print(f"\n  Tốt nhất: mũ = {tot['mu']} (AUROC {tot['AUROC_tb']:.5f}, "
              f"hơn mũ đang dùng {tot['delta_so_voi_mu_dang_dung']:+.5f}, "
              f"p = {tot['p_paired']:.4f})\n")
        tong[ten_bo] = bang

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump({"ghi_chu": "khôi phục điểm gốc từ điểm thô rồi áp lại mũ khác, "
                          "không huấn luyện lại; dữ liệu v0.2 (bản chạy thử)",
               "mu_dang_dung": MU_DANG_DUNG, "dai_mu": list(DAI_MU), "ket_qua": tong},
              open(os.path.join(KET_QUA, "quet_mu_do_dai.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("Đã ghi:", os.path.join(KET_QUA, "quet_mu_do_dai.json"))
