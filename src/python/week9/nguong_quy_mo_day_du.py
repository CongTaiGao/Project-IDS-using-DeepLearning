"""Chốt ngưỡng T* theo chính sách, trên điểm thô 5 split quy mô đầy đủ — SV2, Tuần 9.

Tuần 8 SV2 viết module chốt ngưỡng nhưng chỉ chạy được trên điểm thô rút gọn của mình.
Nay SV1 đã xuất **điểm thô 5 split** (`raw_scores_split*_*.npz`, mỗi file có s_val/s_test
và y_val/y_test) nên chạy lại được ở quy mô thật — và **không phải huấn luyện lại gì**.

Quy trình đúng như khi triển khai: **chốt ngưỡng trên Validation, đánh giá trên Test**.

Câu hỏi thực tế mà bảng này trả lời: *"nếu chốt ngưỡng theo cách X thì mỗi 10.000 request
lành tính sẽ có bao nhiêu báo động giả, và bắt được bao nhiêu phần trăm tấn công?"*

    python src/python/week9/nguong_quy_mo_day_du.py <thư mục kết quả của SV1>

Ghi ra: ket_qua/nguong_quy_mo_day_du.json
"""

import json
import os
import re
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week8"))

from chot_nguong import chot_nguong, danh_gia   # dùng lại module Tuần 8

KET_QUA = os.path.join(HERE, "ket_qua")
CHINH_SACH = ("max_f1", "max_f2", "fpr<=0.01", "fpr<=0.05", "fpr<=0.10", "fpr<=0.20",
              "recall>=0.95", "recall>=0.99")
MAU_TEN = re.compile(r"raw_scores_split(\d+)_(.+)\.npz$")


def nap(thu_muc):
    """Trả về {tên mô hình: [(split, s_val, y_val, s_test, y_test), ...]}."""
    nguon = {}
    for ten_file in sorted(os.listdir(thu_muc)):
        m = MAU_TEN.match(ten_file)
        if not m:
            continue
        split, ten = int(m.group(1)), m.group(2).replace("_", " ")
        with np.load(os.path.join(thu_muc, ten_file)) as d:
            nguon.setdefault(ten, []).append(
                (split, d["s_val"], d["y_val"], d["s_test"], d["y_test"]))
    return nguon


def phan_tich(nguon):
    ket = []
    for ten, danh_sach in sorted(nguon.items()):
        for chinh_sach in CHINH_SACH:
            hang = []
            for split, s_val, y_val, s_test, y_test in sorted(danh_sach):
                T = chot_nguong(y_val, s_val, chinh_sach)
                if T is None:
                    continue
                tren_val, tren_test = danh_gia(y_val, s_val, T), danh_gia(y_test, s_test, T)
                hang.append({"split": split, "T_sao": T,
                             "tren_Validation": tren_val, "tren_Test": tren_test,
                             "lech_FPR": tren_test["FPR"] - tren_val["FPR"]})
            if not hang:
                ket.append({"mo_hinh": ten, "chinh_sach": chinh_sach,
                            "ghi_chu": "không cấu hình nào đạt được ràng buộc"})
                continue
            tb = lambda k: float(np.mean([h["tren_Test"][k] for h in hang]))
            sd = lambda k: float(np.std([h["tren_Test"][k] for h in hang], ddof=1))
            ket.append({
                "mo_hinh": ten, "chinh_sach": chinh_sach, "n_split": len(hang),
                "Recall": tb("Recall"), "Recall_std": sd("Recall"),
                "Precision": tb("Precision"), "F2": tb("F2"), "F2_std": sd("F2"),
                "FPR": tb("FPR"), "FPR_std": sd("FPR"),
                "bao_dong_gia_moi_10k_benign": tb("FPR") * 10000,
                "bo_sot_moi_10k_attack": (1 - tb("Recall")) * 10000,
                "lech_FPR_val_test": float(np.mean([abs(h["lech_FPR"]) for h in hang])),
                "chi_tiet": hang})
    return ket


def so_sanh_ghep_cap(ket, chuan="MSLG-CAE"):
    """Tại mỗi chính sách, so Recall của mô hình đề xuất với từng baseline, ghép cặp theo split.

    So ở **điểm vận hành cố định** (cùng ràng buộc FPR) công bằng hơn so ở argmax F2, vì khi đó
    mọi mô hình đều bị buộc phải trả cùng một mức báo động giả.
    """
    tra = {(r["mo_hinh"], r["chinh_sach"]): r for r in ket if "chi_tiet" in r}
    ra = []
    for (ten, chinh_sach), r in sorted(tra.items()):
        if ten == chuan or (chuan, chinh_sach) not in tra:
            continue
        goc = tra[(chuan, chinh_sach)]
        lay = lambda x: [h["tren_Test"]["Recall"] for h in sorted(x["chi_tiet"], key=lambda h: h["split"])]
        a, b = lay(goc), lay(r)
        if len(a) != len(b) or len(a) < 2:
            continue
        d = np.array(a) - np.array(b)
        ra.append({"chinh_sach": chinh_sach, "so_sanh": f"{chuan} - {ten}",
                   "delta_Recall": float(d.mean()), "n_split": len(d),
                   "so_split_chuan_cao_hon": int((d > 0).sum()),
                   "p_paired": float(stats.ttest_rel(a, b).pvalue)})
    return ra


if __name__ == "__main__":
    goc = sys.argv[1] if len(sys.argv) > 1 else "."
    thu_muc = [d for d in sorted(os.listdir(goc)) if os.path.isdir(os.path.join(goc, d))]
    assert thu_muc, f"không thấy thư mục kết quả nào trong {goc}"
    tong = {}
    for ten_bo in thu_muc:
        nguon = nap(os.path.join(goc, ten_bo))
        if not nguon:
            continue
        ket = phan_tich(nguon)
        tong[ten_bo] = {"theo_chinh_sach": ket, "so_sanh_ghep_cap": so_sanh_ghep_cap(ket)}
        print(f"===== {ten_bo} — chốt ngưỡng trên Validation, đo trên Test "
              f"({len(next(iter(nguon.values())))} split) =====")
        print(f"{'Mô hình':<22}{'Chính sách':<14}{'Recall':>9}{'Precision':>11}{'F2':>9}"
              f"{'FPR':>9}{'Báo nhầm/10k':>14}{'Lệch FPR':>10}")
        for r in ket:
            if "ghi_chu" in r:
                print(f"{r['mo_hinh']:<22}{r['chinh_sach']:<14}{r['ghi_chu']:>60}")
                continue
            print(f"{r['mo_hinh']:<22}{r['chinh_sach']:<14}{r['Recall']:>9.4f}"
                  f"{r['Precision']:>11.4f}{r['F2']:>9.4f}{r['FPR']:>9.4f}"
                  f"{r['bao_dong_gia_moi_10k_benign']:>14.0f}{r['lech_FPR_val_test']:>10.4f}")
        print()
        print("Kiểm định ghép cặp theo split — Recall của MSLG-CAE so với baseline:")
        for r in tong[ten_bo]["so_sanh_ghep_cap"]:
            if r["chinh_sach"] in ("fpr<=0.05", "fpr<=0.10"):
                print(f"  {r['chinh_sach']:<12}{r['so_sanh']:<34}{r['delta_Recall']:+.4f} "
                      f"(thắng {r['so_split_chuan_cao_hon']}/{r['n_split']})  p={r['p_paired']:.4f}")
        print()
        break   # hai bộ chỉ khác cách chốt ngưỡng của SV1; điểm thô như nhau

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump({"nguon": "điểm thô 5 split do SV1 xuất (bản chạy thử v0.2, CHƯA phải số cuối)",
               "chinh_sach": list(CHINH_SACH), "ket_qua": tong},
              open(os.path.join(KET_QUA, "nguong_quy_mo_day_du.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"Đã ghi: {os.path.join(KET_QUA, 'nguong_quy_mo_day_du.json')}")
