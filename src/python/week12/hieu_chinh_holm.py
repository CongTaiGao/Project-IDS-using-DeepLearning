"""Hiệu chỉnh Holm cho các kiểm định ghép cặp ở mục 4.4.1 báo cáo giữa kỳ — SV2, Tuần 12.

Mỗi họ kiểm định gồm 5 phép so sánh trên cùng một chỉ số:
  - RQ1: MSLG-CAE với 5 mô hình đối sánh (bang_rq1.json, 5 split);
  - Cắt bỏ: 5 cặp cấu hình của Bảng 4.9 (kiem_dinh_ablation.json, 3 split).
Holm (step-down): sắp p tăng dần p(1) <= ... <= p(m); p_hc(i) = max_{j<=i} min(1, (m - j + 1) * p(j)).

Cách chạy (từ thư mục gốc repo):  python src/python/week12/hieu_chinh_holm.py
Ghi ra: src/python/week12/ket_qua/hieu_chinh_holm.json
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KQ = os.path.join(HERE, "ket_qua")


def holm(p):
    """p: dict tên -> p gốc. Trả về dict tên -> p sau hiệu chỉnh Holm."""
    ten = sorted(p, key=p.get)
    m, ket, lon_nhat = len(ten), {}, 0.0
    for i, k in enumerate(ten):
        lon_nhat = max(lon_nhat, min(1.0, (m - i) * p[k]))
        ket[k] = lon_nhat
    return ket


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rq = json.load(open(os.path.join(KQ, "bang_rq1.json"), encoding="utf-8"))["kiem_dinh_test"]
    ab = json.load(open(os.path.join(KQ, "kiem_dinh_ablation.json"), encoding="utf-8"))["cap"]
    ket = {"rq1": {}, "cat_bo": {}}
    for c in ("Recall", "F1", "AUROC"):
        goc = {m: v["p_ttest"] for m, v in rq[c].items()}
        hc = holm(goc)
        ket["rq1"][c] = {m: {"p_goc": goc[m], "p_holm": hc[m]} for m in goc}
        goc = {t: v[c]["p_ttest"] for t, v in ab.items()}
        hc = holm(goc)
        ket["cat_bo"][c] = {t: {"p_goc": goc[t], "p_holm": hc[t]} for t in goc}
    with open(os.path.join(KQ, "hieu_chinh_holm.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
    for ho, d in ket.items():
        print(f"== {ho}")
        for c, v in d.items():
            print(f"  {c:7s} " + " | ".join(f"{k[:28]}: {x['p_goc']:.3f}->{x['p_holm']:.3f}" for k, x in v.items()))
