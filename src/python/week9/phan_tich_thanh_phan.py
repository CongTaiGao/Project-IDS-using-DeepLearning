"""Thành phần nào của MSLG-CAE thực sự đóng góp? — SV2, Tuần 9.

SV1 chạy lại Ablation (v0.2) với hai cấu hình mới, cho phép bật/tắt **Multi-Scale**:

    C1 Baseline             đa tỉ lệ (3/9/17), không Gate, không L_con
    C2 + Gate               đa tỉ lệ + Gate
    C3 + L_con              đa tỉ lệ + Gate + L_con
    C4 + Adaptive           đa tỉ lệ + Gate + L_con + Adaptive
    CNN-AE                  MỘT tỉ lệ (kernel 17), không Gate, không L_con
    CNN-AE + Gate + L_con   MỘT tỉ lệ + Gate + L_con

Nhờ vậy đo được đóng góp của Multi-Scale ở **hai mức** (nền và đầy đủ), thay vì suy luận
gián tiếp như Tuần 8. Ngoài ra `mslg_stage_results.csv` tách riêng giai đoạn nền và
giai đoạn fine-tune, trả lời câu hỏi "có nên bỏ fine-tune không".

Mọi so sánh đều **ghép cặp theo seed** vì các cấu hình chạy trên cùng bộ seed.

    python src/python/week9/phan_tich_thanh_phan.py <thư mục kết quả của SV1>

Ghi ra: ket_qua/phan_tich_thanh_phan.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA = os.path.join(HERE, "ket_qua")
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]

# (cấu hình sau, cấu hình trước, tên bước) — so sánh từng bước một
BUOC = [
    ("C1 Baseline", "CNN-AE", "Multi-Scale ở mức nền"),
    ("C3 + L_con", "CNN-AE + Gate + L_con", "Multi-Scale ở mức đầy đủ"),
    ("C2 + Gate", "C1 Baseline", "Gate (trên nền đa tỉ lệ)"),
    ("C3 + L_con", "C2 + Gate", "L_con (trên nền đa tỉ lệ)"),
    ("CNN-AE + Gate + L_con", "CNN-AE", "Gate + L_con (nền một tỉ lệ)"),
    ("C4 + Adaptive", "C3 + L_con", "Adaptive"),
]


def ghep_cap(bang, sau, truoc, chi_so):
    x, y = bang[chi_so][sau], bang[chi_so][truoc]
    d = x - y
    return {"delta": float(d.mean()), "n_seed": int(len(d)),
            "so_seed_tang": int((d > 0).sum()),
            "p_paired": float(stats.ttest_rel(x, y).pvalue)}


def phan_tich_ablation(duong_dan):
    df = pd.read_csv(duong_dan)
    df = df[df["Tập"] == "Test"]
    bang = df.pivot(index="Seed", columns="Cấu hình",
                    values=CHI_SO + ["Thời gian huấn luyện (s)", "Số tham số"])
    ket = []
    for sau, truoc, nhan in BUOC:
        if sau not in bang["F2"] or truoc not in bang["F2"]:
            continue
        hang = {"buoc": nhan, "cau_hinh_sau": sau, "cau_hinh_truoc": truoc,
                "them_giay_moi_seed": float(bang["Thời gian huấn luyện (s)"][sau].mean()
                                            - bang["Thời gian huấn luyện (s)"][truoc].mean()),
                "them_tham_so": int(bang["Số tham số"][sau].mean()
                                    - bang["Số tham số"][truoc].mean())}
        for m in CHI_SO:
            hang[m] = ghep_cap(bang, sau, truoc, m)
        ket.append(hang)
    return ket, bang


def phan_tich_giai_doan(duong_dan):
    """Giai đoạn fine-tune có đóng góp gì so với chỉ huấn luyện nền?"""
    if not os.path.exists(duong_dan):
        return None
    df = pd.read_csv(duong_dan)
    df = df[df["Tập"] == "Test"]
    bang = df.pivot(index="Seed", columns="Stage",
                    values=CHI_SO + ["Thời gian huấn luyện (s)"])
    ket = {"them_giay_moi_seed": float(bang["Thời gian huấn luyện (s)"]["Fine-tune"].mean()
                                       - bang["Thời gian huấn luyện (s)"]["Base"].mean())}
    for m in CHI_SO:
        ket[m] = ghep_cap(bang, "Fine-tune", "Base", m)
    return ket


def in_bang(ten, rows, cot=("F2", "AUROC", "AUPRC")):
    print(f"\n{ten}")
    print(f"{'Bước':<34}" + "".join(f"{m:>26}" for m in cot) + f"{'Thời gian':>12}")
    for r in rows:
        dong = f"{r['buoc']:<34}"
        for m in cot:
            v = r[m]
            dam = "*" if v["p_paired"] < 0.05 else " "
            dong += f"{v['delta']:+10.5f} ({v['so_seed_tang']}/{v['n_seed']}) p={v['p_paired']:.3f}{dam}"
        dong += f"{r['them_giay_moi_seed']:>+10.0f}s"
        print(dong)


if __name__ == "__main__":
    goc = sys.argv[1] if len(sys.argv) > 1 else "."
    thu_muc = sorted(d for d in os.listdir(goc) if os.path.isdir(os.path.join(goc, d)))
    assert thu_muc, f"không thấy thư mục kết quả nào trong {goc}"

    tong = {}
    for ten in thu_muc:
        duong_dan = os.path.join(goc, ten)
        rows, bang = phan_tich_ablation(os.path.join(duong_dan, "ablation_results.csv"))
        giai_doan = phan_tich_giai_doan(os.path.join(duong_dan, "mslg_stage_results.csv"))
        tong[ten] = {"ablation": rows, "giai_doan": giai_doan}
        in_bang(f"===== {ten} — Ablation trên tập Test (ghép cặp theo seed) =====", rows)
        if giai_doan:
            print(f"\n  Fine-tune so với chỉ huấn luyện nền "
                  f"(+{giai_doan['them_giay_moi_seed']:.0f}s/seed):")
            for m in ("F2", "AUROC", "AUPRC", "FPR"):
                v = giai_doan[m]
                print(f"    {m:6s} {v['delta']:+.5f} ({v['so_seed_tang']}/{v['n_seed']} seed) "
                      f"p={v['p_paired']:.4f}")

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump({"nguon": "kết quả v0.2 do SV1 chạy trên GPU local", "ket_qua": tong},
              open(os.path.join(KET_QUA, "phan_tich_thanh_phan.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(f"\nĐã ghi: {os.path.join(KET_QUA, 'phan_tich_thanh_phan.json')}")
