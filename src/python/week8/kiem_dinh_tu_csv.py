"""Kiểm định lại toàn bộ kết quả từ CSV từng seed do SV1 xuất (SV2, Tuần 8).

Tuần 7 SV2 phải trích số từ output notebook; nay SV1 đã xuất CSV nên dùng thẳng nguồn này.

Làm 4 việc:
    1. Đối chiếu CSV với bảng đã trích ở Tuần 7 (phát hiện lệch nếu SV1 chạy lại).
    2. Paired t-test theo split: MSLG-CAE so với từng baseline, trên tập Test.
    3. Đo độ lệch Validation -> Test: ngưỡng T* chọn trên Validation có giữ được chất
       lượng khi sang Test không (câu hỏi về "T* theo F2" của SV1).
    4. Ablation (đã có tập Test): kiểm định ghép cặp theo seed.

    python src/python/week8/kiem_dinh_tu_csv.py <thư mục chứa CSV>

Ghi ra: ket_qua/kiem_dinh_tu_csv.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]
W7 = os.path.join(ROOT, "src", "python", "week7", "ket_qua", "ket_qua_5split.csv")


def doi_chieu_tuan7(df, sai_so=1e-6):
    """So CSV mới với bảng SV2 đã trích từ notebook ở Tuần 7."""
    if not os.path.exists(W7):
        return ["chưa có bảng Tuần 7 để đối chiếu"]
    cu = pd.read_csv(W7)
    cu = cu[cu["Tập"] == "Test"].set_index(["Split Seed", "Model"])
    moi = df[df["Tập"] == "Test"].set_index(["Split Seed", "Model"])
    lech = []
    for khoa in cu.index:
        if khoa not in moi.index:
            lech.append(f"{khoa}: có ở Tuần 7, không có trong CSV mới")
            continue
        for m in CHI_SO:
            a, b = float(cu.loc[khoa, m]), float(moi.loc[khoa, m])
            if abs(a - b) > sai_so:
                lech.append(f"{khoa[1]} split {khoa[0]} / {m}: Tuần 7 = {a:.6f}, CSV = {b:.6f}")
    return lech


def paired(df, chuan="MSLG-CAE", tap="Test"):
    bang = df[df["Tập"] == tap].pivot(index="Split Seed", columns="Model", values=CHI_SO)
    ket = []
    for doi_thu in sorted(set(df["Model"]) - {chuan}):
        for m in CHI_SO:
            x, y = bang[m][chuan], bang[m][doi_thu]
            d = (x - y).dropna()
            if len(d) < 2:
                continue
            ket.append({"so_sanh": f"{chuan} - {doi_thu}", "chi_so": m, "tap": tap,
                        "delta": float(d.mean()), "n_split": int(len(d)),
                        "so_split_chuan_cao_hon": int((d > 0).sum()),
                        "p_paired": float(stats.ttest_rel(x[d.index], y[d.index]).pvalue)})
    return ket


def do_lech_val_test(df):
    """T* chọn trên Validation rồi áp sang Test — chất lượng tụt bao nhiêu?"""
    ket = []
    for model, nhom in df.groupby("Model"):
        val = nhom[nhom["Tập"] == "Validation"].set_index("Split Seed")
        test = nhom[nhom["Tập"] == "Test"].set_index("Split Seed")
        chung = val.index.intersection(test.index)
        hang = {"model": model, "n_split": int(len(chung))}
        for m in ("F2", "F1", "Precision", "Recall", "FPR"):
            d = test.loc[chung, m] - val.loc[chung, m]
            hang[f"lech_{m}"] = float(d.mean())
            hang[f"lech_{m}_tuyet_doi_lon_nhat"] = float(d.abs().max())
        ket.append(hang)
    return sorted(ket, key=lambda r: -abs(r["lech_F2"]))


def ablation(duong_dan):
    if not os.path.exists(duong_dan):
        return None
    df = pd.read_csv(duong_dan)
    ket = {}
    for tap in sorted(df["Tập"].unique()):
        bang = df[df["Tập"] == tap].pivot(index="Seed", columns="Cấu hình", values=CHI_SO)
        ten = sorted(df["Cấu hình"].unique())
        rows = []
        for truoc, sau in zip(ten[:-1], ten[1:]):
            for m in CHI_SO:
                x, y = bang[m][sau], bang[m][truoc]
                d = x - y
                rows.append({"buoc": f"{truoc} -> {sau}", "chi_so": m, "delta": float(d.mean()),
                             "so_seed_tang": int((d > 0).sum()), "n_seed": int(len(d)),
                             "p_paired": float(stats.ttest_rel(x, y).pvalue)})
        ket[tap] = rows
    return ket


if __name__ == "__main__":
    thu_muc = sys.argv[1] if len(sys.argv) > 1 else "."
    df = pd.read_csv(os.path.join(thu_muc, "five_seed_results.csv"))
    print(f"CSV: {len(df)} dòng | {df['Split Seed'].nunique()} split | "
          f"{df['Model'].nunique()} mô hình | tập {sorted(df['Tập'].unique())}\n")

    lech = doi_chieu_tuan7(df)
    print("Đối chiếu với bảng đã trích ở Tuần 7:", "KHỚP" if not lech else f"{len(lech)} chỗ lệch")
    for l in lech[:8]:
        print("   ", l)

    print("\nTRUNG BÌNH TRÊN TẬP TEST:")
    tb = df[df["Tập"] == "Test"].groupby("Model")[CHI_SO].agg(["mean", "std"])
    print(tb.round(5).sort_values(("F2", "mean"), ascending=False).to_string())

    kd = paired(df)
    print("\nPAIRED T-TEST THEO SPLIT (MSLG-CAE so với baseline, tập Test):")
    for r in kd:
        if r["chi_so"] in ("F2", "AUROC"):
            dau = "thắng" if r["delta"] > 0 else "THUA"
            print(f"  {r['so_sanh']:32s} {r['chi_so']:6s} {r['delta']:+.5f} "
                  f"({dau} {r['so_split_chuan_cao_hon']}/{r['n_split']} split)  p = {r['p_paired']:.4f}")

    print("\nĐỘ LỆCH VALIDATION -> TEST (ngưỡng chọn trên Validation):")
    lech_vt = do_lech_val_test(df)
    for r in lech_vt:
        print(f"  {r['model']:18s} ΔF2 {r['lech_F2']:+.5f} | ΔPrecision {r['lech_Precision']:+.5f} "
              f"| ΔFPR {r['lech_FPR']:+.5f} | lệch F2 lớn nhất {r['lech_F2_tuyet_doi_lon_nhat']:.5f}")

    abl = ablation(os.path.join(thu_muc, "ablation_results.csv"))
    if abl:
        print("\nABLATION (paired theo seed):")
        for tap, rows in abl.items():
            print(f"  --- {tap} ---")
            for r in rows:
                if r["chi_so"] in ("F2", "AUROC"):
                    print(f"    {r['buoc']:32s} {r['chi_so']:6s} {r['delta']:+.5f} "
                          f"({r['so_seed_tang']}/{r['n_seed']} seed tăng)  p = {r['p_paired']:.4f}")

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump({"nguon": "CSV từng seed do SV1 xuất",
               "doi_chieu_tuan7": lech or "khớp",
               "paired_test": kd, "lech_val_test": lech_vt, "ablation": abl},
              open(os.path.join(KET_QUA, "kiem_dinh_tu_csv.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("\nDONE")
