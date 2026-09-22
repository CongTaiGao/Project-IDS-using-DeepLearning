"""Trích bảng kết quả 5 shared split từ output notebook của SV1 -> CSV, rồi kiểm định ghép cặp.

Vì sao trích từ notebook: SV1 chạy trên Colab, bảng từng split được in ra trong output của
cell vòng lặp shared split. Trích lại bằng code (thay vì chép tay) để số trong log/báo cáo
của SV2 luôn khớp với notebook, và chạy lại được khi SV1 cập nhật kết quả.

    python src/python/week7/trich_ket_qua_5split.py

Sinh ra:
    ket_qua/ket_qua_5split.csv        - mỗi dòng: (split, model, tập) + các chỉ số
    ket_qua/kiem_dinh_5split.json     - paired t-test MSLG-CAE vs từng baseline trên tập Test
"""

import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NOTEBOOK = os.path.join(ROOT, "src", "notebook.ipynb")
KET_QUA = os.path.join(HERE, "ket_qua")
os.makedirs(KET_QUA, exist_ok=True)

COT = ["Split", "Split Seed", "Seed", "Model", "Tập", "T*", "Accuracy", "Precision", "Recall",
       "F1", "F2", "AUROC", "AUPRC", "FPR", "TN", "FP", "FN", "TP"]
TEN_MO_HINH = ("MSLG-CAE", "LSTM-AE", "Isolation Forest", "One-Class SVM", "LOF")
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR"]


def _text_outputs(cell):
    phan = []
    for o in cell.get("outputs", []):
        if "text" in o:
            phan.append("".join(o["text"]))
        elif "text/plain" in o.get("data", {}):
            phan.append("".join(o["data"]["text/plain"]))
    return "\n".join(phan)


def doc_bang_tu_notebook():
    """Đọc các dòng bảng `split_test` mà vòng lặp shared split đã in ra."""
    cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    cell = next(c for c in cells if "split_test.round(6).to_string" in "".join(c["source"]))
    mau = re.compile(
        r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(" + "|".join(TEN_MO_HINH).replace(" ", r"\s") +
        r")\s+(Validation|Test)\s+(-?[\d.]+(?:\s+-?[\d.]+)*)\s*$")
    dong = []
    for line in _text_outputs(cell).splitlines():
        m = mau.match(line)
        if not m:
            continue
        so = [float(v) for v in m.group(6).split()]
        assert len(so) == len(COT) - 5, f"số cột lạ ({len(so)}): {line}"
        dong.append(dict(zip(COT, [int(m.group(1)), int(m.group(2)), int(m.group(3)),
                                   re.sub(r"\s+", " ", m.group(4)), m.group(5), *so])))
    df = pd.DataFrame(dong)
    assert not df.empty, "không tìm thấy dòng kết quả nào trong output notebook"
    return df


def doi_chieu_voi_bang_tong(df, sai_so=2e-6):
    """Đối chiếu trung bình vừa trích với bảng mean ± std mà notebook đã in (chống trích sai).

    So theo sai số tuyệt đối chứ không so chuỗi, vì bảng tổng in 6 chữ số nên có làm tròn.
    """
    cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    txt = next(_text_outputs(c) for c in cells if "MEAN ± STD QUA" in _text_outputs(c))
    in_ra = [float(v) for v in re.findall(r"(\d\.\d{6}) ±", txt)]
    lech = []
    for ten in TEN_MO_HINH:
        rieng = df[(df["Model"] == ten) & (df["Tập"] == "Test")]
        for chi_so in ("Precision", "Recall", "F1", "F2", "AUROC", "AUPRC"):
            tb = rieng[chi_so].mean()
            if not any(abs(tb - v) <= sai_so for v in in_ra):
                lech.append(f"{ten}/{chi_so}: {tb:.6f} không khớp bảng tổng của notebook")
    return lech


def kiem_dinh(df):
    """Paired t-test theo split: 5 mô hình chạy trên cùng 5 shared split nên ghép cặp được."""
    test = df[df["Tập"] == "Test"].pivot(index="Split", columns="Model", values=CHI_SO)
    ket_qua = []
    for doi_thu in [t for t in TEN_MO_HINH if t != "MSLG-CAE"]:
        for chi_so in CHI_SO:
            x, y = test[chi_so]["MSLG-CAE"], test[chi_so][doi_thu]
            d = x - y
            ket_qua.append({
                "so_sanh": f"MSLG-CAE - {doi_thu}", "chi_so": chi_so,
                "delta": float(d.mean()),
                "delta_tung_split": {str(k): float(v) for k, v in d.items()},
                "so_split_MSLG_thang": int((d > 0).sum()),
                "p_paired": float(stats.ttest_rel(x, y).pvalue),
                "p_welch": float(stats.ttest_ind(x, y, equal_var=False).pvalue)})
    return ket_qua


if __name__ == "__main__":
    df = doc_bang_tu_notebook()
    print(f"Trích được {len(df)} dòng | {df['Split'].nunique()} split | "
          f"{df['Model'].nunique()} mô hình | tập: {sorted(df['Tập'].unique())}")
    lech = doi_chieu_voi_bang_tong(df)
    print("Đối chiếu bảng tổng notebook:", "KHỚP" if not lech else "LỆCH -> " + "; ".join(lech))
    df.to_csv(os.path.join(KET_QUA, "ket_qua_5split.csv"), index=False, encoding="utf-8")

    kq = kiem_dinh(df)
    json.dump({"nguon": "src/notebook.ipynb (output cell shared split)",
               "n_split": int(df["Split"].nunique()),
               "splits": sorted(int(v) for v in df["Split Seed"].unique()),
               "so_phep_kiem_dinh": len(kq), "nguong_bonferroni": 0.05 / len(kq),
               "doi_chieu_bang_tong": lech or "khớp", "ket_qua": kq},
              open(os.path.join(KET_QUA, "kiem_dinh_5split.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)

    tb = df[df["Tập"] == "Test"].groupby("Model")[CHI_SO].agg(["mean", "std"])
    print("\nTRUNG BÌNH TRÊN TẬP TEST (5 split):")
    print(tb.reindex(TEN_MO_HINH).round(5).to_string())
    print("\nMSLG-CAE so với từng baseline (paired t-test theo split):")
    for r in kq:
        if r["chi_so"] in ("F2", "AUROC", "AUPRC", "Recall"):
            print(f"  {r['so_sanh']:32s} {r['chi_so']:9s} {r['delta']:+.5f} "
                  f"thắng {r['so_split_MSLG_thang']}/5 split  p={r['p_paired']:.4f}")
