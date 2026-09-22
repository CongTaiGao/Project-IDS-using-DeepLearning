"""So sánh MSLG-CAE với các baseline theo TỪNG LOẠI TẤN CÔNG (SV2, Tuần 7).

Bảng tổng chỉ cho biết LSTM-AE ngang/nhỉnh hơn MSLG-CAE nói chung. Câu hỏi tiếp theo:
có loại tấn công nào MSLG-CAE bắt tốt hơn hẳn không? Nếu có thì đó là luận cứ cho mô
hình đề xuất, kể cả khi chỉ số tổng không thắng.

Nguồn: bảng "MEAN ± STD THEO NHÃN ATTACK QUA SHARED SPLIT" in trong notebook của SV1
(5 shared split, tập Test). Trích bằng code, không chép tay.

    python src/python/week7/so_sanh_theo_loai_tan_cong.py

Ghi ra: ket_qua/theo_loai_tan_cong.csv
"""

import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NOTEBOOK = os.path.join(ROOT, "src", "notebook.ipynb")
KET_QUA = os.path.join(HERE, "ket_qua")
TEN_MO_HINH = ("MSLG-CAE", "LSTM-AE", "Isolation Forest", "One-Class SVM", "LOF")


def _outputs(cell):
    phan = []
    for o in cell.get("outputs", []):
        if "text" in o:
            phan.append("".join(o["text"]))
        elif "text/plain" in o.get("data", {}):
            phan.append("".join(o["data"]["text/plain"]))
    return "\n".join(phan)


def doc_bang():
    """Ghép 2 khối mà pandas in ra: khối (Model, Attack) và khối (số mẫu, Recall, F1)."""
    cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    txt = next(_outputs(c) for c in cells if "MEAN ± STD THEO NHÃN ATTACK" in _outputs(c))
    ten = "|".join(t.replace(" ", r"\s") for t in TEN_MO_HINH)
    khoi_ten = re.compile(rf"^\s*(\d+)\s+({ten})\s+(.+?)\s+(\d+)$")
    khoi_so = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+"
                         r"([\d.]+) ± ([\d.]+)\s+([\d.]+) ± ([\d.]+)\s*$")
    nhan, so = {}, {}
    for line in (l.rstrip(" \\") for l in txt.splitlines()):
        m = khoi_ten.match(line)
        if m:
            nhan[int(m.group(1))] = (re.sub(r"\s+", " ", m.group(2)), m.group(3).strip())
            continue
        m = khoi_so.match(line)
        if m:
            so[int(m.group(1))] = tuple(float(v) for v in m.groups()[1:])
    chung = sorted(set(nhan) & set(so))
    assert chung, "không ghép được hai khối của bảng"
    return pd.DataFrame([{"Model": nhan[i][0], "Attack": nhan[i][1], "N attack": so[i][0],
                          "Recall": so[i][1], "Recall std": so[i][2],
                          "F1": so[i][3], "F1 std": so[i][4]} for i in chung])


if __name__ == "__main__":
    df = doc_bang()
    print(f"Trích được {len(df)} dòng | {df['Model'].nunique()} mô hình | "
          f"{df['Attack'].nunique()} loại tấn công")
    os.makedirs(KET_QUA, exist_ok=True)
    df.to_csv(os.path.join(KET_QUA, "theo_loai_tan_cong.csv"), index=False, encoding="utf-8")

    recall = df.pivot(index="Attack", columns="Model", values="Recall")
    std = df.pivot(index="Attack", columns="Model", values="Recall std")
    n = df.groupby("Attack")["N attack"].max()
    bang = pd.DataFrame({
        "N attack": n,
        "MSLG-CAE": recall["MSLG-CAE"], "LSTM-AE": recall["LSTM-AE"],
        "Δ (MSLG - LSTM)": recall["MSLG-CAE"] - recall["LSTM-AE"],
        "std MSLG": std["MSLG-CAE"], "std LSTM": std["LSTM-AE"],
        "IF": recall["Isolation Forest"], "OCSVM": recall["One-Class SVM"], "LOF": recall["LOF"],
    }).sort_values("N attack", ascending=False)
    print("\nRECALL THEO LOẠI TẤN CÔNG (tập Test, trung bình 5 split):")
    print(bang.round(4).to_string())

    dang_ke = bang[bang["Δ (MSLG - LSTM)"].abs() > bang[["std MSLG", "std LSTM"]].max(1)]
    print("\nCác loại mà chênh lệch MSLG-LSTM lớn hơn độ lệch chuẩn giữa các split:")
    print(dang_ke[["N attack", "MSLG-CAE", "LSTM-AE", "Δ (MSLG - LSTM)"]].round(4).to_string()
          if not dang_ke.empty else "  (không có)")
    print(f"\nSố loại MSLG-CAE có Recall cao hơn LSTM-AE: "
          f"{int((bang['Δ (MSLG - LSTM)'] > 0).sum())}/{len(bang)}")
