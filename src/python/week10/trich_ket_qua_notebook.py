"""Trích kết quả từ output đã in trong notebook của SV1 — SV2, Tuần 10.

Vì sao cần: lượt chạy đầy đủ ngày 9/10 của SV1 chưa đẩy thư mục kết quả (CSV + điểm thô) lên
git, nhưng notebook `src/notebook.ipynb` (commit 2e50be7) có in sẵn bảng từng split với 6 chữ
số thập phân. Script này đọc thẳng các dòng đó ra CSV để mọi phân tích phía sau chạy lại được
từ thứ đang có trên git, không gõ tay con số nào.

Trích bốn thứ:
  1. Dòng Test từng split của 6 mô hình (vòng 5 shared split)
  2. Dòng Validation + Test từng split của các cấu hình Ablation
  3. Số epoch mỗi mô hình học sâu thực chạy (đếm từ log huấn luyện)
  4. Độ trễ / VRAM do cell `do_tre_vram_sv2` in ra (module của SV2, SV1 đã cắm vào notebook)

Cách chạy (từ thư mục gốc repo):
    python src/python/week10/trich_ket_qua_notebook.py                       # src/notebook.ipynb -> nhãn "srbh"
    python src/python/week10/trich_ket_qua_notebook.py <nguồn> <nhãn>

`<nguồn>` là đường dẫn file .ipynb, hoặc dạng `<ref>:<đường dẫn>` để đọc thẳng từ git, ví dụ
    origin/test:src/snapshots/week9/sv1_week9_notebook_cisc2010.ipynb

Ghi ra: ket_qua/{nhãn}_five_seed.csv, {nhãn}_ablation.csv, {nhãn}_thong_tin.json

Khi SV1 đẩy thư mục kết quả thật thì dùng CSV thật thay cho file trích này (cùng tên cột).
"""

import collections
import json
import os
import re
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA = os.path.join(HERE, "ket_qua")
os.makedirs(KET_QUA, exist_ok=True)

MO_HINH = r"(MSLG-CAE|CNN-AE|LSTM-AE|Isolation Forest|One-Class SVM|LOF)"
CAU_HINH = r"(CNN-AE \+ Gate \+ L_con|CNN-AE|C1 Baseline|C2 \+ Gate|C3 \+ L_con|C4 \+ Adaptive)"
COT_5S = ["Số tham số", "Thời gian huấn luyện (s)", "Latency (ms/mẫu)", "Peak VRAM (MB)", "T*",
          "Accuracy", "Precision", "Recall", "F1", "F2", "AUROC", "AUPRC", "FPR", "TN", "FP", "FN", "TP"]
COT_AB = ["Số tham số", "Thời gian huấn luyện (s)", "T*", "Accuracy", "Precision", "Recall",
          "F1", "F2", "AUROC", "AUPRC", "FPR", "TN", "FP", "FN", "TP"]


def doc_notebook(nguon):
    """Đọc notebook từ file, hoặc từ git nếu `nguon` có dạng <ref>:<path>. Trả về (dict, mô tả)."""
    if os.path.isfile(nguon):
        with open(nguon, encoding="utf-8") as f:
            nb = json.load(f)
        commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", nguon],
                                capture_output=True, text=True).stdout.strip()
        return nb, f"{nguon} @ {commit or '?'}"
    raw = subprocess.run(["git", "show", nguon], capture_output=True, check=True).stdout
    ref = nguon.split(":", 1)[0]
    commit = subprocess.run(["git", "rev-parse", "--short", ref],
                            capture_output=True, text=True).stdout.strip()
    return json.loads(raw.decode("utf-8")), f"{nguon} @ {commit}"


def van_ban_output(nb):
    """Ghép toàn bộ output dạng chữ của các cell code."""
    phan = []
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            if "text" in o:
                phan.append("".join(o["text"]))
            elif "data" in o and "text/plain" in o["data"]:
                phan.append("".join(o["data"]["text/plain"]))
    return "\n".join(phan)


def trich_5_split(txt):
    rows = []
    for dong in txt.splitlines():
        m = re.match(r"\s*(\d)\s+(\d+)\s+(\d+)\s+" + MO_HINH + r"\s+(Test|Validation)\s+(.*)", dong)
        if not m:
            continue
        gia_tri = m.group(6).split()
        if len(gia_tri) != len(COT_5S):
            continue
        rows.append({"Split": int(m.group(1)), "Split Seed": int(m.group(2)), "Seed": int(m.group(3)),
                     "Model": m.group(4), "Tập": m.group(5),
                     **{c: float(v) for c, v in zip(COT_5S, gia_tri)}})
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["Split", "Model", "Tập"]) if len(df) else df


def trich_ablation(txt):
    rows = []
    for dong in txt.splitlines():
        m = re.match(r"\s*" + CAU_HINH + r"\s+(\d)\s+(\d+)\s+(\d+)\s+(Validation|Test)\s+(.*)", dong)
        if not m:
            continue
        gia_tri = m.group(6).split()
        if len(gia_tri) != len(COT_AB):
            continue
        rows.append({"Cấu hình": m.group(1), "Split": int(m.group(2)), "Split Seed": int(m.group(3)),
                     "Seed": int(m.group(4)), "Tập": m.group(5),
                     **{c: float(v) for c, v in zip(COT_AB, gia_tri)}})
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["Cấu hình", "Split", "Tập"]) if len(df) else df


def dem_epoch(txt):
    """{mô hình: [số epoch theo từng seed]} — 'MSLG-CAE FT' là giai đoạn fine-tune."""
    lon_nhat, tran = collections.OrderedDict(), {}
    mau = r"^(MSLG-CAE|CNN-AE|LSTM-AE) \| Seed (\d+) \| (Epoch|Fine-tune) (\d+)/(\d+)"
    for m in re.finditer(mau, txt, re.M):
        ten = m.group(1) + (" FT" if m.group(3) == "Fine-tune" else "")
        khoa = (ten, m.group(2))
        lon_nhat[khoa] = max(lon_nhat.get(khoa, 0), int(m.group(4)))
        tran[ten] = int(m.group(5))
    ket = collections.OrderedDict()
    for (ten, _), e in lon_nhat.items():
        ket.setdefault(ten, {"so_epoch": [], "gioi_han": tran[ten]})["so_epoch"].append(e)
    return ket


def trich_do_tre(txt):
    rows = []
    mau = (r"^(MSLG-CAE|CNN-AE|LSTM-AE) \| split (\d)/\d \| b1=([\d.]+) ms/request \| "
           r"b256=([\d.]+) ms/request \| VRAM b256=([\d.]+) MB")
    for m in re.finditer(mau, txt, re.M):
        rows.append({"Model": m.group(1), "Split": int(m.group(2)), "ms_request_b1": float(m.group(3)),
                     "ms_request_b256": float(m.group(4)), "vram_b256_MB": float(m.group(5))})
    return rows


if __name__ == "__main__":
    nguon = sys.argv[1] if len(sys.argv) > 1 else os.path.join("src", "notebook.ipynb")
    nhan = sys.argv[2] if len(sys.argv) > 2 else "srbh"
    nb, mo_ta = doc_notebook(nguon)
    txt = van_ban_output(nb)

    nam, ab = trich_5_split(txt), trich_ablation(txt)
    nam.to_csv(os.path.join(KET_QUA, f"{nhan}_five_seed.csv"), index=False)
    ab.to_csv(os.path.join(KET_QUA, f"{nhan}_ablation.csv"), index=False)

    gpu = sorted(set(g.strip() for g in re.findall(r"NVIDIA GeForce RTX \d+[^\n|]*|Tesla \w+", txt)))
    thong_tin = {
        "nguon": mo_ta,
        "gio_in_trong_notebook": sorted(set(re.findall(r"\d\d/\d\d/2026 \d\d:\d\d:\d\d", txt))),
        "gpu": gpu,
        "nap_checkpoint": txt.count("Nạp checkpoint hợp lệ"),
        "huan_luyen_moi": txt.count("huấn luyện mới"),
        "so_epoch": dem_epoch(txt),
        "do_tre": trich_do_tre(txt),
        "so_dong": {"five_seed": len(nam), "ablation": len(ab)},
    }
    with open(os.path.join(KET_QUA, f"{nhan}_thong_tin.json"), "w", encoding="utf-8") as f:
        json.dump(thong_tin, f, ensure_ascii=False, indent=1)

    print(f"[{nhan}] nguồn: {mo_ta}")
    print(f"  5 split : {len(nam)} dòng — " + ", ".join(f"{k} {v}" for k, v in nam.groupby('Tập').size().items()) if len(nam) else "  5 split : 0 dòng")
    print(f"  ablation: {len(ab)} dòng, split {sorted(ab['Split'].unique()) if len(ab) else []}")
    for ten, e in thong_tin["so_epoch"].items():
        print(f"  epoch {ten:12s}: {e['so_epoch']} / giới hạn {e['gioi_han']}")
    print(f"  độ trễ: {len(thong_tin['do_tre'])} dòng | nạp checkpoint {thong_tin['nap_checkpoint']} | "
          f"huấn luyện mới {thong_tin['huan_luyen_moi']} | GPU {gpu}")
