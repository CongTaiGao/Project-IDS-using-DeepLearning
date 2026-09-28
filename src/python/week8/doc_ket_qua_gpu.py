"""Đọc output nguyên văn của lần đo trên Colab T4 -> JSON, để vẽ hình và lập bảng.

Phép đo GPU chạy trên Colab nên máy này không có file JSON gốc; thay vào đó lưu **nguyên
văn output** (`ket_qua/do_do_suy_luan_t4_output.txt`) rồi phân tích lại bằng code. Như vậy
số trong log/báo cáo vẫn truy được về nguồn, và nếu chạy lại trên Colab thì chỉ cần thay
file text là mọi bảng/hình cập nhật theo.

    python src/python/week8/doc_ket_qua_gpu.py

Ghi ra: ket_qua/do_do_suy_luan_cuda.json (cùng cấu trúc với bản CPU)
"""

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA = os.path.join(HERE, "ket_qua")
NGUON = os.path.join(KET_QUA, "do_do_suy_luan_t4_output.txt")

DONG = re.compile(r"^\s*([\w-]+)\s+batch\s+(\d+)\s+\|\s+([\d.]+) ms/request\s+\|\s+"
                  r"([\d.]+) request/s(?:\s+\|\s+VRAM đỉnh (\d+) MB)?\s*$")
TONG = re.compile(r"^\s*([\w-]+)\s+[\d.]+ ms/request \([\d.]+× so với [\w-]+\) \|\s+"
                  r"([\d.,]+) tham số \|\s+([\d.]+) MB\s*$")


if __name__ == "__main__":
    text = open(NGUON, encoding="utf-8").read()
    thiet_bi = re.search(r"Thiết bị: (.+?) \| torch (\S+)", text)
    assert thiet_bi, "không đọc được dòng thiết bị"

    mo_hinh = {}
    for line in text.splitlines():
        m = DONG.match(line)
        if m:
            ten, batch, ms, rps, vram = m.groups()
            hang = mo_hinh.setdefault(ten, {"theo_batch": []})
            muc = {"batch": int(batch), "ms_moi_request": float(ms),
                   "ms_moi_batch": float(ms) * int(batch),
                   "request_moi_giay": float(rps)}
            if vram:
                muc["vram_dinh_MB"] = float(vram)
            hang["theo_batch"].append(muc)
            continue
        m = TONG.match(line)
        if m:
            ten, tham_so, mb = m.groups()
            mo_hinh.setdefault(ten, {"theo_batch": []}).update(
                tham_so=int(tham_so.replace(".", "").replace(",", "")),
                dung_luong_trong_so_MB=float(mb))

    assert mo_hinh and all(r["theo_batch"] for r in mo_hinh.values()), "không đọc được số nào"
    ket_qua = {"thiet_bi": thiet_bi.group(1), "loai_thiet_bi": "cuda",
               "torch": thiet_bi.group(2), "max_len": 216,
               "nguon": "chạy trên Google Colab, output lưu ở " + os.path.basename(NGUON),
               "mo_hinh": mo_hinh}
    duong_dan = os.path.join(KET_QUA, "do_do_suy_luan_cuda.json")
    json.dump(ket_qua, open(duong_dan, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print(f"Thiết bị: {ket_qua['thiet_bi']} | torch {ket_qua['torch']}")
    for ten, h in mo_hinh.items():
        mo_ta = " | ".join(
            "batch {}: {:.3f} ms{}".format(
                r["batch"], r["ms_moi_request"],
                " ({:.0f} MB)".format(r["vram_dinh_MB"]) if "vram_dinh_MB" in r else "")
            for r in h["theo_batch"])
        print(f"  {ten:10s} {mo_ta}")
    print("Đã ghi:", duong_dan)
