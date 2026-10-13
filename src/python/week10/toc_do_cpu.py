"""Một bước huấn luyện trên CPU mất bao lâu — để quyết định chạy gì trên laptop, gì trên GPU.

SV2, Tuần 10. Dùng đúng class mô hình trong `src/notebook.ipynb` (không viết lại), batch 256,
dữ liệu benign thật. Với MSLG-CAE có tính thêm lượt encode bản tăng cường cho L_con.

Từ thời gian một batch suy ra thời gian một epoch (Train có ~59.563 mẫu benign = 233 batch),
rồi nhân với số epoch thực chạy lấy từ ket_qua/srbh_thong_tin.json để ước lượng một split.

LƯU Ý: chỉ đo khi máy rảnh, và để ý NGUỒN ĐIỆN — laptop chạy pin bị giảm xung, đo ra chậm hơn
khoảng 40% so với khi cắm sạc (script tự ghi trạng thái nguồn vào kết quả). Đây là cận dưới:
chưa tính lượt Validation sau mỗi epoch.

Cách chạy (từ thư mục gốc repo):  python src/python/week10/toc_do_cpu.py
Ghi ra: ket_qua/toc_do_cpu.json
"""

import json
import os
import platform
import statistics
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
BATCH, SO_LAN_KHOI_DONG, SO_LAN_DO = 256, 2, 6


def nguon_dien():
    try:
        import psutil
        pin = psutil.sensors_battery()
        if pin is None:
            return "máy bàn / không có pin"
        return f"{'cắm sạc' if pin.power_plugged else 'chạy pin'} ({pin.percent:.0f}%)"
    except Exception:
        return "không xác định"


def nap_class_tu_notebook():
    with open(os.path.join(ROOT, "src", "notebook.ipynb"), encoding="utf-8") as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    g = {"torch": torch, "nn": nn, "F": F, "np": np}
    for dau in ("class LatentFeatureGate", "def char_ce_tokens", "class LSTMAE"):
        exec(next(c for c in cells if dau in c), g)
    return g


if __name__ == "__main__":
    g = nap_class_tu_notebook()
    torch.manual_seed(0)
    with np.load(os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz")) as d:
        x_all, y = d["X"], d["y_binary"]
    vocab = int(x_all.max()) + 1
    x = torch.as_tensor(x_all[y == 0][:BATCH], dtype=torch.long)

    with open(os.path.join(KET_QUA, "srbh_thong_tin.json"), encoding="utf-8") as f:
        thong_tin = json.load(f)
    so_epoch = {k: float(np.mean(v["so_epoch"])) for k, v in thong_tin["so_epoch"].items()}
    n_train = 59563                                     # in ra bởi make_loaders trong notebook
    so_batch = -(-n_train // BATCH)

    ce = g["CharCE"]()
    cau_hinh = {
        "MSLG-CAE": (lambda: g["MS1DCNNAE"](vocab, 32, (256, 256, 256), (768, 69), (3, 9, 17), use_gate=True), True),
        "CNN-AE": (lambda: g["MS1DCNNAE"](vocab, 32, (576,), (768, 69), (17,), use_gate=False), False),
        "LSTM-AE": (lambda: g["LSTMAE"](vocab), False),
    }
    ket = {"may": platform.processor(), "nguon_dien": nguon_dien(), "so_luong_torch": torch.get_num_threads(), "batch": BATCH,
           "so_batch_moi_epoch": so_batch, "mo_hinh": {}}
    for ten, (tao, co_lcon) in cau_hinh.items():
        m = tao()
        opt = torch.optim.Adam(m.parameters(), 1e-3)

        def buoc():
            opt.zero_grad()
            if co_lcon:                                  # L_con cần encode thêm bản tăng cường x'
                out, z, _ = m(x, return_latent=True)
                z2, _ = m.encode(x.masked_fill(torch.rand(x.shape) < 0.05, 1))
                loss = ce(out, x) + 0.1 * (z - z2).pow(2).mean()
            else:
                loss = ce(m(x), x)
            loss.backward()
            opt.step()

        for _ in range(SO_LAN_KHOI_DONG):
            buoc()
        giay = []
        for _ in range(SO_LAN_DO):
            t0 = time.perf_counter()
            buoc()
            giay.append(time.perf_counter() - t0)
        s = statistics.median(giay)
        epoch = so_epoch[ten] + (so_epoch.get("MSLG-CAE FT", 0) if ten == "MSLG-CAE" else 0)
        ket["mo_hinh"][ten] = {"giay_moi_batch": s, "phut_moi_epoch": s * so_batch / 60,
                               "so_epoch_thuc_chay": epoch, "gio_moi_split": s * so_batch * epoch / 3600}
        print(f"{ten:9s} {s * 1000:6.0f} ms/batch | 1 epoch ≈ {s * so_batch / 60:5.1f} phút | "
              f"{epoch:.0f} epoch ≈ {s * so_batch * epoch / 3600:5.1f} giờ/split")
    ket["tong_gio_moi_split"] = sum(v["gio_moi_split"] for v in ket["mo_hinh"].values())
    print(f"Tổng 3 mô hình học sâu ≈ {ket['tong_gio_moi_split']:.0f} giờ/split trên CPU này | nguồn: {ket['nguon_dien']}")
    with open(os.path.join(KET_QUA, "toc_do_cpu.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
