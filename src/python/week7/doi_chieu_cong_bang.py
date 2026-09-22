"""Đối chiếu điều kiện so sánh giữa MSLG-CAE và LSTM-AE (phần baseline của SV2).

Câu hỏi: LSTM-AE đang ngang/nhỉnh hơn MSLG-CAE trên 5 split — hai mô hình có được
so sánh trong cùng điều kiện không?

Cách làm: nạp thẳng các lớp mô hình và cấu hình TỪ notebook (không chép lại code),
đếm tham số thật và đo thời gian một bước huấn luyện thật trên CPU.

    python src/python/week7/doi_chieu_cong_bang.py

Ghi ra: ket_qua/doi_chieu_cong_bang.json
"""

import ast
import json
import os
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NOTEBOOK = os.path.join(ROOT, "src", "notebook.ipynb")
KET_QUA = os.path.join(HERE, "ket_qua")
os.makedirs(KET_QUA, exist_ok=True)

VOCAB, MAX_LEN, BATCH = 68, 216, 64


def nap_tu_notebook(*tu_khoa):
    """Chạy đúng các cell chứa từ khoá (theo thứ tự trong notebook) để lấy lớp mô hình."""
    cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    khong_gian = {}
    exec("import torch, numpy as np, pandas as pd; import torch.nn as nn; import torch.nn.functional as F; "
         "from torch.utils.data import DataLoader, Dataset, TensorDataset", khong_gian)
    for key in tu_khoa:
        cell = next(c for c in cells if c["cell_type"] == "code" and key in "".join(c["source"]))
        exec(compile("".join(cell["source"]), f"notebook:{key}", "exec"), khong_gian)
    return khong_gian


def nap_cau_hinh(*ten_bien):
    """Lấy giá trị các dict cấu hình trong notebook mà không chạy cả cell.

    Cell `make_dl` có code phụ thuộc môi trường Colab (đường dẫn checkpoint...), nên chỉ
    trích riêng những câu lệnh gán tên cần dùng bằng AST rồi chạy lại các câu lệnh đó.
    """
    cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    can = set(ten_bien) | {"mslg_cfg"}  # các cfg kế thừa nhau qua {**mslg_cfg, ...}
    lenh, khong_gian = [], {}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        try:
            cay = ast.parse(src)
        except SyntaxError:
            continue
        for node in cay.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id in can for t in node.targets):
                lenh.append(ast.get_source_segment(src, node))
    assert lenh, "không tìm thấy cấu hình trong notebook"
    exec(compile((chr(10)).join(lenh), "notebook:cfg", "exec"), khong_gian)
    thieu = [t for t in ten_bien if t not in khong_gian]
    assert not thieu, f"thiếu cấu hình: {thieu}"
    return {t: khong_gian[t] for t in ten_bien}


def dem_tham_so(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def do_thoi_gian(model, loss_fn, so_buoc=6):
    """Một bước huấn luyện thật: forward + backward + optimizer.step trên dữ liệu ngẫu nhiên."""
    ids = torch.randint(2, VOCAB, (BATCH, MAX_LEN))
    ids[:, 150:] = 0
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    giay = []
    for buoc in range(so_buoc):
        bat_dau = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, ids)
        loss.backward()
        optimizer.step()
        giay.append(time.perf_counter() - bat_dau)
    return float(np.median(giay[1:]))  # bỏ bước đầu (khởi động)


if __name__ == "__main__":
    torch.manual_seed(523)
    G = nap_tu_notebook("class MS1DCNNAE", "class CharCE", "class LSTMAE")

    mslg = G["MS1DCNNAE"](VOCAB, 32, (256, 256, 256), (768, 69), (3, 9, 17), use_gate=True)
    lstm = G["LSTMAE"](VOCAB)
    ce = G["CharCE"]()

    bang = {}
    for ten, model in (("MSLG-CAE", mslg), ("LSTM-AE", lstm)):
        ma_hoa = (dem_tham_so(model.embedding)
                  + sum(dem_tham_so(m) for m in (model.branches, model.encoder))
                  if ten == "MSLG-CAE" else
                  dem_tham_so(model.embedding) + dem_tham_so(model.encoder_lstm))
        bang[ten] = {"tong_tham_so": dem_tham_so(model), "tham_so_encoder": ma_hoa,
                     "giay_moi_buoc_cpu": do_thoi_gian(model, lambda m, x: ce(m(x), x))}

    cfg = nap_cau_hinh("mslg_5s_cfg", "mslg_ft_cfg", "lstm_cfg")
    ngan_sach = {
        "MSLG-CAE": {"giai_doan": "Fixed base (tối đa 50 epoch, patience 5) + Adaptive fine-tune 12 epoch",
                     "epoch_toi_da": cfg["mslg_5s_cfg"]["max_epochs"] + cfg["mslg_ft_cfg"]["max_epochs"],
                     "cham_diem": {k: cfg["mslg_ft_cfg"][k] for k in
                                   ("score_fraction", "score_temperature", "score_error_power",
                                    "score_length_power", "latent_weight", "latent_components")}},
        "LSTM-AE": {"giai_doan": "một giai đoạn (tối đa 50 epoch, patience 6)",
                    "epoch_toi_da": cfg["lstm_cfg"]["max_epochs"],
                    "cham_diem": {k: cfg["lstm_cfg"][k] for k in
                                  ("score_fraction", "score_temperature", "score_error_power",
                                   "score_length_power")}}}
    for ten in bang:
        bang[ten].update(ngan_sach[ten])
    bang["MSLG-CAE"]["boi_so_tham_so_so_voi_LSTM"] = round(
        bang["MSLG-CAE"]["tong_tham_so"] / bang["LSTM-AE"]["tong_tham_so"], 2)
    bang["MSLG-CAE"]["boi_so_thoi_gian_so_voi_LSTM"] = round(
        bang["MSLG-CAE"]["giay_moi_buoc_cpu"] / bang["LSTM-AE"]["giay_moi_buoc_cpu"], 2)

    json.dump(bang, open(os.path.join(KET_QUA, "doi_chieu_cong_bang.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    for ten, r in bang.items():
        print(f"{ten:10s} | {r['tong_tham_so']:>9,} tham số (encoder {r['tham_so_encoder']:,}) | "
              f"{r['giay_moi_buoc_cpu']*1000:7.1f} ms/bước (batch {BATCH}, CPU) | {r['giai_doan']}")
        print(f"{'':10s} | chấm điểm: {r['cham_diem']}")
