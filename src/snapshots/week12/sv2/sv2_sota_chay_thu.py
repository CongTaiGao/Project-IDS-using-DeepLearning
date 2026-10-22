"""Chạy thử Deep SVDD và MemAE (sv2_sota_mo_hinh.py) trên SR-BH 2020 — SV2, Tuần 12. BẢN NHÁP, nhánh test.

Mục đích: kiểm tra code chạy đúng trên dữ liệu thật của đề tài, KHÔNG phải số liệu chính thức (máy SV2 chỉ có CPU nên
chạy quy mô rút gọn). Số chính thức lấy từ lượt chốt của SV1 trên GPU, đủ 5 split và 30 epoch.

Tiền xử lý dùng ĐÚNG các hàm của notebook (prep_web, split_web, encode_char_level, CharDataset), đọc thẳng mã nguồn từ
src/notebook.ipynb, nên dữ liệu chia giống hệt lượt chạy của SV1 (cùng split seed).

Cách chạy (từ thư mục gốc repo):
    python src/snapshots/week12/sv2/sv2_sota_chay_thu.py --n_train 8000 --n_eval 6000 --epochs 3
Ghi ra: src/snapshots/week12/sv2/ket_qua/sota_chay_thu.json
"""

import argparse
import ast
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
import sv2_sota_mo_hinh as sota  # noqa: E402

CAN_LAY = ("prep_web", "split_web", "encode_char_level", "CharDataset")


def nap_ham_notebook(duong_dan):
    """Lấy nguyên văn các hàm/lớp cần dùng từ notebook, exec vào một namespace riêng."""
    ns = {"np": np, "pd": pd, "re": re, "torch": torch, "Dataset": Dataset, "train_test_split": train_test_split}
    cells = json.load(open(duong_dan, encoding="utf-8"))["cells"]
    da_lay = set()
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in CAN_LAY:
                exec(compile(ast.Module([node], []), "notebook", "exec"), ns)
                da_lay.add(node.name)
    assert da_lay == set(CAN_LAY), f"thiếu hàm trong notebook: {set(CAN_LAY) - da_lay}"
    return ns


def recall_tai_fpr(y_val, s_val, y_test, s_test, fpr=0.10):
    neg = np.sort(s_val[y_val == 0])
    t = np.nextafter(neg[len(neg) - int(np.floor(len(neg) * fpr)) - 1], np.inf)
    return float((s_test[y_test == 1] >= t).mean()), float((s_test[y_test == 0] >= t).mean())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_seed", type=int, default=986923)
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--n_eval", type=int, default=6000, help="số mẫu Val và Test giữ lại (phân tầng)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mo_hinh", nargs="+", default=["Deep SVDD", "MemAE"])
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    ns = nap_ham_notebook(os.path.join(ROOT, "src", "notebook.ipynb"))
    t0 = time.perf_counter()
    ns["web_data"] = web_data = ns["prep_web"](os.path.join(ROOT, "datasets", "SR-BH 2020", "data_capec_multilabel.csv"))
    ids, vocab, max_len = ns["split_web"](args.split_seed)
    y = web_data["000 - Normal"].eq(0).to_numpy(dtype="int8")
    x = np.asarray([ns["encode_char_level"](t, vocab, max_len) for t in web_data["normalized_request"]], dtype="int16")
    print(f"Tiền xử lý {time.perf_counter() - t0:.0f} s | mẫu {len(web_data):,} | Train benign {len(ids[0]):,} | "
          f"Val {len(ids[1]):,} | Test {len(ids[2]):,} | vocab {len(vocab)}")

    rng = np.random.default_rng(args.split_seed)
    ids_tr = np.sort(rng.choice(ids[0], min(args.n_train, len(ids[0])), replace=False))
    rut = [np.sort(train_test_split(r, train_size=min(args.n_eval, len(r) - 2), stratify=y[r],
                                    random_state=args.split_seed)[0]) for r in ids[1:]]
    loaders = [DataLoader(ns["CharDataset"](x, y, r), batch_size=256, shuffle=(i == 0),
                          generator=torch.Generator().manual_seed(args.split_seed) if i == 0 else None)
               for i, r in enumerate([ids_tr, *rut])]

    sota.DEEP_SVDD_CFG.update(ae_max_epochs=args.epochs, max_epochs=args.epochs,
                              ae_lr_milestone=max(1, round(0.7 * args.epochs)), lr_milestone=max(1, round(0.6 * args.epochs)))
    sota.MEMAE_CFG.update(max_epochs=args.epochs)
    import sv2_neutral_ad
    sv2_neutral_ad.NEUTRAL_CFG.update(max_epochs=args.epochs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ket = {"cau_hinh": vars(args), "thiet_bi": str(device), "torch": torch.__version__,
           "n": {"train": len(ids_tr), "val": len(rut[0]), "test": len(rut[1])}, "mo_hinh": {}}
    for ten in args.mo_hinh:
        print(f"\n===== {ten} =====")
        r = sota.chay_sota(ten, *loaders, len(vocab), device, args.split_seed, max_len)
        assert (r["y_val"] == y[rut[0]]).all() and (r["y_test"] == y[rut[1]]).all(), "lệch thứ tự nhãn"
        rec, fpr = recall_tai_fpr(r["y_val"], r["s_val"], r["y_test"], r["s_test"])
        ket["mo_hinh"][ten] = {"auroc_val": float(roc_auc_score(r["y_val"], r["s_val"])),
                               "auroc_test": float(roc_auc_score(r["y_test"], r["s_test"])),
                               "recall_test_fpr10": rec, "fpr_test": fpr, "epoch_chon": int(r["selected_epoch"]),
                               "so_tham_so": int(r["n_params"]), "thoi_gian_s": round(r["train_time"], 1),
                               "lich_su": r["history"].round(6).to_dict("records")}
        k = ket["mo_hinh"][ten]
        print(f"--> {ten}: AUROC Val {k['auroc_val']:.4f} | AUROC Test {k['auroc_test']:.4f} | Recall Test @FPR<=10% "
              f"{rec:.4f} (FPR {fpr:.3f}) | {k['so_tham_so']:,} tham số | {k['thoi_gian_s']:.0f} s")

    os.makedirs(os.path.join(HERE, "ket_qua"), exist_ok=True)
    hau_to = "" if args.mo_hinh == ["Deep SVDD", "MemAE"] else "_" + "_".join(m.replace(" ", "") for m in args.mo_hinh)
    with open(os.path.join(HERE, "ket_qua", f"sota_chay_thu{hau_to}.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
