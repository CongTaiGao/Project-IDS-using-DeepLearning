"""Chạy một mô hình đối chứng đủ 5 split trên Google Colab — SV2, Tuần 12. BẢN NHÁP, nhánh test.

Dùng cho NeuTraL AD biến thể "mul" (sv2_neutral_ad.NEUTRAL_CFG_MUL) sau khi lượt "residual" của SV1 suy biến.
Quy trình giống lượt GPU của SV1 (sota_results.csv): tiền xử lý và chia split bằng ĐÚNG các hàm của notebook (đọc thẳng
từ notebook.ipynb), DataLoader như make_loaders (lô 256, Train xáo trộn với generator theo split seed), seed khởi tạo =
split seed, Train chỉ benign, trần 30 epoch, patience 10, checkpoint theo loss benign của Validation, ngưỡng T* chọn
trên Validation bằng eval_t (F1 lớn nhất với FPR <= 10%).

An toàn khi Colab ngắt giữa chừng: mỗi split xong là ghi ngay ra --ket_qua (nên đặt trong Google Drive); chạy lại cùng
lệnh thì các split đã có file điểm thô được bỏ qua. Trước khi huấn luyện, ID mẫu Validation/Test được so với
ids_chuan.npz (lấy từ lượt GPU của SV1); lệch là dừng ngay.

Cách chạy (trong thư mục chứa các file của gói):
    python sv2_sota_colab.py --ket_qua /content/drive/MyDrive/colab_neutral_mul/ket_qua_chinh_thuc
    python sv2_sota_colab.py --splits 1 --max_epochs 2 --ket_qua .../kiem_tra_nhanh      # kiểm tra nhanh
    python sv2_sota_colab.py --splits 1 --max_epochs 1 --n_train 512 --n_eval 512 ...     # chạy thử code trên CPU
"""

import argparse
import ast
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sv2_neutral_ad  # noqa: E402
import sv2_sota_mo_hinh as sota  # noqa: E402
from sv2_sota_chay_thu import nap_ham_notebook  # noqa: E402

SPLIT_SEEDS = (986923, 553058, 217872, 778667, 175094)
CFG = {"NeuTraL AD (mul)": sv2_neutral_ad.NEUTRAL_CFG_MUL, "NeuTraL AD": sv2_neutral_ad.NEUTRAL_CFG}


def tim_csv(thu_muc, ten_csv="data_capec_multilabel.csv", ten_zip="SR-BH 2020.zip"):
    """Như find_csv của notebook: tìm file CSV, chưa có thì giải nén."""
    for _ in range(2):
        for goc, _, files in os.walk(thu_muc):
            if ten_csv in files:
                return os.path.join(goc, ten_csv)
        with zipfile.ZipFile(os.path.join(thu_muc, ten_zip)) as f:
            f.extractall(thu_muc)
    raise FileNotFoundError(ten_csv)


def ten_file(ten):
    return ten.replace(" ", "_").replace("(", "").replace(")", "")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ket_qua", required=True, help="thư mục ghi kết quả (nên nằm trong Google Drive)")
    ap.add_argument("--mo_hinh", default="NeuTraL AD (mul)", choices=sorted(CFG))
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--max_epochs", type=int, default=None, help="chỉ dùng khi kiểm tra nhanh")
    ap.add_argument("--n_train", type=int, default=None, help="chỉ dùng khi chạy thử code")
    ap.add_argument("--n_eval", type=int, default=None, help="chỉ dùng khi chạy thử code")
    ap.add_argument("--du_lieu", default=HERE, help="thư mục chứa SR-BH 2020.zip")
    ap.add_argument("--notebook", default=os.path.join(HERE, "notebook.ipynb"))
    ap.add_argument("--ids_chuan", default=os.path.join(HERE, "ids_chuan.npz"))
    args = ap.parse_args()

    cfg = CFG[args.mo_hinh]
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs
    rut_gon = args.n_train is not None or args.n_eval is not None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    os.makedirs(args.ket_qua, exist_ok=True)
    tf = ten_file(args.mo_hinh)
    print(f"Mô hình: {args.mo_hinh} | thiết bị: {gpu} | torch {torch.__version__} | cấu hình: {cfg}")
    if rut_gon or args.max_epochs:
        print("!!! LƯỢT KIỂM TRA, KHÔNG PHẢI SỐ LIỆU CHÍNH THỨC")

    ns = nap_ham_notebook(args.notebook)
    # eval_t (ngưỡng T*) lấy nguyên văn từ notebook như các hàm tiền xử lý; cần thêm các hàm sklearn nó gọi
    ns.update(precision_recall_curve=precision_recall_curve, confusion_matrix=confusion_matrix,
              accuracy_score=accuracy_score, precision_score=precision_score, recall_score=recall_score,
              f1_score=f1_score, fbeta_score=fbeta_score, roc_auc_score=roc_auc_score,
              average_precision_score=average_precision_score)
    for cell in json.load(open(args.notebook, encoding="utf-8"))["cells"]:
        src = "".join(cell["source"]) if cell["cell_type"] == "code" else ""
        if "def eval_t(" in src:
            for node in ast.parse(src).body:
                if isinstance(node, ast.FunctionDef) and node.name == "eval_t":
                    exec(compile(ast.Module([node], []), "notebook", "exec"), ns)
    assert "eval_t" in ns, "không tìm thấy eval_t trong notebook"

    t0 = time.perf_counter()
    ns["web_data"] = web_data = ns["prep_web"](tim_csv(args.du_lieu))
    y = web_data["000 - Normal"].eq(0).to_numpy(dtype="int8")
    chuan = np.load(args.ids_chuan)
    print(f"Tiền xử lý {time.perf_counter() - t0:.0f} s | {len(web_data):,} mẫu")

    for split_no in args.splits:
        split_seed = SPLIT_SEEDS[split_no - 1]
        f_npz = os.path.join(args.ket_qua, f"raw_scores_split{split_no}_{tf}.npz")
        if os.path.exists(f_npz):
            print(f"\n===== SPLIT {split_no}: đã có {os.path.basename(f_npz)}, bỏ qua =====")
            continue
        print(f"\n===== SPLIT {split_no} | split_seed={split_seed} =====")
        ids, vocab, max_len = ns["split_web"](split_seed)
        assert int(chuan[f"split{split_no}_seed"]) == split_seed
        for i, ten in ((1, "val"), (2, "test")):
            assert np.array_equal(ids[i], chuan[f"split{split_no}_{ten}_ids"]), f"ID {ten} lệch với lượt GPU của SV1"
            assert np.array_equal(y[ids[i]], chuan[f"split{split_no}_y_{ten}"]), f"nhãn {ten} lệch với lượt GPU của SV1"
        print(f"ID và nhãn Validation/Test khớp lượt GPU của SV1 | Train benign {len(ids[0]):,} | "
              f"Val {len(ids[1]):,} | Test {len(ids[2]):,} | vocab {len(vocab)}")
        if rut_gon:
            rng = np.random.default_rng(split_seed)
            ids[0] = np.sort(rng.choice(ids[0], min(args.n_train or len(ids[0]), len(ids[0])), replace=False))
            for i in (1, 2):
                if args.n_eval and args.n_eval < len(ids[i]):
                    ids[i] = np.sort(train_test_split(ids[i], train_size=args.n_eval, stratify=y[ids[i]],
                                                      random_state=split_seed)[0])

        x = np.asarray([ns["encode_char_level"](t, vocab, max_len) for t in web_data["normalized_request"]],
                       dtype="int16")
        # như reset_seed + make_loaders của notebook; seed khởi tạo = split seed
        np.random.seed(split_seed)
        torch.manual_seed(split_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(split_seed)
        loaders = [DataLoader(ns["CharDataset"](x, y, r), batch_size=256, shuffle=(i == 0),
                              pin_memory=device.type == "cuda",
                              generator=torch.Generator().manual_seed(split_seed) if i == 0 else None)
                   for i, r in enumerate(ids)]

        r = sota.chay_sota(args.mo_hinh, *loaders, len(vocab), device, split_seed, max_len)
        assert (r["y_val"] == y[ids[1]]).all() and (r["y_test"] == y[ids[2]]).all(), "lệch thứ tự nhãn"
        _, rows = ns["eval_t"](r["y_val"], r["s_val"], r["y_test"], r["s_test"], beta=1.0, max_fpr=0.10)
        for row in rows:
            row.update({"Split": split_no, "Split Seed": split_seed, "Seed": split_seed, "Model": args.mo_hinh,
                        "Selected Epoch": int(r["selected_epoch"]), "Train Seconds": r["train_time"],
                        "Batch Size": 256, "Params": int(r["n_params"])})
        cd = r["chan_doan"]
        tom_tat = {"split": split_no, "split_seed": split_seed, "gpu": gpu, "torch": torch.__version__, "cau_hinh": cfg,
                   "rut_gon": rut_gon, "dcl_day_ly_thuyet": r["dcl_day"], "chan_doan_val_benign": cd,
                   "ket_qua": rows}
        r["history"].to_csv(os.path.join(args.ket_qua, f"history_split{split_no}_{tf}.csv"), index=False)
        # SeqNets tạo 12 encoder nhưng chỉ enc[0] được dùng: chỉ lưu phần dùng (nạp lại với strict=False)
        trong_so = {k: v for k, v in r["model"].state_dict().items() if k.startswith(("net.enc.0.", "net.trans."))}
        torch.save(trong_so, os.path.join(args.ket_qua, f"checkpoint_split{split_no}_{tf}.pt"))
        with open(os.path.join(args.ket_qua, f"tom_tat_split{split_no}_{tf}.json"), "w", encoding="utf-8") as f:
            json.dump(tom_tat, f, ensure_ascii=False, indent=1, default=float)
        # ghi file điểm thô SAU CÙNG: có file này nghĩa là split đã xong trọn vẹn
        np.savez_compressed(f_npz, s_val=r["s_val"], s_test=r["s_test"], y_val=r["y_val"], y_test=r["y_test"],
                            val_ids=ids[1], test_ids=ids[2], split_seed=split_seed,
                            selected_epoch=int(r["selected_epoch"]))

        test = rows[1]
        print(f"--> split {split_no}: Recall {test['Recall']:.4f} | AUROC {test['AUROC']:.4f} | FPR {test['FPR']:.4f} | "
              f"epoch chọn {r['selected_epoch']} | {r['train_time']:.0f} s")
        print(f"    val loss benign tốt nhất {r['history']['Val loss benign'].min():.6f} | "
              f"đáy lý thuyết {r['dcl_day']:.6f}")
        print(f"    cosine giữa hai mẫu khác nhau (benign Val): đầu vào {cd['cos_cheo_dau_vao']:.3f} | "
              f"x_T {min(cd['cos_cheo_x_T']):.3f}–{max(cd['cos_cheo_x_T']):.3f} | z gốc {cd['cos_cheo_z_goc']:.3f} | "
              f"z view {min(cd['cos_cheo_z_view']):.3f}–{max(cd['cos_cheo_z_view']):.3f}")

    # Gộp mọi split đã xong (kể cả từ các phiên Colab trước)
    tat_ca = []
    for split_no in range(1, 6):
        f = os.path.join(args.ket_qua, f"tom_tat_split{split_no}_{tf}.json")
        if os.path.exists(f) and os.path.exists(os.path.join(args.ket_qua, f"raw_scores_split{split_no}_{tf}.npz")):
            tat_ca += json.load(open(f, encoding="utf-8"))["ket_qua"]
    if tat_ca:
        df = pd.DataFrame(tat_ca)
        df.to_csv(os.path.join(args.ket_qua, "sota_results.csv"), index=False)
        cot = ["Recall", "F1", "AUROC", "AUPRC", "Precision", "FPR"]
        tk = df.groupby("Tập")[cot].agg(["mean", "std"])
        tk.to_csv(os.path.join(args.ket_qua, "test_mean_std.csv"))
        print(f"\nĐã xong {df['Split'].nunique()}/5 split:\n{tk.round(4).to_string()}")
