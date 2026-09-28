"""Mô hình cổ điển nào là điểm nghẽn thời gian? — SV2, Tuần 8.

SV1 báo: chạy đủ 5 split trên Colab T4 mất hơn 6 giờ và hay bị ngắt kết nối. Trước khi
tối ưu thì phải biết thời gian đi đâu. Ba baseline cổ điển chạy trên CPU (sklearn không
dùng GPU) nên chúng có thể là điểm nghẽn thật sự, chứ không phải phần học sâu.

Cách đo: fit từng mô hình ở nhiều cỡ tập Train (2.000 -> 16.000 mẫu), đo thời gian thật,
rồi **ước lượng số mũ tăng trưởng** bằng hồi quy log-log để suy ra chi phí ở 59.563 mẫu
(cỡ tập Train thật). Suy ra chứ không đo trực tiếp, vì đo trực tiếp ở cỡ thật trên máy
CPU này sẽ mất hàng giờ — đúng cái đang cần tránh.

    python src/python/week8/chi_phi_baseline_co_dien.py

Ghi ra: ket_qua/chi_phi_baseline_co_dien.json
"""

import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in ("week3", "week7"):
    sys.path.insert(0, os.path.join(ROOT, "src", "python", p))

from dataloader import create_dataloaders
from doi_chieu_cong_bang import nap_tu_notebook

KET_QUA = os.path.join(HERE, "ket_qua")
CO_MAU = (8000, 16000, 32000)
SO_LAN_LAP = 2          # lặp rồi lấy giá trị NHỎ NHẤT: lần chạy đầu hay bị nhiễu khởi động
N_THAT = 59_563          # cỡ tập Train thật (chỉ Benign)
N_CHAM = 52_500          # cỡ tập Validation/Test thật


def mo_hinh(seed):
    return {
        "Isolation Forest": IsolationForest(n_estimators=800, max_samples=1.0,
                                            max_features=0.5, random_state=seed, n_jobs=2),
        "One-Class SVM": OneClassSVM(kernel="rbf", gamma=1.5, nu=0.005, cache_size=2048),
        "LOF": LocalOutlierFactor(n_neighbors=1, metric="euclidean", novelty=True, n_jobs=2),
    }


def suy_ra(cac_n, cac_giay, n_dich):
    """Hồi quy log-log: giây ≈ a · n^b. Trả về (số mũ b, thời gian suy ra ở n_dich)."""
    b, log_a = np.polyfit(np.log(cac_n), np.log(cac_giay), 1)
    return float(b), float(np.exp(log_a) * n_dich ** b)


if __name__ == "__main__":
    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
        batch_size=128, seed=523)
    vocab = json.load(open(os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
                           encoding="utf-8"))
    G = nap_tu_notebook("def extract_features")
    rng = np.random.default_rng(0)
    train_sub = Subset(train_loader.dataset,
                       rng.choice(len(train_loader.dataset), max(CO_MAU), replace=False).tolist())
    val_sub = Subset(validation_loader.dataset,
                     rng.choice(len(validation_loader.dataset), 5000, replace=False).tolist())
    lay = lambda sub: G["extract_features"](DataLoader(sub, batch_size=128, shuffle=False), vocab)
    x_tr, p_tr, _ = lay(train_sub)
    x_va, p_va, _ = lay(val_sub)
    X_train = np.column_stack((x_tr, p_tr))
    X_val = np.column_stack((x_va, p_va))
    giu = X_train.std(0) > 0
    X_train, X_val = X_train[:, giu], X_val[:, giu]
    print(f"Đặc trưng {X_train.shape[1]} chiều (bản rút gọn: không n-gram/PCA)\n", flush=True)

    ket_qua = {"co_mau": list(CO_MAU), "so_chieu": int(X_train.shape[1]),
               "n_train_that": N_THAT, "n_cham_that": N_CHAM, "do": {}, "suy_ra": {}}
    for ten in mo_hinh(7):
        ket_qua["do"][ten] = []
        for n in CO_MAU:
            fit_lan, cham_lan = [], []
            for _ in range(SO_LAN_LAP):
                model = mo_hinh(7)[ten]
                t0 = time.perf_counter(); model.fit(X_train[:n]); fit_lan.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); model.decision_function(X_val); cham_lan.append(time.perf_counter() - t0)
            giay_fit, giay_cham = min(fit_lan), min(cham_lan)
            ket_qua["do"][ten].append({"n": n, "giay_fit": giay_fit,
                                       "giay_cham_5000_mau": giay_cham})
            print(f"  {ten:18s} n={n:>6,} | fit {giay_fit:7.1f}s | chấm 5.000 mẫu {giay_cham:6.1f}s"
                  .replace(",", "."), flush=True)
        b_fit, fit_that = suy_ra(CO_MAU, [r["giay_fit"] for r in ket_qua["do"][ten]], N_THAT)
        b_cham, cham_that = suy_ra(CO_MAU, [r["giay_cham_5000_mau"] for r in ket_qua["do"][ten]],
                                   N_THAT)
        cham_that *= N_CHAM / 5000 * 2      # Validation + Test ở cỡ thật
        ket_qua["suy_ra"][ten] = {"so_mu_fit": b_fit, "giay_fit_o_n_that": fit_that,
                                  "so_mu_cham": b_cham, "giay_cham_val_test_that": cham_that,
                                  "phut_moi_split": (fit_that + cham_that) / 60}
        if b_fit < 0.8:   # tăng chậm hơn tuyến tính là dấu hiệu phép đo còn nhiễu, không phải quy luật
            ket_qua["suy_ra"][ten]["canh_bao"] = (
                f"số mũ fit = {b_fit:.2f} < 0,8 — phép đo ở các cỡ này còn nhiễu, "
                f"chỉ nên đọc là 'chi phí nhỏ', đừng dùng con số suy ra")
            print(f"  [!] {ket_qua['suy_ra'][ten]['canh_bao']}", flush=True)
        print(f"  -> {ten}: fit ~ n^{b_fit:.2f}; suy ra ở {N_THAT:,} mẫu: "
              f"{fit_that / 60:.1f} phút fit + {cham_that / 60:.1f} phút chấm = "
              f"{ket_qua['suy_ra'][ten]['phut_moi_split']:.1f} phút/split\n"
              .replace(",", "."), flush=True)

    os.makedirs(KET_QUA, exist_ok=True)
    json.dump(ket_qua, open(os.path.join(KET_QUA, "chi_phi_baseline_co_dien.json"), "w",
                            encoding="utf-8"), indent=1, ensure_ascii=False)
    tong = sum(r["phut_moi_split"] for r in ket_qua["suy_ra"].values())
    print(f"Tổng 3 baseline cổ điển: ~{tong:.0f} phút/split, ~{tong * 5 / 60:.1f} giờ cho 5 split")
    print("(Số suy ra từ đặc trưng rút gọn trên CPU máy cá nhân — dùng để so tương đối "
          "giữa các mô hình, không phải dự báo chính xác thời gian Colab.)")
    print("DONE")
