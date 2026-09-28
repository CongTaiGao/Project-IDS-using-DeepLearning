"""Chốt ngưỡng T* theo nhiều chính sách và đo độ ổn định khi chuyển tập — SV2, Tuần 8.

Kế hoạch Tuần 8 yêu cầu "script tự động chốt ngưỡng T* từ Validation Set". Hiện notebook
chỉ có một chính sách: `argmax F2` trên Validation. Tuần 7 SV2 đã chỉ ra hai vấn đề của
cách này:

    - Đường F2 rất phẳng quanh cực đại, nên `argmax F2` có thể nhảy xa giữa các lần chạy
      mà F2 gần như không đổi, kéo theo FPR đổi mạnh (Isolation Forest: FPR 0,18 -> 0,52).
    - Với tỉ lệ tấn công 75,7%, F2 tại `argmax` chỉ nhỉnh hơn mức "báo tất cả là tấn công".

Module này bổ sung các chính sách chốt ngưỡng khác và đo xem ngưỡng có **giữ được cam kết**
khi sang tập khác hay không:

    max_f1 / max_f2          - tối đa F1 hoặc F2 (như hiện tại)
    fpr<=x                   - ngưỡng thấp nhất mà FPR không vượt x (ưu tiên vận hành)
    recall>=x                - ngưỡng cao nhất mà Recall không dưới x (ưu tiên không bỏ sót)
    precision>=x             - ngưỡng thấp nhất mà Precision không dưới x

Chạy thử trên điểm thô đã lưu (Tuần 6: MSLG-CAE; Tuần 7: LSTM-AE), chia đôi tập theo
cách cố định: nửa A đóng vai Validation (chốt ngưỡng), nửa B đóng vai Test (kiểm tra).

    python src/python/week8/chot_nguong.py

Ghi ra: ket_qua/chot_nguong.json
"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
DIEM_W6 = os.path.join(ROOT, "src", "python", "week6", "ket_qua", "diem_tho")
DIEM_W7 = os.path.join(ROOT, "src", "python", "week7", "ket_qua", "diem_tho")

CHINH_SACH = ("max_f1", "max_f2", "fpr<=0.05", "fpr<=0.10", "fpr<=0.20",
              "recall>=0.95", "recall>=0.99", "precision>=0.95")


def _f_beta(precision, recall, beta):
    mau = beta ** 2 * precision + recall
    return np.divide((1 + beta ** 2) * precision * recall, mau,
                     out=np.zeros_like(mau), where=mau > 0)


def chot_nguong(labels, scores, chinh_sach):
    """Trả về ngưỡng T* theo chính sách. Nếu không đạt được ràng buộc thì trả về None."""
    thu_tu = np.argsort(-scores, kind="stable")      # điểm cao = bất thường hơn
    s = scores[thu_tu]
    y = labels[thu_tu]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tong_duong, tong_am = int((labels == 1).sum()), int((labels == 0).sum())
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(tong_duong, 1)
    fpr = fp / max(tong_am, 1)

    if chinh_sach in ("max_f1", "max_f2"):
        beta = 1.0 if chinh_sach == "max_f1" else 2.0
        return float(s[int(np.argmax(_f_beta(precision, recall, beta)))])
    if chinh_sach.startswith("fpr<="):
        gioi_han = float(chinh_sach.split("<=")[1])
        hop_le = np.flatnonzero(fpr <= gioi_han)          # lấy ngưỡng THẤP nhất còn đạt
        return float(s[hop_le[-1]]) if len(hop_le) else None
    if chinh_sach.startswith("recall>="):
        muc = float(chinh_sach.split(">=")[1])
        hop_le = np.flatnonzero(recall >= muc)            # ngưỡng CAO nhất còn đạt
        return float(s[hop_le[0]]) if len(hop_le) else None
    if chinh_sach.startswith("precision>="):
        muc = float(chinh_sach.split(">=")[1])
        hop_le = np.flatnonzero(precision >= muc)
        return float(s[hop_le[-1]]) if len(hop_le) else None
    raise ValueError(f"Chính sách lạ: {chinh_sach}")


def danh_gia(labels, scores, nguong):
    pred = (scores >= nguong).astype(int)
    am = labels == 0
    return {"T_sao": float(nguong),
            "Precision": float(precision_score(labels, pred, zero_division=0)),
            "Recall": float(recall_score(labels, pred, zero_division=0)),
            "F1": float(f1_score(labels, pred, zero_division=0)),
            "F2": float(fbeta_score(labels, pred, beta=2, zero_division=0)),
            "FPR": float((pred[am] == 1).mean()),
            "so_bao_dong_gia": int((pred[am] == 1).sum()),
            "so_bo_sot": int((pred[~am] == 0).sum())}


def chia_doi(labels, seed=523):
    """Chia cố định thành nửa A (chốt ngưỡng) và nửa B (kiểm tra), giữ tỉ lệ nhãn."""
    rng = np.random.default_rng(seed)
    a = np.zeros(len(labels), dtype=bool)
    for nhan in (0, 1):
        chi_so = np.flatnonzero(labels == nhan)
        a[rng.choice(chi_so, len(chi_so) // 2, replace=False)] = True
    return a, ~a


def nap_diem():
    """Điểm thô đã lưu: MSLG-CAE (Tuần 6, cấu hình C2) và LSTM-AE (Tuần 7)."""
    nguon = {}
    for thu_muc, tien_to, ten in ((DIEM_W6, "C2_", "MSLG-CAE (C2)"), (DIEM_W7, "LSTM_", "LSTM-AE")):
        if not os.path.isdir(thu_muc):
            continue
        for f in sorted(os.listdir(thu_muc)):
            if f.startswith(tien_to) and f.endswith(".npz"):
                with np.load(os.path.join(thu_muc, f)) as d:
                    nguon.setdefault(ten, []).append((f, d["scores"], d["labels"]))
    return nguon


if __name__ == "__main__":
    os.makedirs(KET_QUA, exist_ok=True)
    nguon = nap_diem()
    assert nguon, "không tìm thấy điểm thô đã lưu"
    ket_qua = []
    for ten, danh_sach in nguon.items():
        print(f"===== {ten} ({len(danh_sach)} seed) =====")
        print(f"{'Chính sách':<16}{'T* (nửa A)':>12}{'Recall B':>10}{'Precision B':>13}"
              f"{'F2 B':>9}{'FPR B':>9}{'lệch FPR':>10}{'Báo nhầm/10k':>14}")
        for chinh_sach in CHINH_SACH:
            hang = []
            for f, scores, labels in danh_sach:
                a, b = chia_doi(labels)
                T = chot_nguong(labels[a], scores[a], chinh_sach)
                if T is None:
                    continue
                tren_a = danh_gia(labels[a], scores[a], T)
                tren_b = danh_gia(labels[b], scores[b], T)
                hang.append({"file": f, "chinh_sach": chinh_sach, "T_sao": T,
                             "tren_A": tren_a, "tren_B": tren_b,
                             "lech_FPR": tren_b["FPR"] - tren_a["FPR"]})
            if not hang:
                print(f"{chinh_sach:<16}{'không đạt được ràng buộc':>60}")
                continue
            tb = lambda k: float(np.mean([h["tren_B"][k] for h in hang]))
            lech = float(np.mean([abs(h["lech_FPR"]) for h in hang]))
            print(f"{chinh_sach:<16}{np.mean([h['T_sao'] for h in hang]):>12.4f}"
                  f"{tb('Recall'):>10.4f}{tb('Precision'):>13.4f}{tb('F2'):>9.4f}"
                  f"{tb('FPR'):>9.4f}{lech:>10.4f}{tb('FPR') * 10000:>14.0f}")
            ket_qua.extend(hang)
        print()

    json.dump({"ghi_chu": "nửa A = chốt ngưỡng (vai Validation), nửa B = kiểm tra (vai Test)",
               "chinh_sach": list(CHINH_SACH), "ket_qua": ket_qua},
              open(os.path.join(KET_QUA, "chot_nguong.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("DONE")
