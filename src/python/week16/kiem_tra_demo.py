"""Kiểm tra src/python/demo.py tái lập điểm thô MSLG-CAE của lượt GK_02 (lần chia 1, seed 986923).

Dùng data.prep_web và data.split_web của src/python để dựng lại tập kiểm thử, chấm bằng các hàm của demo.py rồi so với
raw_scores_split1_MSLG-CAE.npz của results_w11_GK_02. Chạy từ thư mục gốc repo (cần datasets/SR-BH 2020/):
    python src/python/week16/kiem_tra_demo.py
Ghi ra: src/python/week16/ket_qua/kiem_tra_demo.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parents[1]
sys.path.insert(0, str(PKG))
import demo  # noqa: E402

data = demo._data
GK02 = ROOT / "docs" / "logs" / "week11" / "results" / "sv1_results" / "results_w11_GK_02"
SEED = 986923

web = data.prep_web(str(ROOT / "datasets" / "SR-BH 2020" / "data_capec_multilabel.csv"))
ids, vocab, max_len = data.split_web(web, SEED)
model, vocab_ck, max_len_ck, ck = demo.nap_mo_hinh(demo.CKPT)
z = np.load(GK02 / "raw_scores_split1_MSLG-CAE.npz")
txt = web["normalized_request"].to_numpy()
test = txt[ids[2]]
print("vocab khớp:", vocab == vocab_ck, "| max_len:", max_len, max_len_ck,
      "| test_ids khớp:", bool(np.array_equal(ids[2], z["test_ids"])))

tat_ca = np.concatenate(ids)
n_doi = int(sum(demo.chuan_hoa(t) != t for t in txt[tat_ca]))
print("chuỗi Train/Val/Test bị chuan_hoa đổi:", n_doi, "/", len(tat_ca))

torch.set_num_threads(8)
X = torch.tensor([data.encode_char_level(t, vocab_ck, max_len_ck) for t in test])
s = []
with torch.no_grad():
    for b in range(0, len(X), 512):
        x = X[b:b + 512]
        s.append(demo._scoring.ce_scores(model, model(x), x).numpy())
s = np.concatenate(s)
lech = np.abs(s - z["s_test"])
T = demo.doc_nguong(demo.KET_QUA, SEED)
y = z["y_test"]
doi_phia = int(((s >= T) != (z["s_test"] >= T)).sum())
print(f"lệch tuyệt đối lớn nhất {lech.max():.3e}, trung bình {lech.mean():.3e} | số mẫu đổi phía ngưỡng: {doi_phia}")
print(f"T* = {T:.6f} | Recall demo {np.mean(s[y == 1] >= T):.6f} (GK_02 {np.mean(z['s_test'][y == 1] >= T):.6f})"
      f" | FPR demo {np.mean(s[y == 0] >= T):.6f} (GK_02 {np.mean(z['s_test'][y == 0] >= T):.6f})")
cham = []
for i in np.random.default_rng(0).choice(len(test), 5, replace=False):
    d, _ = demo.cham(model, vocab_ck, max_len_ck, test[i])
    cham.append({"chi_so": int(i), "cham": d, "diem_tho": float(z["s_test"][i])})
    print(f"  mẫu {i}: cham() {d:.6f} | điểm thô {z['s_test'][i]:.6f}")
mau = []
for req, nhan in demo.MAU:
    c = demo.chuan_hoa(req)
    d, _ = demo.cham(model, vocab_ck, max_len_ck, c)
    mau.append({"request": c, "nhan_goc": nhan, "diem": d, "ti_le_nguong": d / T, "bat_thuong": bool(d >= T)})
kq = {"split_seed": SEED, "T": T, "n_test": int(len(s)), "vocab_khop": vocab == vocab_ck,
      "test_ids_khop": bool(np.array_equal(ids[2], z["test_ids"])),
      "n_chuoi_kiem_tra_tien_xu_ly": int(len(tat_ca)), "n_chuoi_bi_doi": n_doi,
      "lech_tuyet_doi_max": float(lech.max()), "lech_tuyet_doi_tb": float(lech.mean()), "n_doi_phia": doi_phia,
      "recall_demo": float(np.mean(s[y == 1] >= T)), "fpr_demo": float(np.mean(s[y == 0] >= T)),
      "recall_gk02": float(np.mean(z["s_test"][y == 1] >= T)), "fpr_gk02": float(np.mean(z["s_test"][y == 0] >= T)),
      "cham_tung_mau": cham, "vi_du": mau}
out = Path(__file__).resolve().parent / "ket_qua" / "kiem_tra_demo.json"
out.write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")
print("ghi", out.relative_to(ROOT))
