"""Kiểm tra demo.py tái lập đúng điểm thô MSLG-CAE của lượt GK_02 (split 1) và tiền xử lý tương thích prep_web.

Chạy ở nhánh test (cần src/snapshots/week12/sv2/sv2_sota_chay_thu.py và datasets/SR-BH 2020/):
    python src/snapshots/week13/sv2/kiem_tra_demo.py <thư mục gốc repo> <thư mục KT>
<thư mục KT> chứa 4 file lấy từ nhánh main: c3_split1.pth (checkpoint ab_C3_L_con split 986923), five_seed_results.csv
và raw_scores_split1_MSLG-CAE.npz (đổi tên raw1.npz) của results_w11_GK_02, notebook.ipynb (src/notebook.ipynb).
Ghi ra: src/snapshots/week13/sv2/ket_qua/kiem_tra_demo.json
"""
import os, sys, collections
import numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
ROOT, KT = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, "src", "snapshots", "week13", "sv2"))
sys.path.insert(0, os.path.join(ROOT, "src", "snapshots", "week12", "sv2"))
import demo
from sv2_sota_chay_thu import nap_ham_notebook
torch.set_num_threads(8)
ns = nap_ham_notebook(os.path.join(KT, "notebook.ipynb"))
ns["web_data"] = web = ns["prep_web"](os.path.join(ROOT, "datasets", "SR-BH 2020", "data_capec_multilabel.csv"))
ids, vocab, max_len = ns["split_web"](986923)
model, vocab_ck, max_len_ck, ck = demo.nap_mo_hinh(os.path.join(KT, "c3_split1.pth"))
z = np.load(os.path.join(KT, "raw1.npz"))
print("vocab khớp:", vocab == vocab_ck, "| max_len:", max_len, max_len_ck, "| test_ids khớp:", np.array_equal(ids[2], z["test_ids"]))
txt = web["normalized_request"].to_numpy()
# 1) tiền xử lý của demo không làm đổi chuỗi đã chuẩn hoá của notebook
doi = [t for t in txt[ids[2]] if demo.chuan_hoa(t) != t]
print("chuoi Test bi chuan_hoa doi:", len(doi), "/", len(ids[2]))
print("  vi du:", [repr(t[:80]) for t in doi[:5]])
print("  phuong thuc:", collections.Counter(t.split(" ")[0] for t in txt[ids[2]]).most_common(12))
print("  duoi:", collections.Counter(t.rsplit(" ", 1)[-1] for t in txt[ids[2]]).most_common(6))
# 2) điểm của demo (mã hoá bằng demo.ma_hoa) so với điểm thô GK_02
X = torch.tensor([demo.ma_hoa(t, vocab_ck, max_len_ck) for t in txt[ids[2]]])
s = []
with torch.no_grad():
    for b in range(0, len(X), 512):
        x = X[b:b + 512]
        s.append(demo.ce_scores(model, model(x), x).numpy())
s = np.concatenate(s)
print("lệch tuyệt đối lớn nhất so với điểm thô GK_02:", float(np.abs(s - z["s_test"]).max()), "| trung bình:", float(np.abs(s - z["s_test"]).mean()))
T = demo.doc_nguong(os.path.join(KT, "five_seed_results.csv"), 986923)
y = z["y_test"]
print(f"T* = {T:.6f} | Recall Test {np.mean(s[y == 1] >= T):.6f} | FPR Test {np.mean(s[y == 0] >= T):.6f}")
# 3) đường chấm từng request của demo (cham) cho vài mẫu
for i in np.random.default_rng(0).choice(len(X), 5, replace=False):
    d, _ = demo.cham(model, vocab_ck, max_len_ck, txt[ids[2]][i])
    print(f"  mẫu {i}: cham() {d:.6f} | điểm thô {z['s_test'][i]:.6f}")
lech = (s >= T) != (z["s_test"] >= T)
print("số mẫu Test đổi phía ngưỡng so với GK_02:", int(lech.sum()), "| lệch tương đối lớn nhất:",
      float((np.abs(s - z["s_test"]) / np.abs(z["s_test"]).clip(1e-6)).max()))
# thêm: mọi chuỗi Validation + Train cũng không đổi khi qua chuan_hoa
tat_ca = np.concatenate([ids[0], ids[1], ids[2]])
print("toàn bộ Train/Val/Test bị chuan_hoa đổi:", sum(demo.chuan_hoa(t) != t for t in txt[tat_ca]), "/", len(tat_ca))
import json
mau = []
for req, nhan in demo.MAU:
    c = demo.chuan_hoa(req); d, _ = demo.cham(model, vocab_ck, max_len_ck, c)
    mau.append({"request": c, "nhan_goc": nhan, "diem": d, "ti_le_nguong": d / T, "bat_thuong": d >= T})
kq = {"split_seed": 986923, "T": T, "n_test": int(len(s)), "vocab_khop": vocab == vocab_ck,
      "test_ids_khop": bool(np.array_equal(ids[2], z["test_ids"])),
      "n_chuoi_kiem_tra_tien_xu_ly": int(len(tat_ca)), "n_chuoi_bi_doi": int(sum(demo.chuan_hoa(t) != t for t in txt[tat_ca])),
      "lech_tuyet_doi_max": float(np.abs(s - z["s_test"]).max()), "lech_tuyet_doi_tb": float(np.abs(s - z["s_test"]).mean()),
      "n_doi_phia": int(lech.sum()), "recall_demo": float(np.mean(s[y == 1] >= T)), "fpr_demo": float(np.mean(s[y == 0] >= T)),
      "recall_gk02": float(np.mean(z["s_test"][y == 1] >= T)), "fpr_gk02": float(np.mean(z["s_test"][y == 0] >= T)),
      "vi_du": mau}
os.makedirs(os.path.join(ROOT, "src", "snapshots", "week13", "sv2", "ket_qua"), exist_ok=True)
json.dump(kq, open(os.path.join(ROOT, "src", "snapshots", "week13", "sv2", "ket_qua", "kiem_tra_demo.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=float)
print("ghi kiem_tra_demo.json")
