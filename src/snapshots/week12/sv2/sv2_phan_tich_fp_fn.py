"""[BẢN LÀM TRƯỚC — nhánh test] Phân tích mẫu đoán sai (False Positive / False Negative) — SV2, Tuần 12.

Kế hoạch Tuần 12, phần SV2: "Trích xuất các mẫu False Positive / False Negative, phân tích nguyên nhân
mô hình đoán sai." Sản phẩm: file .csv kết quả phát hiện + báo cáo phân tích mẫu đoán sai.

DỮ LIỆU ĐẦU VÀO (đều có trên nhánh main):
  - docs/logs/week8/results/sv1_results_test_F1_v0.2.1/raw_scores_split*.npz   điểm thô từng mẫu, 5 split
  - datasets/processed/char_level_dataset.npz + char_to_index.json             để giải mã ngược request
  - src/notebook.ipynb                                                          lấy đúng hàm eval_t của SV1
Điểm thô là của LƯỢT CHẠY TRƯỚC (v0.2), vì lượt 9/10 chưa có điểm thô. Với MSLG-CAE hai lượt gần như
trùng (AUROC 0,9838 và 0,9837) nên phân tích dùng được; khi có điểm thô mới chỉ cần đổi DIEM_THO.

Script trả lời năm câu hỏi:
  1. Bao nhiêu FP, FN ở mỗi split; xuất danh sách ra CSV.
  2. FN rơi vào loại tấn công nào (13 nhãn CAPEC), so với LSTM-AE và Isolation Forest.
  3. NHÃN "NORMAL" CÓ SẠCH KHÔNG: bao nhiêu request nhãn Normal mang payload tấn công ngay trong URL,
     và mô hình xử lý nhóm này thế nào. (Phát hiện chính của phân tích này.)
  4. FP, FN khác mẫu đoán đúng ở điểm gì (độ dài, khuôn mẫu URL).
  5. Mẫu khó chung: bao nhiêu FN bị cả ba mô hình học sâu cùng bỏ sót.

"Payload" được nhận diện bằng một bộ biểu thức chính quy THẬN TRỌNG do SV2 tự viết (xem PAYLOAD), chỉ
gồm những chuỗi mà request duyệt web bình thường gần như không thể chứa. Đây là ước lượng, không phải
nhãn chuẩn: nó bỏ sót các kiểu tấn công không có chuỗi đặc trưng (dò mật khẩu, quét lỗ hổng...).

Cách chạy: cần checkout có dữ liệu của nhánh main. Từ thư mục gốc repo:
    python src/snapshots/week12/sv2/sv2_phan_tich_fp_fn.py
hoặc đặt biến môi trường IDS_ROOT trỏ tới thư mục gốc của checkout main.
Ghi ra (cạnh file này): ket_qua/phan_tich_fp_fn.json, ket_qua/mau_fp_fn_split1.csv
"""

import json
import os
import re
import sys
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: F401
                             fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA = os.path.join(HERE, "ket_qua")
os.makedirs(KET_QUA, exist_ok=True)


def tim_goc():
    """Thư mục gốc của checkout có dữ liệu: IDS_ROOT, hoặc đi ngược lên tới khi thấy datasets/processed."""
    if os.environ.get("IDS_ROOT"):
        return os.environ["IDS_ROOT"]
    d = HERE
    for _ in range(8):
        if os.path.isfile(os.path.join(d, "datasets", "processed", "char_level_dataset.npz")):
            return d
        d = os.path.dirname(d)
    raise SystemExit("Không thấy datasets/processed/char_level_dataset.npz — chạy từ checkout main đã tạo dữ liệu, "
                     "hoặc đặt IDS_ROOT.")


ROOT = tim_goc()
DIEM_THO = os.path.join(ROOT, "docs", "logs", "week8", "results", "sv1_results_test_F1_v0.2.1")
# 21/10: cho phép chỉ định lượt chạy khác qua tham số dòng lệnh; file kết quả khi đó có thêm hậu tố tên lượt.
HAU_TO = ""
if len(sys.argv) > 1:
    DIEM_THO = os.path.abspath(sys.argv[1])
    HAU_TO = "_" + os.path.basename(os.path.normpath(DIEM_THO))
MO_HINH = ["MSLG-CAE", "LSTM-AE", "CNN-AE", "Isolation Forest", "One-Class SVM", "LOF"]
NHAN = ["000 - Normal", "272 - Protocol Manipulation", "242 - Code Injection", "88 - OS Command Injection",
        "126 - Path Traversal", "66 - SQL Injection", "16 - Dictionary-based Password Attack",
        "310 - Scanning for Vulnerable Software", "153 - Input Data Manipulation", "248 - Command Injection",
        "274 - HTTP Verb Tampering", "194 - Fake the Source of Data", "34 - HTTP Response Splitting",
        "33 - HTTP Request Smuggling"]                    # đúng thứ tự cột y_multilabel trong notebook

# Chuỗi mà request duyệt web bình thường gần như không thể chứa (áp sau khi giải mã URL hai lần).
PAYLOAD = re.compile(
    r"/etc/passwd|\bcat\s+/|[;|&`]\s*sleep\s+\d|\bsleep\s*\(\s*\d|\bwaitfor\s+delay|%systemroot%|win\.ini|"   # lệnh HĐH
    r"union\s+(all\s+)?select|\bselect\b.+\bfrom\b|pg_sleep|benchmark\s*\(|information_schema|"            # SQLi
    r"\bcase\s+when\b|randomblob|"
    r"<\s*script|javascript:|onerror\s*=|alert\s*\(|<\?php|\$\{[^}]*\}|"                                    # XSS / chèn mã
    r"\.\./|\.\.\\|"                                                                                        # path traversal
    r"[\r\n]\s*set-cookie|"                                                                                 # chèn header
    r"owasp\.org|zaproxy|x-zap", re.I | re.S)                                                               # công cụ quét


def lay_eval_t():
    with open(os.path.join(ROOT, "src", "notebook.ipynb"), encoding="utf-8") as f:
        nb = json.load(f)
    ma = next("".join(c["source"]) for c in nb["cells"]
              if c["cell_type"] == "code" and "def eval_t(" in "".join(c["source"]))
    g = dict(globals())
    exec(ma, g)
    return g["eval_t"]


def nap_du_lieu():
    with np.load(os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz")) as d:
        X, y, ym = d["X"], d["y_binary"], d["y_multilabel"]
    with open(os.path.join(ROOT, "datasets", "processed", "char_to_index.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    bang = np.array([""] * (max(vocab.values()) + 1), dtype=object)
    for c, i in vocab.items():
        bang[i] = c if len(c) == 1 else ""
    return X, y, ym, (lambda r: "".join(bang[r[r != 0]]))


def khuon_mau(text):
    """Rút request về khuôn: bỏ method/protocol, thay số và chuỗi hex/uuid bằng ký hiệu."""
    t = re.sub(r"^\w+ | http/\d\.\d$", "", text)
    t = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<uuid>", t)
    t = re.sub(r"\d+", "<n>", t)
    return t[:80]


if __name__ == "__main__":
    eval_t = lay_eval_t()
    X, y, ym, giai_ma = nap_du_lieu()
    do_dai = (X != 0).sum(1)

    print("Giải mã và dò payload trên", len(X), "request (khoảng 2–3 phút)...")
    van_ban = [giai_ma(r) for r in X]
    co_payload = np.fromiter((bool(PAYLOAD.search(unquote_plus(unquote_plus(t)))) for t in van_ban),
                             dtype=bool, count=len(van_ban))

    ket = {"nguon_diem_tho": os.path.relpath(DIEM_THO, ROOT).replace("\\", "/"),
           "chinh_sach_nguong": "F1 lớn nhất với FPR <= 0,10, chốt trên Validation",
           "toan_bo_du_lieu": {
               "so_mau": int(len(y)), "normal": int((y == 0).sum()), "attack": int((y == 1).sum()),
               "normal_co_payload": int((co_payload & (y == 0)).sum()),
               "ti_le_normal_co_payload": float(co_payload[y == 0].mean()),
               "attack_co_payload": int((co_payload & (y == 1)).sum()),
               "ti_le_attack_co_payload": float(co_payload[y == 1].mean())}}

    # ---------------------------------------------------------------- nạp điểm thô, chốt ngưỡng
    du_doan = {}                                    # (mô hình, split) -> dict
    for m in MO_HINH:
        for s in range(1, 6):
            z = np.load(os.path.join(DIEM_THO, f"raw_scores_split{s}_{m.replace(' ', '_')}.npz"))
            t, _ = eval_t(z["y_val"], z["s_val"], z["y_test"], z["s_test"], beta=1.0, max_fpr=0.10)
            du_doan[(m, s)] = {"ids": z["test_ids"], "y": z["y_test"], "s": z["s_test"], "t": t,
                               "bao": z["s_test"] >= t, "val_ids": z["val_ids"]}
    assert all((y[v["ids"]] == v["y"]).all() for v in du_doan.values()), "id không khớp nhãn"

    # ---------------------------------------------------------------- 1. đếm FP / FN
    dem = []
    for s in range(1, 6):
        v = du_doan[("MSLG-CAE", s)]
        dem.append({"split": s, "FP": int((v["bao"] & (v["y"] == 0)).sum()), "FN": int((~v["bao"] & (v["y"] == 1)).sum()),
                    "TP": int((v["bao"] & (v["y"] == 1)).sum()), "TN": int((~v["bao"] & (v["y"] == 0)).sum())})
    dem = pd.DataFrame(dem)
    ket["mslg_dem"] = {c: {"mean": float(dem[c].mean()), "std": float(dem[c].std(ddof=1))} for c in ("FP", "FN", "TP", "TN")}

    # ---------------------------------------------------------------- 2. FN theo loại tấn công
    theo_loai = {}
    for j, ten in enumerate(NHAN[1:], 1):
        if ym[:, j].sum() == 0:
            continue
        dong = {"so_mau_test_tb": float(np.mean([ym[du_doan[("MSLG-CAE", s)]["ids"], j].sum() for s in range(1, 6)]))}
        for m in ("MSLG-CAE", "LSTM-AE", "CNN-AE", "Isolation Forest"):
            r = [du_doan[(m, s)]["bao"][ym[du_doan[(m, s)]["ids"], j] == 1].mean() for s in range(1, 6)]
            dong[m] = {"recall": float(np.mean(r)), "std": float(np.std(r, ddof=1))}
        theo_loai[ten] = dong
    ket["recall_theo_loai"] = theo_loai

    # ---------------------------------------------------------------- 3. chất lượng nhãn Normal
    nhom = {"Normal, URL sạch": lambda i: (y[i] == 0) & ~co_payload[i],
            "Normal, URL có payload": lambda i: (y[i] == 0) & co_payload[i],
            "Attack, URL có payload": lambda i: (y[i] == 1) & co_payload[i],
            "Attack, URL không có payload": lambda i: (y[i] == 1) & ~co_payload[i]}
    bang_nhom = {}
    for m in ("MSLG-CAE", "LSTM-AE", "Isolation Forest"):
        bang_nhom[m] = {}
        for ten, chon in nhom.items():
            n, tl = [], []
            for s in range(1, 6):
                v = du_doan[(m, s)]
                k = chon(v["ids"])
                n.append(int(k.sum())); tl.append(float(v["bao"][k].mean()))
            bang_nhom[m][ten] = {"so_mau_test_tb": float(np.mean(n)), "ti_le_bi_bao": float(np.mean(tl)),
                                 "std": float(np.std(tl, ddof=1))}
    ket["ti_le_bi_bao_theo_nhom"] = bang_nhom

    # Train (benign) nhiễm payload bao nhiêu: Train = Normal không nằm trong Val/Test của split
    nhiem = []
    for s in range(1, 6):
        v = du_doan[("MSLG-CAE", s)]
        ngoai = np.ones(len(y), bool); ngoai[v["ids"]] = False; ngoai[v["val_ids"]] = False
        train = ngoai & (y == 0)
        nhiem.append(float(co_payload[train].mean()))
    ket["ti_le_train_co_payload"] = {"mean": float(np.mean(nhiem)), "std": float(np.std(nhiem, ddof=1))}

    # FP gồm những gì; và AUROC nếu coi "Normal có payload" là tấn công
    fp_payload, auroc_goc, auroc_sua, auroc_sach = [], [], [], []
    for s in range(1, 6):
        v = du_doan[("MSLG-CAE", s)]
        fp = v["bao"] & (v["y"] == 0)
        fp_payload.append(float(co_payload[v["ids"]][fp].mean()))
        y_sua = ((v["y"] == 1) | co_payload[v["ids"]]).astype(int)
        auroc_goc.append(roc_auc_score(v["y"], v["s"]))
        auroc_sua.append(roc_auc_score(y_sua, v["s"]))
        sach = ~((v["y"] == 0) & co_payload[v["ids"]])           # bỏ hẳn nhóm Normal có payload
        auroc_sach.append(roc_auc_score(v["y"][sach], v["s"][sach]))
    tb = lambda a: {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1))}
    ket["fp_la_normal_co_payload"] = tb(fp_payload)
    ket["auroc_mslg"] = {"nhan_goc": tb(auroc_goc), "coi_normal_co_payload_la_tan_cong": tb(auroc_sua),
                         "bo_nhom_normal_co_payload": tb(auroc_sach)}

    # ---------------------------------------------------------------- 4. đặc điểm mẫu sai
    dac_diem = {}
    for ten, chon in (("TP", lambda v: v["bao"] & (v["y"] == 1)), ("FN", lambda v: ~v["bao"] & (v["y"] == 1)),
                      ("FP", lambda v: v["bao"] & (v["y"] == 0)), ("TN", lambda v: ~v["bao"] & (v["y"] == 0))):
        dl, cham = [], []
        for s in range(1, 6):
            v = du_doan[("MSLG-CAE", s)]
            i = v["ids"][chon(v)]
            dl.append(float(np.median(do_dai[i]))); cham.append(float((do_dai[i] >= X.shape[1]).mean()))
        dac_diem[ten] = {"do_dai_trung_vi": float(np.mean(dl)), "ti_le_bi_cat_o_max_len": float(np.mean(cham))}
    ket["dac_diem"] = dac_diem

    v1 = du_doan[("MSLG-CAE", 1)]
    khuon = {}
    for ten, k in (("FP", v1["bao"] & (v1["y"] == 0)), ("FN", ~v1["bao"] & (v1["y"] == 1))):
        c = pd.Series([khuon_mau(van_ban[i]) for i in v1["ids"][k]]).value_counts()
        khuon[ten] = {"so_mau": int(k.sum()), "so_khuon": int(len(c)), "top10_chiem": float(c.head(10).sum() / k.sum()),
                      "top5": [{"khuon": a, "so_mau": int(b)} for a, b in c.head(5).items()]}
    ket["khuon_mau_split1"] = khuon

    # ---------------------------------------------------------------- 5. mẫu khó chung
    chung = []
    for s in range(1, 6):
        a, b, c = (du_doan[(m, s)] for m in ("MSLG-CAE", "LSTM-AE", "CNN-AE"))
        assert (a["ids"] == b["ids"]).all() and (a["ids"] == c["ids"]).all()
        tc = a["y"] == 1
        fn_a, fn_b, fn_c = (~x["bao"] & tc for x in (a, b, c))
        chung.append({"fn_mslg": int(fn_a.sum()), "ca_ba_cung_sot": int((fn_a & fn_b & fn_c).sum()),
                      "chi_mslg_sot": int((fn_a & ~fn_b & ~fn_c).sum()), "lstm_bat_duoc": int((fn_a & ~fn_b).sum()),
                      "mslg_bat_duoc_ma_lstm_sot": int((fn_b & ~fn_a).sum())})
    chung = pd.DataFrame(chung)
    ket["mau_kho_chung"] = {c: float(chung[c].mean()) for c in chung}

    # ---------------------------------------------------------------- xuất CSV split 1
    sai = (v1["bao"] != (v1["y"] == 1))
    ids = v1["ids"][sai]
    pd.DataFrame({
        "id": ids, "ket_qua": np.where(v1["y"][sai] == 0, "FP", "FN"),
        "diem": v1["s"][sai], "nguong": v1["t"], "do_dai": do_dai[ids], "url_co_payload": co_payload[ids],
        "loai_tan_cong": ["; ".join(NHAN[j] for j in np.flatnonzero(ym[i, 1:]) + 1) for i in ids],
        "request": [van_ban[i] for i in ids],
    }).sort_values(["ket_qua", "diem"], ascending=[True, False]).to_csv(
        os.path.join(KET_QUA, f"mau_fp_fn_split1{HAU_TO}.csv"), index=False, encoding="utf-8-sig")

    rng = np.random.default_rng(0)
    ket["vi_du"] = {ten: [unquote_plus(van_ban[i])[:150] for i in rng.choice(np.flatnonzero(k), 5, replace=False)]
                    for ten, k in (("Normal, URL có payload", (y == 0) & co_payload),
                                   ("Normal, URL sạch", (y == 0) & ~co_payload),
                                   ("Attack, URL không có payload", (y == 1) & ~co_payload))}
    with open(os.path.join(KET_QUA, f"phan_tich_fp_fn{HAU_TO}.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- in tóm tắt
    d = ket["toan_bo_du_lieu"]
    print(f"\n== DỮ LIỆU: Normal {d['normal']:,}, trong đó URL có payload {d['normal_co_payload']:,} ({d['ti_le_normal_co_payload']:.1%})"
          f" | Attack {d['attack']:,}, URL có payload {d['ti_le_attack_co_payload']:.1%}")
    print(f"   Tập Train (chỉ Normal) có payload: {ket['ti_le_train_co_payload']['mean']:.1%}")
    print("\n== 1. MSLG-CAE, mỗi split: " + " | ".join(f"{c} {ket['mslg_dem'][c]['mean']:,.0f} ± {ket['mslg_dem'][c]['std']:.0f}" for c in ("FP", "FN", "TP", "TN")))
    print("\n== 2. RECALL THEO LOẠI TẤN CÔNG (mean 5 split) ==")
    for ten, r in sorted(theo_loai.items(), key=lambda kv: kv[1]["MSLG-CAE"]["recall"]):
        print(f"  {ten:42s} n≈{r['so_mau_test_tb']:7.0f} | " + " | ".join(f"{m} {r[m]['recall']:.3f}" for m in ("MSLG-CAE", "LSTM-AE", "CNN-AE", "Isolation Forest")))
    print("\n== 3. TỈ LỆ BỊ BÁO LÀ TẤN CÔNG, theo nhóm (mean 5 split) ==")
    for ten in nhom:
        print(f"  {ten:30s} n≈{bang_nhom['MSLG-CAE'][ten]['so_mau_test_tb']:7.0f} | " + " | ".join(f"{m} {bang_nhom[m][ten]['ti_le_bi_bao']:.3f}" for m in bang_nhom))
    print(f"  Trong số FP của MSLG-CAE, phần là 'Normal có payload': {ket['fp_la_normal_co_payload']['mean']:.1%}")
    a = ket["auroc_mslg"]
    print(f"  AUROC MSLG-CAE: nhãn gốc {a['nhan_goc']['mean']:.4f} | coi Normal-có-payload là tấn công {a['coi_normal_co_payload_la_tan_cong']['mean']:.4f}"
          f" | bỏ nhóm đó khỏi Test {a['bo_nhom_normal_co_payload']['mean']:.4f}")
    print("\n== 4. ĐẶC ĐIỂM: " + " | ".join(f"{k} dài {v['do_dai_trung_vi']:.0f}, bị cắt {v['ti_le_bi_cat_o_max_len']:.1%}" for k, v in dac_diem.items()))
    for ten in ("FP", "FN"):
        k = khuon[ten]
        print(f"  {ten} split 1: {k['so_mau']} mẫu, {k['so_khuon']} khuôn, 10 khuôn đầu chiếm {k['top10_chiem']:.1%}")
        for x in k["top5"][:3]:
            print(f"       {x['so_mau']:5d}  {x['khuon']}")
    c = ket["mau_kho_chung"]
    print(f"\n== 5. FN của MSLG-CAE {c['fn_mslg']:.0f}/split: cả 3 mô hình học sâu cùng sót {c['ca_ba_cung_sot']:.0f} | chỉ MSLG sót {c['chi_mslg_sot']:.0f}"
          f" | LSTM-AE bắt được {c['lstm_bat_duoc']:.0f} | ngược lại MSLG bắt được mà LSTM sót {c['mslg_bat_duoc_ma_lstm_sot']:.0f}")
