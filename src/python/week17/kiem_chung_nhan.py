"""Nhóm kiểm chứng phần nhãn và lỗi theo loại tấn công: mục 4.4.3, 4.4.4, Bảng 4.13, 4.14, Hình 4.6.

Dữ liệu sạch lấy từ bộ đếm độc lập lam_sach_doc_lap() (thứ tự = lần xuất hiện đầu, trùng thứ tự prep_web; được kiểm
bằng nhãn y trong file điểm thô). Ngưỡng T* dùng chon_nguong() tự cài đặt. "Chuỗi tấn công" dùng đúng bộ biểu thức
PAYLOAD đã mô tả ở mục 4.4.4 (src/python/week11/kde_anomaly_score.py), áp sau khi giải mã URL hai lần.
"""
import csv
import re
from urllib.parse import unquote_plus

import numpy as np
from sklearn.metrics import roc_auc_score

import kiem_chung_bao_cao as K
from kiem_chung_du_lieu_cau_hinh import CSV, lam_sach_doc_lap

PAYLOAD = re.compile(
    r"/etc/passwd|\bcat\s+/|[;|&`]\s*sleep\s+\d|\bsleep\s*\(\s*\d|\bwaitfor\s+delay|%systemroot%|win\.ini|"
    r"union\s+(all\s+)?select|\bselect\b.+\bfrom\b|pg_sleep|benchmark\s*\(|information_schema|"
    r"\bcase\s+when\b|randomblob|"
    r"<\s*script|javascript:|onerror\s*=|alert\s*\(|<\?php|\$\{[^}]*\}|"
    r"\.\./|\.\.\\|"
    r"[\r\n]\s*set-cookie|"
    r"owasp\.org|zaproxy|x-zap", re.I | re.S)
co = lambda t: bool(PAYLOAD.search(unquote_plus(unquote_plus(t))))
MH = {"MSLG-CAE": "MSLG-CAE", "LSTM-AE": "LSTM-AE", "CNN-AE": "CNN-AE", "IF": "Isolation_Forest"}


def nhom_nhan():
    r = lam_sach_doc_lap()
    lab = r["lab"]
    reqs = list(r["kept"].keys())
    ym = np.array([[int(float(x)) for x in r["kept"][q]] for q in reqs], dtype=np.int8)
    y = (ym[:, lab.index("000 - Normal")] == 0).astype(int)
    txt216 = [q[:216] for q in reqs]
    pay = np.fromiter((co(t) for t in txt216), bool, len(txt216))
    pay_full = np.fromiter((co(t) for t in reqs), bool, len(reqs))
    ln = np.minimum([len(q) for q in reqs], 216)

    # căn chỉnh chỉ số: nhãn ở điểm thô phải trùng nhãn của bộ đếm độc lập
    tho = {m: [K.tai_npz(K.GK02 / f"raw_scores_split{k}_{f}.npz") for k in range(1, 6)] for m, f in MH.items()}
    ok = all((y[z["test_ids"]] == z["y_test"]).all() for m in tho for (_, _, _, z) in tho[m])
    K.ghi("Mục 4.4", "Chỉ số mẫu trong điểm thô khớp dữ liệu làm sạch độc lập (1 = khớp)", 1, int(ok), "test_ids vs nhãn")

    # 4.4.4 trên dữ liệu đã làm sạch
    K.ghi("Mục 4.4.4", "Mẫu thường có chuỗi tấn công (sau làm sạch, 216 ký tự đầu)", 42718, int((pay & (y == 0)).sum()),
          "regex PAYLOAD trên request đã chuẩn hóa, cắt 216")
    K.ghi("Mục 4.4.4", "Tỷ lệ (%)", 50.2, 100 * pay[y == 0].mean(), "như trên", dung_sai=0.05)
    K.ghi("Mục 4.4.4", "Nếu dò trên toàn chuỗi (không cắt 216): số mẫu thường có chuỗi", 42718,
          int((pay_full & (y == 0)).sum()), "regex trên toàn chuỗi", dung_sai=100,
          ghi_chu="đối chiếu độ nhạy theo cách cắt chuỗi")

    # Bảng 4.13 theo loại CAPEC
    hang = {row[0]: row for row in K.BANG["Bảng 4.13"][1:]}
    for ten, row in hang.items():
        j = lab.index(ten)
        n = np.mean([ym[z["test_ids"], j].sum() for (_, _, _, z) in tho["MSLG-CAE"]])
        K.ghi("Bảng 4.13", f"{ten}: số mẫu TB", K.so(row[1])[0], n, "đếm lại trên test_ids GK_02")
        for col, m in zip(row[2:], ["MSLG-CAE", "LSTM-AE", "CNN-AE", "IF"]):
            rec = [(z["s_test"][ym[z["test_ids"], j] == 1] >= T).mean() for (T, _, _, z) in tho[m]]
            K.ghi("Bảng 4.13", f"{ten}: Recall {m}", K.so(col)[0], np.mean(rec), "điểm thô GK_02 + T* độc lập")

    # Bảng 4.14 theo nhóm
    nhom = [("Thường, đích yêu cầu không có chuỗi tấn công", lambda i: (y[i] == 0) & ~pay[i]),
            ("Thường, đích yêu cầu có chuỗi tấn công", lambda i: (y[i] == 0) & pay[i]),
            ("Tấn công, đích yêu cầu có chuỗi tấn công", lambda i: (y[i] == 1) & pay[i]),
            ("Tấn công, không thấy chuỗi tấn công", lambda i: (y[i] == 1) & ~pay[i])]
    h14 = {row[0]: row for row in K.BANG["Bảng 4.14"][1:]}
    for ten, f in nhom:
        row = h14[ten]
        n = np.mean([f(z["test_ids"]).sum() for (_, _, _, z) in tho["MSLG-CAE"]])
        K.ghi("Bảng 4.14", f"{ten}: số mẫu TB", K.so(row[1])[0], n, "test_ids GK_02, regex cắt 216")
        for col, m in zip(row[2:], ["MSLG-CAE", "LSTM-AE", "IF"]):
            tl = [100 * (z["s_test"][f(z["test_ids"])] >= T).mean() for (T, _, _, z) in tho[m]]
            K.ghi("Bảng 4.14", f"{ten}: % bị báo ({m})", K.so(col)[0], np.mean(tl), "điểm thô GK_02 + T*")

    # AUROC theo cách xử lý nhóm "thường có chuỗi tấn công" (mục 4.4.4, 5.2)
    ag, asua, asach = [], [], []
    for (_, _, _, z) in tho["MSLG-CAE"]:
        ids, yy, s = z["test_ids"], z["y_test"], z["s_test"]
        p = pay[ids]
        ag.append(roc_auc_score(yy, s)); asua.append(roc_auc_score(((yy == 1) | p).astype(int), s))
        keep = ~((yy == 0) & p); asach.append(roc_auc_score(yy[keep], s[keep]))
    K.ghi("Mục 4.4.4", "AUROC nhãn gốc", 0.9788, np.mean(ag), "GK_02")
    K.ghi("Mục 4.4.4", "AUROC bỏ nhóm thường có chuỗi tấn công", 0.9678, np.mean(asach), "GK_02")
    K.ghi("Mục 4.4.4", "AUROC coi nhóm đó là tấn công", 0.8842, np.mean(asua), "GK_02")

    # 4.4.3: độ dài, mẫu bỏ sót chung, khuôn %2f..%2f..
    tp_l, fn_l, bat, nguoc = [], [], [], []
    for (Ta, _, _, za), (Tb, _, _, zb) in zip(tho["MSLG-CAE"], tho["LSTM-AE"]):
        ids, yy = za["test_ids"], za["y_test"]
        a = za["s_test"] >= Ta; b = zb["s_test"] >= Tb
        tp_l.append(np.median(ln[ids[a & (yy == 1)]])); fn_l.append(np.median(ln[ids[~a & (yy == 1)]]))
        bat.append((~a & (yy == 1) & b).sum()); nguoc.append((~b & (yy == 1) & a).sum())
    K.ghi("Mục 4.4.3", "Trung vị độ dài mẫu bỏ sót (TB 5 lần chia)", 86, np.mean(fn_l), "GK_02, độ dài sau cắt 216")
    K.ghi("Mục 4.4.3", "Trung vị độ dài mẫu phát hiện đúng", 113, np.mean(tp_l), "GK_02")
    K.ghi("Mục 4.4.3", "LSTM-AE bắt được mẫu MSLG bỏ sót (TB)", 1362, np.mean(bat), "GK_02")
    K.ghi("Mục 4.4.3", "MSLG bắt được mẫu LSTM-AE bỏ sót (TB)", 980, np.mean(nguoc), "GK_02")
    T1, _, _, z1 = tho["MSLG-CAE"][0]
    fn1 = z1["test_ids"][(z1["s_test"] < T1) & (z1["y_test"] == 1)]
    K.ghi("Mục 4.4.3", "Số mẫu bỏ sót lần chia 1", 1734, len(fn1), "GK_02 split 1")
    pt = re.compile(r"%2f\.\.%2f\.\.")
    co_pt = [i for i in fn1 if pt.search(txt216[i])]
    K.ghi("Mục 4.4.3", "Bỏ sót lần chia 1 có dạng %2f..%2f..", 107, len(co_pt), "regex '%2f\\.\\.%2f\\.\\.' trên 216 ký tự đầu",
          ghi_chu="định nghĩa khuôn ở script gốc dựa trên khuôn rút gọn; ở đây đếm trực tiếp chuỗi")
    j_pt = lab.index("126 - Path Traversal")
    K.ghi("Mục 4.4.3", "Trong số đó mang nhãn Path Traversal", len(co_pt), int(ym[co_pt, j_pt].sum()), "nhãn CAPEC")

    # 4.4.4 trên tệp CSV gốc (chưa làm sạch)
    n_norm = n_pay = n404 = 0; ua = {}; ep_n = ep_a = 0
    with open(CSV, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            u = row["request_http_request"] or ""
            dec = unquote_plus(unquote_plus(u))
            normal = row["000 - Normal"] == "1"
            if "/etc/passwd" in dec.lower():
                ep_n += normal; ep_a += (not normal)
            if normal:
                n_norm += 1
                if u and PAYLOAD.search(dec):
                    n_pay += 1; n404 += row["response_http_status_code"] == "404"
                    k = row["request_user_agent"]; ua[k] = ua.get(k, 0) + 1
    K.ghi("Mục 4.4.4", "Yêu cầu nhãn thường trong tệp gốc", 525195, n_norm, "data_capec_multilabel.csv")
    K.ghi("Mục 4.4.4", "Trong đó có chuỗi tấn công ở đích yêu cầu", 62960, n_pay, "regex PAYLOAD, giải mã URL 2 lần")
    K.ghi("Mục 4.4.4", "Tỷ lệ (%)", 12.0, 100 * n_pay / n_norm, "như trên", dung_sai=0.05)
    K.ghi("Mục 4.4.4", "Tỷ lệ trả mã 404 (%)", 98.0, 100 * n404 / n_pay, "cột response_http_status_code", dung_sai=0.05)
    K.ghi("Mục 4.4.4", "Tỷ lệ cùng một user-agent (%)", 97.0, 100 * max(ua.values()) / n_pay, "cột request_user_agent", dung_sai=0.05)
    K.ghi("Mục 4.4.4", "/etc/passwd ở yêu cầu nhãn thường", 27512, ep_n, "tệp gốc")
    K.ghi("Mục 4.4.4", "/etc/passwd ở yêu cầu nhãn tấn công", 9865, ep_a, "tệp gốc")
