"""Kiểm chứng lại số liệu trong docs/report/Baocao.docx từ dữ liệu gốc (tuần 17, SV2).

Mỗi nhóm kiểm tra đọc số trực tiếp từ bảng trong file Word, tính lại từ file kết quả thô của lượt chạy
chính thức, rồi ghi cặp (số báo cáo, số tính lại, chênh lệch, nguồn). Kết quả: ket_qua/kiem_chung_bao_cao.json.
Chạy từ thư mục gốc repo:  python src/python/week17/kiem_chung_bao_cao.py [nhom ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from doc_bang_bao_cao import doc_cac_bang, so  # noqa: E402

GK01 = ROOT / "docs/logs/week11/results/sv1_results/results_w11_GK_01"
GK02 = ROOT / "docs/logs/week11/results/sv1_results/results_w11_GK_02"
SOTA = ROOT / "docs/logs/week12/results/sv1_results/SOTA_SV2_MemAE_DeepSVDD_5seeds"
NEUT = ROOT / "docs/logs/week12/results/sv1_results/SOTA_SV2_NeuTraLAD_5seeds"
BANG = doc_cac_bang()
KQ = []
HIEN_TAI = {"nhom": None}
CHI_SO = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC"]


def ghi(muc, mo_ta, bc, tl, nguon, dung_sai=None, ghi_chu=""):
    """bc: số trong báo cáo; tl: số tính lại. dung_sai mặc định = nửa đơn vị chữ số cuối của số báo cáo."""
    if dung_sai is None and float(bc).is_integer():
        dung_sai = 0.5 + 1e-9
    if dung_sai is None:
        s = f"{bc}"
        le = len(s.split(".")[1]) if "." in s else 0
        dung_sai = 0.5 * 10 ** (-le) + 1e-9
    lech = None if tl is None else float(tl) - float(bc)
    tt = "CHƯA CÓ NGUỒN" if tl is None else ("khớp" if abs(lech) <= dung_sai else "LỆCH")
    KQ.append(dict(nhom=HIEN_TAI["nhom"], muc=muc, mo_ta=mo_ta, bao_cao=bc, tinh_lai=None if tl is None else float(tl),
                   lech=lech, trang_thai=tt, nguon=nguon, ghi_chu=ghi_chu))


def tong_hop(df, nhom, cot):
    g = df.groupby(nhom)[cot]
    return g.mean(), g.std(ddof=1)


# ------------------------------------------------------------------ Bảng 4.4, 4.5, 4.6, 4.15 (RQ1, lượt GK_02)
TEN = {"MSLG-CAE": "MSLG-CAE", "CNN-AE": "CNN-AE", "LSTM-AE": "LSTM-AE", "IF": "Isolation Forest",
       "OCSVM": "One-Class SVM", "LOF": "LOF", "Deep SVDD": "Deep SVDD", "MemAE": "MemAE"}


def nhom_rq1():
    f5 = pd.read_csv(GK02 / "five_seed_results.csv")
    st = pd.read_csv(SOTA / "sota_results.csv")
    allr = pd.concat([f5, st.rename(columns={"Train Seconds": "Thời gian huấn luyện (s)", "Params": "Số tham số"})],
                     ignore_index=True)
    for bang, tap in [("Bảng 4.4", "Validation"), ("Bảng 4.5", "Test")]:
        sub = allr[allr["Tập"] == tap]
        for row in BANG[bang][1:]:
            m = TEN[row[0]]
            r = sub[sub.Model == m]
            assert len(r) == 5, (m, len(r))
            nguon = (f"{'sota_results.csv (week12)' if m in ('Deep SVDD', 'MemAE') else 'GK_02/five_seed_results.csv'}"
                     f", {tap}, 5 lần chia, trung bình ± std mẫu (ddof=1)")
            for c, cell in zip(CHI_SO, row[1:]):
                v, s = so(cell)
                ghi(bang, f"{row[0]} {c} (trung bình)", v, r[c].mean(), nguon)
                ghi(bang, f"{row[0]} {c} (độ lệch chuẩn)", s, r[c].std(ddof=1), nguon)
    for row in BANG["Bảng 4.6"][1:]:
        m = TEN[row[0]]
        for tap, cell in [("Validation", row[1]), ("Test", row[2])]:
            r = f5[(f5.Model == m) & (f5["Tập"] == tap)]
            v, s = so(cell)
            ghi("Bảng 4.6", f"{row[0]} FPR {tap} (trung bình)", v, r.FPR.mean(), "GK_02/five_seed_results.csv")
            ghi("Bảng 4.6", f"{row[0]} FPR {tap} (độ lệch chuẩn)", s, r.FPR.std(ddof=1), "GK_02/five_seed_results.csv")
    # ma trận nhầm lẫn (mục 4.2.2): FN, FP trung bình trên Test
    t = f5[f5["Tập"] == "Test"].groupby("Model")[["FN", "FP"]].mean()
    for m, fn in [("MSLG-CAE", 2053.2), ("CNN-AE", 4799.8), ("Isolation Forest", 2104.4), ("LSTM-AE", 1671.0)]:
        ghi("Mục 4.2.2", f"{m} bỏ sót trung bình (FN, Test)", fn, t.loc[m, "FN"], "GK_02/five_seed_results.csv")
    for m, fp in [("MSLG-CAE", 1278.8), ("Isolation Forest", 1272.8), ("LSTM-AE", 1303.6)]:
        ghi("Mục 4.2.2", f"{m} báo nhầm trung bình (FP, Test)", fp, t.loc[m, "FP"], "GK_02/five_seed_results.csv")
    # Bảng 4.15 chi phí
    tt = f5[f5["Tập"] == "Test"]
    for row in BANG["Bảng 4.15"][1:]:
        m = TEN[row[0]]
        r = tt[tt.Model == m]
        for cot, cell, mo in [("Số tham số", row[1], "số tham số"), ("Thời gian huấn luyện (s)", row[2], "huấn luyện (s)"),
                              ("Latency (ms/mẫu)", row[3], "chấm điểm (ms/mẫu)"), ("Peak VRAM (MB)", row[4], "VRAM đỉnh")]:
            if cell.strip() in ("—", "-", ""):
                continue
            ghi("Bảng 4.15", f"{row[0]} {mo} (trung bình 5 lần chia)", so(cell)[0], r[cot].mean(),
                "GK_02/five_seed_results.csv (cột tương ứng, dòng Test)")
    # các chênh lệch trong lời văn 4.2.1
    te = tt.groupby("Model")[["Recall", "F1", "AUROC"]].mean()
    for mo, bc, tl in [("Recall MSLG−CNN", 0.0691, te.loc["MSLG-CAE", "Recall"] - te.loc["CNN-AE", "Recall"]),
                       ("F1 MSLG−CNN", 0.0379, te.loc["MSLG-CAE", "F1"] - te.loc["CNN-AE", "F1"]),
                       ("AUROC MSLG−CNN", 0.0230, te.loc["MSLG-CAE", "AUROC"] - te.loc["CNN-AE", "AUROC"]),
                       ("Recall LSTM−MSLG", 0.0096, te.loc["LSTM-AE", "Recall"] - te.loc["MSLG-CAE", "Recall"]),
                       ("F1 LSTM−MSLG", 0.0047, te.loc["LSTM-AE", "F1"] - te.loc["MSLG-CAE", "F1"]),
                       ("Recall MSLG−OCSVM", 0.0123, te.loc["MSLG-CAE", "Recall"] - te.loc["One-Class SVM", "Recall"])]:
        ghi("Mục 4.2.1", f"Chênh lệch {mo}", bc, tl, "GK_02/five_seed_results.csv, Test", dung_sai=0.0001)


NHOM = {"rq1": nhom_rq1}

# ------------------------------------------------------------------ tính lại từ điểm thô (cài đặt độc lập)
from scipy import stats  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402


def chon_nguong(y, s, max_fpr=0.10):
    """Cài đặt độc lập quy tắc 3.5.2: T* = ngưỡng (trong các điểm val) cho F1 lớn nhất với FPR_val <= max_fpr;
    hòa thì lấy ngưỡng nhỏ nhất. Dự đoán tấn công khi s >= T."""
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort"); ss, yy = s[o], y[o]
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    last = np.r_[ss[1:] != ss[:-1], True]           # vị trí cuối mỗi nhóm điểm bằng nhau
    t, tp, fp = ss[last], tp[last], fp[last]          # ngưỡng giảm dần: dự đoán s >= t
    P, N = yy.sum(), len(yy) - yy.sum()
    fpr = fp / N; prec = tp / (tp + fp); rec = tp / P
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-300), 0)
    f1 = np.where(fpr <= max_fpr, f1, -1)
    best = f1.max(); idx = np.where(f1 == best)[0]
    return float(t[idx].min())


def nguong_theo_fpr(y, s, muc):
    """Ngưỡng nhỏ nhất (Recall lớn nhất) với FPR_val <= muc."""
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(muc * len(neg)))                 # được phép tối đa k mẫu thường >= T
    # ngưỡng ngay trên mẫu thường thứ k+1 (đếm từ lớn xuống)
    return np.nextafter(neg[k], np.inf) if k < len(neg) else -np.inf


def chi_so(y, s, T):
    y = np.asarray(y).astype(int); p = (np.asarray(s) >= T).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn)
    f = lambda b: (1 + b * b) * P * R / (b * b * P + R) if P + R else 0.0
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    auroc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return dict(Precision=P, Recall=R, F1=f(1), F2=f(2), AUROC=auroc, AUPRC=average_precision_score(y, s),
                FPR=fp / (fp + tn), TP=tp, FP=fp, FN=fn, TN=tn)


def tai_npz(path):
    z = np.load(path)
    T = chon_nguong(z["y_val"], z["s_val"])
    return T, chi_so(z["y_val"], z["s_val"], T), chi_so(z["y_test"], z["s_test"], T), z


NPZ_RQ1 = {"MSLG-CAE": "MSLG-CAE", "CNN-AE": "CNN-AE", "LSTM-AE": "LSTM-AE", "Isolation Forest": "Isolation_Forest",
           "One-Class SVM": "One-Class_SVM", "LOF": "LOF"}


def bang_tho_rq1():
    """Chỉ số test từng lần chia, tính lại từ điểm thô cho 6 mô hình + Deep SVDD, MemAE, NeuTraL AD."""
    out = {}
    for m, f in NPZ_RQ1.items():
        out[m] = [tai_npz(GK02 / f"raw_scores_split{k}_{f}.npz") for k in range(1, 6)]
    for m, f, d in [("Deep SVDD", "Deep_SVDD", SOTA), ("MemAE", "MemAE", SOTA), ("NeuTraL AD", "NeuTraL_AD", NEUT)]:
        out[m] = [tai_npz(d / f"raw_scores_split{k}_{f}.npz") for k in range(1, 6)]
    return out


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def nhom_tho():
    tho = bang_tho_rq1()
    f5 = pd.read_csv(GK02 / "five_seed_results.csv"); st = pd.read_csv(SOTA / "sota_results.csv")
    # 1) điểm thô tái tạo đúng CSV chính thức (T*, Recall, AUROC... từng lần chia)
    lech_max = 0.0
    for m, rows in tho.items():
        if m == "NeuTraL AD":
            continue
        src = f5 if m in NPZ_RQ1 else st
        for k, (T, v, t, z) in enumerate(rows, 1):
            for tap, mm in [("Validation", v), ("Test", t)]:
                r = src[(src.Model == m) & (src.Split == k) & (src["Tập"] == tap)].iloc[0]
                lech_max = max(lech_max, abs(r["T*"] - T), *[abs(r[c] - mm[c]) for c in CHI_SO + ["FPR"]])
    ghi("Bảng 4.4–4.6", "Sai khác lớn nhất giữa CSV chính thức và tính lại độc lập từ điểm thô (8 mô hình × 5 lần chia × 2 tập)",
        0.0, lech_max, "raw_scores_*.npz (GK_02, week12) + cài đặt T* độc lập", dung_sai=1e-6)
    # 2) NeuTraL AD (mục 4.2.3)
    r = np.array([x[2]["Recall"] for x in tho["NeuTraL AD"]]); a = np.array([x[2]["AUROC"] for x in tho["NeuTraL AD"]])
    ghi("Mục 4.2.3", "NeuTraL AD Recall test (trung bình)", 0.4790, r.mean(), "NeuTraLAD raw_scores_split*.npz")
    ghi("Mục 4.2.3", "NeuTraL AD Recall test (std)", 0.0727, r.std(ddof=1), "NeuTraLAD raw_scores_split*.npz")
    ghi("Mục 4.2.3", "NeuTraL AD AUROC test (trung bình)", 0.7535, a.mean(), "NeuTraLAD raw_scores_split*.npz")
    ghi("Mục 4.2.3", "NeuTraL AD AUROC test (std)", 0.0401, a.std(ddof=1), "NeuTraLAD raw_scores_split*.npz")
    # 3) Bảng 4.10: t-test ghép cặp + Holm trên 8 phép so sánh
    doi = ["LSTM-AE", "Isolation Forest", "One-Class SVM", "LOF", "CNN-AE", "Deep SVDD", "MemAE", "NeuTraL AD"]
    ten_bc = {"Isolation Forest": "IF", "One-Class SVM": "OCSVM", "NeuTraL AD": "NeuTraL AD (suy biến)"}
    hang = {r[0]: r for r in BANG["Bảng 4.10"][1:]}
    p_all = {}
    for c_i, c in enumerate(["Recall", "F1", "AUROC"]):
        ps = []
        for o in doi:
            a_ = np.array([x[2][c] for x in tho["MSLG-CAE"]]); b_ = np.array([x[2][c] for x in tho[o]])
            dlt = a_ - b_; p = stats.ttest_rel(a_, b_).pvalue; ps.append(p)
            cell = hang[ten_bc.get(o, o)][1 + c_i]
            v = so(cell)
            if "<" in cell:
                ghi("Bảng 4.10", f"MSLG−{o} {c}: chênh lệch TB", v[0], dlt.mean(), "điểm thô GK_02/week12, test", dung_sai=0.00005 + 1e-9)
                ghi("Bảng 4.10", f"MSLG−{o} {c}: số lần chia thắng", v[1], int((dlt > 0).sum()), "điểm thô")
                ghi("Bảng 4.10", f"MSLG−{o} {c}: p < {v[3]}", 0.0, p, "scipy.stats.ttest_rel (đạt nếu p < ngưỡng)", dung_sai=v[3])
                continue
            ghi("Bảng 4.10", f"MSLG−{o} {c}: chênh lệch TB", v[0], dlt.mean(), "điểm thô GK_02/week12, test", dung_sai=0.00005 + 1e-9)
            ghi("Bảng 4.10", f"MSLG−{o} {c}: số lần chia thắng", v[1], int((dlt > 0).sum()), "điểm thô")
            ghi("Bảng 4.10", f"MSLG−{o} {c}: p (t-test ghép cặp)", v[3], p, "scipy.stats.ttest_rel")
        p_all[c] = dict(zip(doi, holm(ps)))
    for mo, bc, tl in [("OCSVM Recall", 0.108, p_all["Recall"]["One-Class SVM"]), ("OCSVM F1", 0.107, p_all["F1"]["One-Class SVM"]),
                       ("LSTM-AE AUROC", 0.008, p_all["AUROC"]["LSTM-AE"]), ("Deep SVDD Recall", 0.003, p_all["Recall"]["Deep SVDD"]),
                       ("MemAE Recall", 0.315, p_all["Recall"]["MemAE"])]:
        ghi("Mục 4.4.1", f"p sau Holm (8 phép so sánh): {mo}", bc, tl, "Holm tự cài đặt trên p của ttest_rel")
    for mo, tl in [("OCSVM AUROC < 0,05", p_all["AUROC"]["One-Class SVM"]), ("Deep SVDD AUROC < 0,001", p_all["AUROC"]["Deep SVDD"])]:
        ghi("Mục 4.4.1", f"p sau Holm: {mo}", 0.0, tl, "Holm", dung_sai=0.05 if "0,05" in mo else 0.001)
    # 4) Bảng 4.12 Recall ở 3 mức FPR
    for row in BANG["Bảng 4.12"][1:]:
        m = TEN[row[0]]
        for muc, cell in zip([0.01, 0.05, 0.10], row[1:]):
            rec = []
            for k in range(1, 6):
                z = np.load(GK02 / f"raw_scores_split{k}_{NPZ_RQ1[m]}.npz")
                T = nguong_theo_fpr(z["y_val"], z["s_val"], muc)
                rec.append(chi_so(z["y_test"], z["s_test"], T)["Recall"])
            v, s = so(cell)
            ghi("Bảng 4.12", f"{row[0]} Recall @FPR≤{muc} (TB)", v, np.mean(rec), "điểm thô GK_02, ngưỡng max Recall với FPR_val ≤ mức")
            ghi("Bảng 4.12", f"{row[0]} Recall @FPR≤{muc} (std)", s, np.std(rec, ddof=1), "điểm thô GK_02")


NHOM["tho"] = nhom_tho


# ------------------------------------------------------------------ thí nghiệm cắt bỏ (GK_01, 3 lần chia)
def ab_file(nhan):
    n = nhan.replace(" ", "")
    if n.startswith("CNN-AE+"):
        return "ab_CNN-AE_Gate_L_con"
    if n == "CNN-AE":
        return "ab_CNN-AE"
    if n == "MS-CAE":
        return "ab_C1_Baseline"
    if n == "MS-CAE+cổng":
        return "ab_C2_Gate"
    if "thíchnghi" in n:
        return "ab_C4_Adaptive"
    if "tinhchỉnh" in n:
        return "ab_C3_fine-tune"
    if n.startswith("MSLG-CAE+Lcon+Lsparse"):
        return "ab_C3_L_con"
    raise KeyError(nhan)


def ab_tho(f):
    return [tai_npz(GK01 / f"raw_scores_ablation_split{k}_{f}.npz") for k in range(1, 4)]


def nhom_catbo():
    for bang, idx in [("Bảng 4.7", 1), ("Bảng 4.8", 2)]:
        for row in BANG[bang][1:]:
            f = ab_file(row[0]); rs = ab_tho(f)
            for c, cell in zip(CHI_SO, row[1:]):
                v, s = so(cell); x = np.array([r[idx][c] for r in rs])
                ghi(bang, f"{row[0]} {c} (TB)", v, x.mean(), f"GK_01 raw_scores_ablation_split1-3_{f}.npz, T* độc lập")
                ghi(bang, f"{row[0]} {c} (std)", s, x.std(ddof=1), f"GK_01 {f}")
    T = {k: np.array([[r[2][c] for c in CHI_SO] for r in ab_tho(k)]) for k in
         ["ab_CNN-AE", "ab_CNN-AE_Gate_L_con", "ab_C1_Baseline", "ab_C2_Gate", "ab_C3_L_con", "ab_C4_Adaptive", "ab_C3_fine-tune"]}
    cap = [("CNN-AE: thêm cổng và hai mất mát", "ab_CNN-AE_Gate_L_con", "ab_CNN-AE"),
           ("MS-CAE: thêm cổng", "ab_C2_Gate", "ab_C1_Baseline"),
           ("Có cổng: thêm Lcon và Lsparse", "ab_C3_L_con", "ab_C2_Gate"),
           ("Đầy đủ: thêm thích nghi", "ab_C4_Adaptive", "ab_C3_L_con"),
           ("Đầy đủ: tinh chỉnh và đổi điểm", "ab_C3_fine-tune", "ab_C3_L_con")]
    h49 = {r[0]: r for r in BANG["Bảng 4.9"][1:]}
    for ten, sau, truoc in cap:
        r = h49[ten]
        for j, c in enumerate(CHI_SO):
            ghi("Bảng 4.9", f"{ten}: Δ{c}", so(r[1 + j])[0], T[sau][:, j].mean() - T[truoc][:, j].mean(), "GK_01 điểm thô", dung_sai=0.00005 + 1e-9)
    h411 = {r[0].replace("trọng số thích nghi", "thích nghi"): r for r in BANG["Bảng 4.11"][1:]}
    ps = {c: [] for c in ["Recall", "F1", "AUROC"]}
    for ten, sau, truoc in cap:
        r = h411[ten]
        for i, c in enumerate(["Recall", "F1", "AUROC"]):
            j = CHI_SO.index(c); a, b = T[sau][:, j], T[truoc][:, j]; d = a - b
            p = stats.ttest_rel(a, b).pvalue; ps[c].append(p); v = so(r[1 + i])
            ghi("Bảng 4.11", f"{ten} {c}: Δ", v[0], d.mean(), "GK_01 điểm thô", dung_sai=0.00005 + 1e-9)
            ghi("Bảng 4.11", f"{ten} {c}: số lần tăng", v[1], int((d > 0).sum()), "GK_01 điểm thô")
            ghi("Bảng 4.11", f"{ten} {c}: p", v[3], p, "scipy.stats.ttest_rel (3 cặp)")
    hm = {c: dict(zip([x[0] for x in cap], holm(ps[c]))) for c in ps}
    for mo, bc, tl in [("tổ hợp Lcon+Lsparse, Recall", 0.086, hm["Recall"]["Có cổng: thêm Lcon và Lsparse"]),
                       ("CNN-AE + tổ hợp, Recall", 0.029, hm["Recall"]["CNN-AE: thêm cổng và hai mất mát"]),
                       ("thích nghi, Recall", 0.029, hm["Recall"]["Đầy đủ: thêm thích nghi"]),
                       ("tinh chỉnh, AUROC", 0.106, hm["AUROC"]["Đầy đủ: tinh chỉnh và đổi điểm"])]:
        ghi("Mục 4.4.1", f"p sau Holm (5 cặp cắt bỏ): {mo}", bc, tl, "Holm trên p ttest_rel")
    jp = CHI_SO.index("Precision")
    ghi("Mục 4.4.1", "Thêm cổng: p của Precision", 0.085, stats.ttest_rel(T["ab_C2_Gate"][:, jp], T["ab_C1_Baseline"][:, jp]).pvalue, "ttest_rel")
    jf = CHI_SO.index("F1")
    ghi("Mục 4.3.2", "F1 MS-CAE − CNN-AE", 0.0052, T["ab_C1_Baseline"][:, jf].mean() - T["ab_CNN-AE"][:, jf].mean(), "GK_01", dung_sai=0.0001)
    ghi("Mục 4.3.2", "F1 MSLG đầy đủ − CNN-AE + tổ hợp", 0.0090, T["ab_C3_L_con"][:, jf].mean() - T["ab_CNN-AE_Gate_L_con"][:, jf].mean(), "GK_01", dung_sai=0.0001)
    # 4.4.6: mô hình nền + cách chấm mới
    nb = [tai_npz(GK01 / f"raw_scores_ablation_split{k}_base_new_scoring.npz")[2] for k in range(1, 4)]
    ghi("Mục 4.4.6", "Nền + điểm mới: Recall", 0.9318, np.mean([x["Recall"] for x in nb]), "GK_01 raw_scores_ablation_split*_base_new_scoring.npz")
    ghi("Mục 4.4.6", "Nền + điểm mới: F1", 0.9484, np.mean([x["F1"] for x in nb]), "GK_01 base_new_scoring")
    ft = T["ab_C3_fine-tune"]
    ghi("Mục 4.4.6", "Tăng Recall do tinh chỉnh (cùng điểm mới)", 0.0366, ft[:, CHI_SO.index("Recall")].mean() - np.mean([x["Recall"] for x in nb]), "GK_01", dung_sai=0.0001)
    ghi("Mục 4.4.6", "Tăng F1 do tinh chỉnh", 0.0195, ft[:, jf].mean() - np.mean([x["F1"] for x in nb]), "GK_01", dung_sai=0.0001)
    # đối chiếu CSV chính thức của cắt bỏ
    ab = pd.read_csv(GK01 / "ablation_results.csv")
    ten_csv = {"ab_CNN-AE": "CNN-AE", "ab_CNN-AE_Gate_L_con": "CNN-AE + Gate + L_con + L_sparse", "ab_C1_Baseline": "MS-CAE",
               "ab_C2_Gate": "MSLG-CAE", "ab_C3_L_con": "MSLG-CAE + L_con + L_sparse", "ab_C4_Adaptive": "MSLG_CAE + L_con + Adaptive",
               "ab_C3_fine-tune": "MSLG-CAE + fine-tune"}
    lm = 0.0
    for f, cn in ten_csv.items():
        for k, (Tt, v, t, z) in enumerate(ab_tho(f), 1):
            for tap, mm in [("Validation", v), ("Test", t)]:
                r = ab[(ab["Cấu hình"] == cn) & (ab.Split == k) & (ab["Tập"] == tap)].iloc[0]
                lm = max(lm, abs(r["T*"] - Tt), *[abs(r[c] - mm[c]) for c in CHI_SO])
    ghi("Bảng 4.7–4.8", "Sai khác lớn nhất ablation_results.csv vs tính lại từ điểm thô", 0.0, lm, "GK_01", dung_sai=1e-6)
    ep = ab[ab["Tập"] == "Test"].groupby("Cấu hình")["Epoch chọn"].apply(list)
    ghi("Mục 5.3/4.1.3", "MSLG đầy đủ chọn vòng 30 ở cả 3 lần chia cắt bỏ (số lần chia = 30)", 3,
        sum(e == 30 for e in ep["MSLG-CAE + L_con + L_sparse"]), "GK_01 ablation_results.csv cột Epoch chọn")


NHOM["catbo"] = nhom_catbo


# ------------------------------------------------------------------ 30 hay 50 vòng (mục 4.1.3), λ (4.3.3), KDE/OVL (4.5)
SEEDS = [986923, 553058, 217872, 778667, 175094]


def chon_epoch(h, tran, cho=10):
    """Mô phỏng dừng sớm: giữ epoch có Val Total nhỏ nhất, dừng khi 'cho' vòng liền không cải thiện, tối đa 'tran'."""
    best, be, dem = np.inf, None, 0
    for _, r in h[h.Epoch <= tran].iterrows():
        if r["Val Total"] < best:
            best, be, dem = r["Val Total"], int(r.Epoch), 0
        else:
            dem += 1
            if dem >= cho:
                break
    return be


def nhom_epoch():
    giu50, dinh, dval = [], [], []
    for sd in SEEDS:
        h = pd.read_csv(GK01 / f"mslg_c3_benign_split_{sd}_seed_{sd}_history.csv")
        e50, e30 = chon_epoch(h, 50), chon_epoch(h, 30)
        giu50.append(e50); dinh.append(int(h.loc[h["Val AUROC"].idxmax(), "Epoch"]))
        auc = h.set_index("Epoch")["Val AUROC"]; dval.append(auc[e50] - auc[e30])
        h2 = pd.read_csv(GK02 / f"mslg_c3_benign_split_{sd}_seed_{sd}_history.csv")
        ghi("Mục 4.1.3", f"Seed {sd}: 30 vòng đầu GK_01 trùng GK_02 (sai khác Val Total lớn nhất)", 0.0,
            float((h.set_index("Epoch")["Val Total"].loc[1:30] - h2.set_index("Epoch")["Val Total"]).abs().max()),
            "history GK_01 (50 vòng) vs GK_02 (30 vòng)", dung_sai=1e-9)
        ghi("Mục 5.3", f"Seed {sd}: GK_02 chọn vòng 30", 30, chon_epoch(h2, 30), "GK_02 history, mô phỏng dừng sớm")
    ghi("Mục 4.1.3", "Vòng giữ theo loss (trần 50): nhỏ nhất", 42, min(giu50), "GK_01 mslg_c3_benign_*_history.csv")
    ghi("Mục 4.1.3", "Vòng giữ theo loss (trần 50): lớn nhất", 50, max(giu50), "GK_01 history")
    ghi("Mục 4.1.3", "Vòng AUROC val cao nhất: nhỏ nhất", 26, min(dinh), "GK_01 history")
    ghi("Mục 4.1.3", "Vòng AUROC val cao nhất: lớn nhất", 33, max(dinh), "GK_01 history")
    ghi("Mục 4.1.3", "ΔAUROC val (trần 50 − trần 30), trung bình", -0.0090, np.mean(dval), "GK_01 history")
    # test: RQ1 trần 50 (GK_01) vs C3 cắt bỏ trần 30 (GK_01), 3 lần chia chung
    a50 = [tai_npz(GK01 / f"raw_scores_split{k}_MSLG-CAE.npz")[2] for k in range(1, 4)]
    a30 = [tai_npz(GK01 / f"raw_scores_ablation_split{k}_ab_C3_L_con.npz")[2] for k in range(1, 4)]
    for c, b30, b50 in [("AUROC", 0.9787, 0.9714), ("Recall", 0.9492, 0.9292)]:
        x30 = np.array([r[c] for r in a30]); x50 = np.array([r[c] for r in a50])
        ghi("Mục 4.1.3", f"Test {c} trần 30", b30, x30.mean(), "GK_01 ablation C3 (3 lần chia)")
        ghi("Mục 4.1.3", f"Test {c} trần 50", b50, x50.mean(), "GK_01 RQ1 MSLG-CAE (3 lần chia), ngưỡng T*",
            ghi_chu=("so_30_50_epoch.json dùng ngưỡng FPR_val = 10% (0,9293); báo cáo sửa theo T* (0,9292) ở tuần 18"
                     if c == "Recall" else ""))
        ghi("Mục 4.1.3", f"Test {c}: số lần chia giảm khi lên 50", 3, int((x50 < x30).sum()), "GK_01")
        ghi("Mục 4.1.3", f"Test {c}: p (ttest_rel)", 0.18, stats.ttest_rel(x50, x30).pvalue, "GK_01")


def nhom_lambda():
    import torch
    d = ROOT / "models/week14/SHARED_SPLITS_20261108_174729_560657/ablation"
    tong, med = 0, []
    for f in sorted(d.glob("ab_C4_Adaptive_split_*.pth")):
        tr = torch.load(f, map_location="cpu", weights_only=False)["traces"]
        lam = np.array([t["lambda_con"] for t in tr]); r = np.array([t["G_rec"] / t["G_con"] for t in tr])
        ghi("Mục 4.3.3", f"{f.name}: số bước", 6990, len(tr), "traces trong checkpoint week14")
        ghi("Mục 4.3.3", f"{f.name}: số bước λ = 1,0", 6990, int((lam == 1.0).sum()), "traces")
        ghi("Mục 4.3.3", f"{f.name}: số bước tỷ số < 1", 0, int((r < 1).sum()), "traces")
        tong += len(tr); med.append(np.median(r))
    ghi("Mục 4.3.3", "Tổng số bước 3 lần chia", 20970, tong, "traces")
    ghi("Mục 4.3.3", "Trung vị G_rec/G_con nhỏ nhất", 9.53, min(med), "traces")
    ghi("Mục 4.3.3", "Trung vị G_rec/G_con lớn nhất", 10.35, max(med), "traces")
    # checkpoint week14 có cho đúng số trong Bảng 4.8 không? (báo cáo dùng GK_01; log tuần 16 nói week14 trùng)
    ab = pd.read_csv(GK01 / "ablation_results.csv")
    ghi("Mục 4.3.3", "Recall test C4 (GK_01, nguồn Bảng 4.8)", 0.9168,
        ab[(ab["Cấu hình"] == "MSLG_CAE + L_con + Adaptive") & (ab["Tập"] == "Test")].Recall.mean(), "GK_01 ablation_results.csv")


def nhom_kde():
    import numpy as _np
    from scipy.stats import gaussian_kde

    def do(z):
        sv, yv, st, yt = z["s_val"].astype(float), z["y_val"], z["s_test"].astype(float), z["y_test"]
        ben = sv[yv == 0]; tam = _np.median(ben); rong = max(_np.subtract(*_np.percentile(ben, [75, 25])), 1e-12)
        neg = _np.sort(ben); k = int(_np.floor(len(neg) * 0.10)); t_fpr = _np.nextafter(neg[len(neg) - k - 1], _np.inf)
        t_f1 = chon_nguong(yv, sv)
        L = lambda x: _np.sign(x) * _np.log1p(_np.abs(x))
        # OVL và khoảng cách trung vị không phụ thuộc ngưỡng; phân vị so với ngưỡng tính theo T* (tuần 18: Bảng 4.18 đổi sang T*)
        vt = L((st - tam) / rong); t = L((t_f1 - tam) / rong)
        g = _np.linspace(vt.min(), vt.max(), 800)
        fb, fa = gaussian_kde(vt[yt == 0])(g), gaussian_kde(vt[yt == 1])(g)
        return dict(ovl=float(_np.trapezoid(_np.minimum(fb, fa), g)),
                    kc=float(_np.median(vt[yt == 1]) - _np.median(vt[yt == 0])),
                    a5=float(_np.percentile(vt[yt == 1], 5) - t), a10=float(_np.percentile(vt[yt == 1], 10) - t),
                    b95=float(_np.percentile(vt[yt == 0], 95) - t), trung=bool(t_fpr == t_f1), lech_T=float(t_f1 - t_fpr))
    R = {k: [do(_np.load(GK01 / f"raw_scores_ablation_split{i}_{k}.npz")) for i in range(1, 4)]
         for k in ["ab_C1_Baseline", "ab_C2_Gate", "ab_C3_L_con"]}
    for row, k in zip(BANG["Bảng 4.17"][1:], ["ab_C1_Baseline", "ab_C2_Gate", "ab_C3_L_con"]):
        ghi("Bảng 4.17", f"{row[0]} OVL (TB)", so(row[2])[0], _np.mean([x["ovl"] for x in R[k]]), "GK_01 điểm thô, KDE scipy, lưới 800")
    a = _np.array([x["ovl"] for x in R["ab_C2_Gate"]]); b = _np.array([x["ovl"] for x in R["ab_C3_L_con"]])
    ghi("Mục 4.5", "OVL giảm (C2 → C3)", 0.054, (a - b).mean(), "GK_01", dung_sai=0.0005)
    ghi("Mục 4.5", "OVL giảm ở số lần chia", 3, int((b < a).sum()), "GK_01")
    ghi("Mục 4.5", "OVL: p (ttest_rel)", 0.027, stats.ttest_rel(a, b).pvalue, "GK_01")
    ghi("Mục 4.5", "Khoảng cách trung vị log, chỉ L_rec", 4.43, _np.mean([x["kc"] for x in R["ab_C2_Gate"]]), "GK_01")
    ghi("Mục 4.5", "Khoảng cách trung vị log, tổ hợp", 4.07, _np.mean([x["kc"] for x in R["ab_C3_L_con"]]), "GK_01")
    for row, key in zip(BANG["Bảng 4.18"][1:], ["a5", "a10", "b95"]):
        x2 = _np.array([x[key] for x in R["ab_C2_Gate"]]); x3 = _np.array([x[key] for x in R["ab_C3_L_con"]])
        ghi("Bảng 4.18", f"{row[0]}: chỉ L_rec", so(row[1])[0], x2.mean(), "GK_01, ngưỡng T*")
        ghi("Bảng 4.18", f"{row[0]}: tổ hợp", so(row[2])[0], x3.mean(), "GK_01")
        tot = (x3 < x2) if key == "b95" else (x3 > x2)
        v = so(row[3]); ghi("Bảng 4.18", f"{row[0]}: số lần chia tốt hơn", v[0], int(tot.sum()), "GK_01")
        ghi("Bảng 4.18", f"{row[0]}: p", v[2], stats.ttest_rel(x2, x3).pvalue, "ttest_rel")
    # Bảng 4.18 ghi "ngưỡng T*" nhưng script week12 tính theo ngưỡng FPR_val = 10%: đo chênh nếu dùng đúng T*
    def q(z, dung_tstar):
        sv, yv, st, yt = z["s_val"].astype(float), z["y_val"], z["s_test"].astype(float), z["y_test"]
        ben = sv[yv == 0]; tam = _np.median(ben); rong = max(_np.subtract(*_np.percentile(ben, [75, 25])), 1e-12)
        neg = _np.sort(ben); k = int(_np.floor(len(neg) * 0.1))
        T = chon_nguong(yv, sv) if dung_tstar else _np.nextafter(neg[len(neg) - k - 1], _np.inf)
        L = lambda x: _np.sign(x) * _np.log1p(_np.abs(x)); vt = L((st - tam) / rong); t = L((T - tam) / rong)
        return [_np.percentile(vt[yt == 1], 5) - t, _np.percentile(vt[yt == 1], 10) - t, _np.percentile(vt[yt == 0], 95) - t]
    ch = 0.0
    for kk in ["ab_C2_Gate", "ab_C3_L_con"]:
        zs = [_np.load(GK01 / f"raw_scores_ablation_split{i}_{kk}.npz") for i in range(1, 4)]
        a1 = _np.mean([q(z, True) for z in zs], axis=0); a0 = _np.mean([q(z, False) for z in zs], axis=0)
        ch = max(ch, float(_np.abs(a1 - a0).max()))
    ghi("Bảng 4.18", "Chênh lớn nhất của các phân vị nếu dùng đúng T* thay cho ngưỡng FPR_val = 10%", 0.0, ch, "GK_01",
        dung_sai=0.005, ghi_chu="Script week12 tính theo ngưỡng FPR_val = 10%; từ tuần 18 Bảng 4.18 ghi theo T* "
                                "(p = 0,020 / 0,044 / 0,040), đúng với tiêu đề")


NHOM.update(epoch=nhom_epoch, lambda_=nhom_lambda, kde=nhom_kde)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.modules["kiem_chung_bao_cao"] = sys.modules["__main__"]  # để các file nhóm phụ dùng chung KQ
    import kiem_chung_du_lieu_cau_hinh as _dl
    NHOM.update(dulieu=_dl.nhom_dulieu, cauhinh=_dl.nhom_cauhinh)
    import kiem_chung_nhan as _nh
    NHOM.update(nhan=_nh.nhom_nhan)
    import kiem_chung_doi_chung as _dc
    NHOM.update(doichung=_dc.nhom_doichung, khac=_dc.nhom_khac)
    chon = sys.argv[1:] or list(NHOM)
    for n in chon:
        HIEN_TAI["nhom"] = n
        NHOM[n]()
    out = HERE / "ket_qua" / "kiem_chung_bao_cao.json"
    cu = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    cu = [x for x in cu if x["nhom"] not in chon]
    out.write_text(json.dumps(cu + KQ, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(Counter(x["trang_thai"] for x in KQ))
    for x in KQ:
        if x["trang_thai"] != "khớp":
            print(f'{x["trang_thai"]:12} {x["muc"]:10} {x["mo_ta"]:45} báo cáo {x["bao_cao"]}  tính lại {x["tinh_lai"]}  ({x["nguon"]})')
