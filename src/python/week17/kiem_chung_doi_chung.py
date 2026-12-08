"""Nhóm kiểm chứng chi tiết ba phương pháp đối chứng một lớp (mục 3.6.4, 4.2.3) và Bảng 4.16, Hình 4.6, mục 4.6."""
import json
import re

import numpy as np
import pandas as pd

import kiem_chung_bao_cao as K

DIAG = K.ROOT / "docs/logs/week12/results/sv2_results/neutral_ad_colab_kiem_tra"


def nhom_doichung():
    st = pd.read_csv(K.SOTA / "sota_results.csv")
    te = st[st["Tập"] == "Test"]
    f5 = pd.read_csv(K.GK02 / "five_seed_results.csv")
    # Deep SVDD
    ds = te[te.Model == "Deep SVDD"].sort_values("Split")
    K.ghi("Mục 4.2.3", "Deep SVDD AUROC test nhỏ nhất", 0.894, ds.AUROC.min(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "Deep SVDD AUROC test lớn nhất", 0.916, ds.AUROC.max(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "Deep SVDD vòng chọn nhỏ nhất", 29, ds["Selected Epoch"].min(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "Deep SVDD vòng chọn lớn nhất", 30, ds["Selected Epoch"].max(), "sota_results.csv")
    l0, l1 = [], []
    for k in range(1, 6):
        h = pd.read_csv(K.SOTA / f"history_split{k}_Deep_SVDD.csv")
        h = h[h["Giai đoạn"] != "Pretrain AE"]
        l0.append(h["Val loss benign"].iloc[0]); l1.append(h["Val loss benign"].min())
    K.ghi("Mục 4.2.3", "Deep SVDD val loss vòng đầu (TB, 'khoảng 0,20')", 0.20, np.mean(l0), "history_split*_Deep_SVDD.csv", dung_sai=0.05)
    K.ghi("Mục 4.2.3", "Deep SVDD val loss nhỏ nhất (TB, 'khoảng 0,003')", 0.003, np.mean(l1), "history", dung_sai=0.0015)
    K.ghi("Mục 4.2.3", "Deep SVDD FPR test TB", 0.0986, ds.FPR.mean(), "sota_results.csv")
    # MemAE theo từng lần chia
    me = te[te.Model == "MemAE"].set_index("Split")
    mn = {k: pd.read_csv(K.SOTA / f"history_split{k}_MemAE.csv")["Val loss benign"] for k in range(1, 6)}
    hoi_tu = [1, 3, 5]
    K.ghi("Mục 4.2.3", "MemAE lần chia 1,3,5: val loss nhỏ nhất ≥ 0,10", 0.10, min(mn[k].min() for k in hoi_tu), "history MemAE", dung_sai=0.005)
    K.ghi("Mục 4.2.3", "MemAE lần chia 1,3,5: val loss nhỏ nhất ≤ 0,15", 0.15, max(mn[k].min() for k in hoi_tu), "history MemAE", dung_sai=0.005)
    K.ghi("Mục 4.2.3", "MemAE 1,3,5: Recall nhỏ nhất", 0.856, me.loc[hoi_tu, "Recall"].min(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE 1,3,5: Recall lớn nhất", 0.868, me.loc[hoi_tu, "Recall"].max(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE 1,3,5: AUROC nhỏ nhất", 0.937, me.loc[hoi_tu, "AUROC"].min(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE 1,3,5: AUROC lớn nhất", 0.945, me.loc[hoi_tu, "AUROC"].max(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE lần chia 2: val loss nhỏ nhất", 1.23, mn[2].min(), "history")
    K.ghi("Mục 4.2.3", "MemAE lần chia 2: Recall", 0.751, me.loc[2, "Recall"], "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE lần chia 2: AUROC", 0.897, me.loc[2, "AUROC"], "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE lần chia 4: val loss vòng đầu", 3.44, mn[4].iloc[0], "history")
    K.ghi("Mục 4.2.3", "MemAE lần chia 4: val loss nhỏ nhất", 3.35, mn[4].min(), "history")
    K.ghi("Mục 4.2.3", "MemAE lần chia 4: Recall", 0.270, me.loc[4, "Recall"], "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE lần chia 4: AUROC", 0.664, me.loc[4, "AUROC"], "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE FPR test TB", 0.0975, te[te.Model == "MemAE"].FPR.mean(), "sota_results.csv")
    cn = f5[(f5.Model == "CNN-AE") & (f5["Tập"] == "Test")].set_index("Split").loc[hoi_tu, "AUROC"]
    K.ghi("Mục 4.2.3", "CNN-AE AUROC các lần chia 1,3,5: nhỏ nhất", 0.951, cn.min(), "GK_02 five_seed")
    K.ghi("Mục 4.2.3", "CNN-AE AUROC các lần chia 1,3,5: lớn nhất", 0.964, cn.max(), "GK_02 five_seed")
    # chi phí
    K.ghi("Mục 4.2.3", "Deep SVDD tham số (triệu)", 0.95, te[te.Model == "Deep SVDD"].Params.mean() / 1e6, "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE tham số (triệu)", 1.00, te[te.Model == "MemAE"].Params.mean() / 1e6, "sota_results.csv")
    K.ghi("Mục 4.2.3", "Deep SVDD huấn luyện (s, TB)", 399, te[te.Model == "Deep SVDD"]["Train Seconds"].mean(), "sota_results.csv")
    K.ghi("Mục 4.2.3", "MemAE huấn luyện (s, TB)", 644, te[te.Model == "MemAE"]["Train Seconds"].mean(), "sota_results.csv")
    nt = pd.read_csv(K.NEUT / "sota_results.csv"); nt = nt[nt["Tập"] == "Test"]
    K.ghi("Mục 4.2.3", "NeuTraL AD tham số nhỏ nhất (triệu)", 5.54, nt.Params.min() / 1e6, "NeuTraLAD sota_results.csv")
    K.ghi("Mục 4.2.3", "NeuTraL AD tham số lớn nhất (triệu)", 5.63, nt.Params.max() / 1e6, "NeuTraLAD sota_results.csv")
    K.ghi("Mục 4.2.3", "NeuTraL AD huấn luyện (s, TB)", 2574, nt["Train Seconds"].mean(), "NeuTraLAD sota_results.csv")
    K.ghi("Mục 4.2.3", "MSLG-CAE tham số (triệu)", 0.84, f5[(f5.Model == "MSLG-CAE") & (f5["Tập"] == "Test")]["Số tham số"].mean() / 1e6, "GK_02")
    # NeuTraL AD: chạm đáy DCL
    d = json.loads((DIAG / "kiem_tra_residual/tom_tat_split1_NeuTraL_AD.json").read_text(encoding="utf-8"))
    day = d["dcl_day_ly_thuyet"]
    K.ghi("Mục 4.2.3", "Đáy lý thuyết DCL (12 view, τ = 0,2)", 0.450705, day, "tom_tat_split1_NeuTraL_AD.json (tối ưu trực tiếp)")
    vl = [pd.read_csv(K.NEUT / f"history_split{k}_NeuTraL_AD.csv")["Val loss benign"] for k in range(1, 6)]
    K.ghi("Mục 4.2.3", "NeuTraL AD val loss nhỏ nhất, lần chia thấp nhất", 0.4507, min(v.min() for v in vl), "history NeuTraL")
    K.ghi("Mục 4.2.3", "NeuTraL AD val loss nhỏ nhất, lần chia cao nhất", 0.4507, max(v.min() for v in vl), "history NeuTraL")
    gn, ga = [], []
    for k in range(1, 6):
        z = np.load(K.NEUT / f"raw_scores_split{k}_NeuTraL_AD.npz")
        s, yy = z["s_test"], z["y_test"]
        gn.append(100 * ((s - day) < 0.001)[yy == 0].mean()); ga.append(100 * ((s - day) < 0.001)[yy == 1].mean())
    K.ghi("Mục 4.2.3", "% mẫu thường cách đáy < 0,001: nhỏ nhất", 99.9, min(gn), "raw_scores NeuTraL", dung_sai=0.05)
    K.ghi("Mục 4.2.3", "% mẫu tấn công cách đáy < 0,001: nhỏ nhất", 82.7, min(ga), "raw_scores NeuTraL", dung_sai=0.05)
    K.ghi("Mục 4.2.3", "% mẫu tấn công cách đáy < 0,001: lớn nhất", 86.8, max(ga), "raw_scores NeuTraL", dung_sai=0.05)
    cd = d["chan_doan_val_benign"]
    K.ghi("Mục 4.2.3", "Cosine đầu vào gốc", 0.623, cd["cos_cheo_dau_vao"], "chẩn đoán Colab (residual)")
    K.ghi("Mục 4.2.3", "Cosine sau biến đổi: nhỏ nhất", 0.792, min(cd["cos_cheo_x_T"]), "chẩn đoán Colab")
    K.ghi("Mục 4.2.3", "Cosine sau biến đổi: lớn nhất", 0.972, max(cd["cos_cheo_x_T"]), "chẩn đoán Colab")
    K.ghi("Mục 4.2.3", "Phần cộng thêm / đầu vào: nhỏ nhất", 12.9, min(cd["do_lon_bien_doi_so_voi_dau_vao"]), "chẩn đoán Colab")
    K.ghi("Mục 4.2.3", "Phần cộng thêm / đầu vào: lớn nhất", 22.5, max(cd["do_lon_bien_doi_so_voi_dau_vao"]), "chẩn đoán Colab")
    K.ghi("Mục 4.2.3", "Cosine biểu diễn ẩn: nhỏ nhất", 0.991, min(cd["cos_cheo_z_view"] + [cd["cos_cheo_z_goc"]]), "chẩn đoán Colab")
    m = json.loads((DIAG / "kiem_tra_nhanh/tom_tat_split1_NeuTraL_AD_mul.json").read_text(encoding="utf-8"))
    cm = m["chan_doan_val_benign"]
    K.ghi("Mục 4.2.3", "mul: cosine sau biến đổi nhỏ nhất", 0.630, min(cm["cos_cheo_x_T"]), "chẩn đoán Colab (mul)")
    K.ghi("Mục 4.2.3", "mul: cosine sau biến đổi lớn nhất", 0.672, max(cm["cos_cheo_x_T"]), "chẩn đoán Colab (mul)")
    hm = pd.read_csv(DIAG / "kiem_tra_nhanh/history_split1_NeuTraL_AD_mul.csv")
    K.ghi("Mục 4.2.3", "mul: val loss (đứng ở 1,0000)", 1.0000, hm["Val loss benign"].min(), "history mul")
    tst = [r for r in m["ket_qua"] if r["Tập"] == "Test"][0]
    K.ghi("Mục 4.2.3", "mul: AUROC test", 0.508, tst["AUROC"], "tom_tat mul")
    K.ghi("Mục 4.2.3", "mul: thời gian 2 vòng (phút, 'khoảng 13')", 13, hm["Seconds"].sum() / 60, "history mul", dung_sai=1.0)
    # tái lập trên dữ liệu bài gốc (mục 3.6.4)
    dsv = json.loads((K.ROOT / "src/python/week12/ket_qua/tai_lap_deep_svdd_mnist.json").read_text(encoding="utf-8"))
    auc = {x["thu_muc"]: x["auc_deep_svdd"] for x in dsv["luot"]}
    K.ghi("Mục 3.6.4", "Deep SVDD MNIST lớp 0", 97.25, auc.get("lop0"), "tai_lap_deep_svdd_mnist.json")
    K.ghi("Mục 3.6.4", "Deep SVDD MNIST lớp 6", 98.60, auc.get("lop6"), "tai_lap_deep_svdd_mnist.json")
    l2 = [x["auc_deep_svdd"] for x in dsv["luot"] if x["thu_muc"] in ("lop2", "lop2_seed2", "lop2_seed3")]
    K.ghi("Mục 3.6.4", "Deep SVDD MNIST lớp 2: TB 3 lần", 89.78, np.mean(l2) if len(l2) == 3 else None,
          "tai_lap_deep_svdd_mnist.json", ghi_chu="3 lượt đúng cấu hình bài gốc (seed 1, 2, 3); file còn lượt lop2_seed1_aewd_nho (88,18) đổi weight decay của AE, không dùng")
    if len(l2) == 3:
        K.ghi("Mục 3.6.4", "Deep SVDD MNIST lớp 2: std", 2.07, np.std(l2, ddof=1), "tai_lap_deep_svdd_mnist.json")
    nta = json.loads((K.ROOT / "src/python/week12/ket_qua/tai_lap_neutral_ad.json").read_text(encoding="utf-8"))["bo_du_lieu"]
    K.ghi("Mục 3.6.4", "NeuTraL AD NATOPS", 95.08, nta["NATOPS"]["auc_trung_binh"], "tai_lap_neutral_ad.json")
    K.ghi("Mục 3.6.4", "NeuTraL AD Racket Sports", 87.92, nta["RS"]["auc_trung_binh"], "tai_lap_neutral_ad.json")
    K.ghi("Mục 3.6.4", "NeuTraL AD NATOPS: AUC TB các lớp", 95.08, np.mean(nta["NATOPS"]["auc_tung_lop"]), "tính lại từ AUC từng lớp")
    K.ghi("Mục 3.6.4", "NeuTraL AD RS: AUC TB các lớp", 87.92, np.mean(nta["RS"]["auc_tung_lop"]), "tính lại từ AUC từng lớp")


def nhom_khac():
    """Bảng 4.16 (từ output notebook_v2), Hình 4.6 (json KDE), mục 4.6 (t-SNE), số học trong lời văn."""
    nb = json.loads((K.ROOT / "src/notebook_v2.ipynb").read_text(encoding="utf-8"))
    out = "".join("".join(o.get("text", [])) for o in nb["cells"][46].get("outputs", []) if "text" in o)
    rows = re.findall(r"(MSLG-CAE|CNN-AE|LSTM-AE) \| split (\d)/5 \| b1=([\d.]+) ms/request \| b256=([\d.]+) ms/request \| VRAM b256=([\d.]+) MB", out)
    df = pd.DataFrame(rows, columns=["m", "s", "b1", "b256", "vram"]).astype({"b1": float, "b256": float, "vram": float})
    for row in K.BANG["Bảng 4.16"][1:]:
        r = df[df.m == row[0]]
        b1, b1s = K.so(row[1]); b256, _ = K.so(row[2]); v256, _ = K.so(row[4])
        nguon = "output in sẵn của notebook_v2 cell 46 (làm tròn 3 chữ số), chưa có CSV"
        K.ghi("Bảng 4.16", f"{row[0]} độ trễ lô 1 (TB)", b1, r.b1.mean(), nguon, dung_sai=0.001)
        K.ghi("Bảng 4.16", f"{row[0]} độ trễ lô 1 (std)", b1s, r.b1.std(ddof=1), nguon, dung_sai=0.002)
        K.ghi("Bảng 4.16", f"{row[0]} lô 256 (TB)", b256, r.b256.mean(), nguon, dung_sai=0.0006)
        K.ghi("Bảng 4.16", f"{row[0]} VRAM lô 256 (TB)", v256, r.vram.mean(), nguon, dung_sai=0.06)
        # SV1 bổ sung file tổng hợp ngày 01/12 (commit 5b255c8); file từng lần chia không có VRAM lô 1
        tong = K.ROOT / "docs/logs/week16/results/latency_vram_summary.csv"
        v1 = None
        if tong.exists():
            s = pd.read_csv(tong)
            v1 = float(s[(s.Model == row[0]) & (s.Batch == 1)].peak_vram_mb_mean.iloc[0])
        K.ghi("Bảng 4.16", f"{row[0]} VRAM lô 1", K.so(row[3])[0], v1,
              "docs/logs/week16/results/latency_vram_summary.csv (số tổng hợp, chưa có số từng lần chia)", dung_sai=0.0006)
    kd = json.loads((K.ROOT / "src/python/week12/ket_qua/kde_loss_thuan_va_ket_hop.json").read_text(encoding="utf-8"))["theo_nhom"]
    c2, c3 = list(kd.values())
    K.ghi("Mục 4.5 (Hình 4.6)", "Nhóm thường có chuỗi tấn công vượt ngưỡng (%)", 3.8, 100 * c2["Normal, URL có payload"]["ti_le_vuot_nguong"], "kde_loss_thuan_va_ket_hop.json", dung_sai=0.05)
    K.ghi("Mục 4.5 (Hình 4.6)", "Nhóm thường còn lại, chỉ L_rec (%)", 17.3, 100 * c2["Normal, URL sạch"]["ti_le_vuot_nguong"], "json", dung_sai=0.05)
    K.ghi("Mục 4.5 (Hình 4.6)", "Nhóm thường còn lại, tổ hợp (%)", 16.5, 100 * c3["Normal, URL sạch"]["ti_le_vuot_nguong"], "json", dung_sai=0.05)
    z = np.load(K.GK02 / "raw_scores_split1_MSLG-CAE.npz")
    nb_ = round(2000 * (z["y_test"] == 0).mean())
    K.ghi("Mục 4.6", "Số mẫu thường trong 2.000 mẫu phân tầng", 486, nb_, "2000 × tỷ lệ thường của test lần chia 1")
    K.ghi("Mục 4.4.2", "1.276 ≈ 10% của 12.764", 1276, 0.10 * 12764, "số học", dung_sai=0.5)
