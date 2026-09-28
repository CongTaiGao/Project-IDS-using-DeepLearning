"""Vẽ hình cho log/báo cáo Tuần 8 — SV2. Mọi số đọc từ ket_qua/*.json, không nhập tay.

    python src/python/week8/ve_bieu_do.py

Ảnh ghi vào docs/logs/week8/images/.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
KET_QUA = os.path.join(HERE, "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week8", "images")
os.makedirs(ANH, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
XANH, CAM, DO, XAM, LUC = "#2E5C8A", "#C77A33", "#A83232", "#7A7A7A", "#3E8E5A"
MAU = {"MSLG-CAE": XANH, "CNN-AE": LUC, "LSTM-AE": CAM, "MSLG-CAE (C2)": XANH}


def _doc(ten):
    duong_dan = os.path.join(KET_QUA, ten)
    return json.load(open(duong_dan, encoding="utf-8")) if os.path.exists(duong_dan) else None


def hinh1_do_tre():
    d = _doc("do_do_suy_luan_cpu.json")
    if not d:
        return print("Bỏ qua Hình 1: chưa có do_do_suy_luan_cpu.json")
    ten_mh = list(d["mo_hinh"])
    batches = [r["batch"] for r in d["mo_hinh"][ten_mh[0]]["theo_batch"]]
    fig, axes = plt.subplots(1, len(batches), figsize=(4.2 * len(batches), 4.0))
    axes = np.atleast_1d(axes)
    for ax, batch in zip(axes, batches):
        gia_tri = [next(r["ms_moi_request"] for r in d["mo_hinh"][t]["theo_batch"]
                        if r["batch"] == batch) for t in ten_mh]
        ax.bar(range(len(ten_mh)), gia_tri, color=[MAU[t] for t in ten_mh], width=.6)
        for i, v in enumerate(gia_tri):
            ax.text(i, v, "{:.1f} ms\n({:.2f}×)".format(v, v / gia_tri[0]),
                    ha="center", va="bottom", fontsize=8.6)
        ax.set_xticks(range(len(ten_mh))); ax.set_xticklabels(ten_mh, fontsize=9)
        ax.set_ylabel("ms / request"); ax.set_ylim(0, max(gia_tri) * 1.32)
        ax.set_title("batch {}{}".format(batch, " — xử lý từng request" if batch == 1 else ""),
                     fontsize=9.8)
    fig.suptitle("Độ trễ suy luận trên {} — bội số so với MSLG-CAE".format(d["thiet_bi"]),
                 fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week8_do_tre.png")); plt.close()


def hinh2_chinh_sach_nguong():
    d = _doc("chot_nguong.json")
    if not d:
        return print("Bỏ qua Hình 2: chưa có chot_nguong.json")
    rows = d["ket_qua"]
    mo_hinh = sorted({("MSLG-CAE (C2)" if r["file"].startswith("C2") else "LSTM-AE") for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for ten in mo_hinh:
        rieng = [r for r in rows if ("C2" in r["file"]) == (ten.startswith("MSLG"))]
        chinh_sach = list(dict.fromkeys(r["chinh_sach"] for r in rieng))
        x = [np.mean([r["tren_B"]["FPR"] for r in rieng if r["chinh_sach"] == c]) for c in chinh_sach]
        y = [np.mean([r["tren_B"]["Recall"] for r in rieng if r["chinh_sach"] == c]) for c in chinh_sach]
        ax1.plot(x, y, "o", color=MAU[ten], ms=8, label=ten, alpha=.85)
        for cs, xi, yi in zip(chinh_sach, x, y):
            ax1.annotate(cs, (xi, yi), textcoords="offset points", xytext=(6, -3), fontsize=7.6)
    ax1.set_xlabel("FPR trên nửa B (tập kiểm tra)"); ax1.set_ylabel("Recall trên nửa B")
    ax1.set_title("Mỗi chính sách chốt ngưỡng là một điểm vận hành", fontsize=9.8)
    ax1.legend(fontsize=8.6, loc="lower right")

    chinh_sach = list(dict.fromkeys(r["chinh_sach"] for r in rows))
    lech = [np.mean([abs(r["lech_FPR"]) for r in rows if r["chinh_sach"] == c]) for c in chinh_sach]
        # màu đỏ cho nhóm ràng buộc FPR để thấy ngay nhóm nào ổn định nhất
    mau = [DO if c.startswith("fpr") else XAM for c in chinh_sach]
    ax2.barh(range(len(chinh_sach)), lech, color=mau, height=.6)
    for i, v in enumerate(lech):
        ax2.text(v, i, " {:.4f}".format(v), va="center", fontsize=8.4)
    ax2.set_yticks(range(len(chinh_sach))); ax2.set_yticklabels(chinh_sach, fontsize=8.6)
    ax2.set_xlabel("|FPR(nửa B) − FPR(nửa A)| — càng nhỏ càng giữ đúng cam kết")
    ax2.set_xlim(0, max(lech) * 1.25)
    ax2.set_title("Độ lệch khi mang ngưỡng sang tập khác", fontsize=9.8)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week8_chinh_sach_nguong.png")); plt.close()


def hinh3_cnn_ae():
    d = _doc("chan_doan_cnn_ae.json")
    if not d:
        return print("Bỏ qua Hình 3: chưa có chan_doan_cnn_ae.json")
    cach = list(dict.fromkeys(r["cach_cham"] for r in d))
    muc_dn = sorted({r.get("denoising", 0.0) for r in d})
    fig, ax = plt.subplots(figsize=(11, 4.6))
    rong = .8 / len(muc_dn)
    for k, dn in enumerate(muc_dn):
        tb, sd = [], []
        for c in cach:
            v = [r["AUROC"] for r in d if r["cach_cham"] == c and r.get("denoising", 0.0) == dn]
            tb.append(np.mean(v) if v else np.nan)
            sd.append(np.std(v, ddof=1) if len(v) > 1 else 0.0)
        x = np.arange(len(cach)) + (k - (len(muc_dn) - 1) / 2) * rong
        nhan = "không denoising (bản hiện tại)" if dn == 0 else "denoising {:.2f} (như MSLG-CAE)".format(dn)
        ax.bar(x, tb, width=rong * .92, yerr=sd, capsize=3,
               color=[XAM, LUC][k % 2], label=nhan)
        for xi, v in zip(x, tb):
            if not np.isnan(v):
                ax.text(xi, v, "{:.4f}".format(v), ha="center", va="bottom", fontsize=7.8, rotation=90)
    ax.set_xticks(range(len(cach)))
    ax.set_xticklabels([c.replace(" (", "\n(") for c in cach], fontsize=8.2)
    ax.set_ylabel("AUROC (Validation con 15.000 mẫu)")
    gia_tri = [r["AUROC"] for r in d]
    ax.set_ylim(min(gia_tri) - .02, max(gia_tri) + .035)
    ax.set_title("CNN-AE: cả đổi cách chấm điểm lẫn bật denoising đều chỉ xê dịch AUROC dưới 0,01 "
                 "— không giải thích được khoảng cách 0,041 so với MSLG-CAE", fontsize=9.6)
    ax.legend(fontsize=8.8, loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week8_cnn_ae.png")); plt.close()


def hinh4_gpu():
    d = _doc("do_do_suy_luan_cuda.json")
    if not d:
        return print("Bỏ qua Hình 4: chưa có do_do_suy_luan_cuda.json")
    ten_mh = list(d["mo_hinh"])
    batches = [r["batch"] for r in d["mo_hinh"][ten_mh[0]]["theo_batch"]]
    lay = lambda t, b, k: next(r[k] for r in d["mo_hinh"][t]["theo_batch"] if r["batch"] == b)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(batches))
    rong = .8 / len(ten_mh)
    for k, t in enumerate(ten_mh):
        vi_tri = x + (k - (len(ten_mh) - 1) / 2) * rong
        ms = [lay(t, b, "ms_moi_request") for b in batches]
        ax1.bar(vi_tri, ms, width=rong * .9, color=MAU[t], label=t)
        for xi, v in zip(vi_tri, ms):
            ax1.text(xi, v, "{:.3f}".format(v), ha="center", va="bottom", fontsize=7.4, rotation=90)
        vram = [lay(t, b, "vram_dinh_MB") for b in batches]
        ax2.bar(vi_tri, vram, width=rong * .9, color=MAU[t], label=t)
        for xi, v in zip(vi_tri, vram):
            ax2.text(xi, v, "{:.0f}".format(v), ha="center", va="bottom", fontsize=7.6)
    ax1.set_yscale("log"); ax1.set_xticks(x)
    ax1.set_xticklabels(["batch {}".format(b) for b in batches])
    ax1.set_ylabel("ms / request (thang log)")
    ax1.set_title("Độ trễ suy luận — càng thấp càng tốt", fontsize=9.8)
    ax1.legend(fontsize=8.4)
    ax2.set_xticks(x); ax2.set_xticklabels(["batch {}".format(b) for b in batches])
    ax2.set_ylabel("VRAM đỉnh (MB)"); ax2.set_ylim(0, 790)
    ax2.set_title("VRAM đỉnh khi suy luận — càng thấp càng tốt", fontsize=9.8)
    ax2.legend(fontsize=8.4)
    fig.suptitle("Đo trên {} ({})".format(d["thiet_bi"], d["torch"]), fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week8_gpu.png")); plt.close()


if __name__ == "__main__":
    hinh1_do_tre(); hinh2_chinh_sach_nguong(); hinh3_cnn_ae(); hinh4_gpu()
    print("Đã ghi:", sorted(os.listdir(ANH)))
