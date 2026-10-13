"""[BẢN LÀM TRƯỚC — nhánh test] Bảng RQ1 sẽ ra sao sau khi sửa hai điểm đã nêu? — SV2, Tuần 11.

Log Tuần 10 đề nghị hai sửa đổi trước lượt chốt: LSTM-AE về 50 epoch, One-Class SVM học trên toàn bộ
dữ liệu. Không cần chờ chạy lại mới biết kết quả, vì số của hai cấu hình đó ĐÃ CÓ:
  - LSTM-AE 50 epoch      = lượt trước của SV1 (điểm thô, chấm lại bằng chính sách ngưỡng mới)
  - One-Class SVM toàn bộ = phép đo của SV2 trên laptop (ocsvm_32k.csv), trùng với lượt trước của SV1
Các mô hình còn lại lấy từ lượt 9/10. Ghép theo split (cùng bộ seed) rồi kiểm định như bảng RQ1.

Script so BA KỊCH BẢN để xem kết luận nào đứng vững dù cấu hình baseline đổi:
  A. Lượt trước (v0.2)          — CNN-AE chưa denoising, LSTM-AE 50 epoch, OCSVM toàn bộ
  B. Lượt 9/10                  — CNN-AE có denoising, LSTM-AE 30 epoch, OCSVM 32.000 mẫu
  C. Dự kiến sau khi sửa        — CNN-AE có denoising, LSTM-AE 50 epoch, OCSVM toàn bộ
Một kết luận gọi là "đứng vững" khi nó cùng dấu và cùng mức ý nghĩa (p < 0,05 hay không) ở cả ba.

Giới hạn: kịch bản C ghép mô hình từ hai lượt chạy khác nhau. Việc ghép hợp lệ vì cùng cách chia và
cùng seed (kiểm chứng: Isolation Forest và LOF trùng khít giữa hai lượt), nhưng vẫn là dự báo; số
chính thức phải lấy từ một lượt chạy duy nhất.

ĐẦU VÀO (nhánh main): src/python/week10/ket_qua/{srbh_five_seed.csv, ocsvm_32k.csv},
docs/logs/week8/results/sv1_results_test_F1_v0.2.1/, src/notebook.ipynb (hàm eval_t).
Cách chạy (từ thư mục gốc của checkout main):  python src/snapshots/week11/sv2/sv2_rq1_du_kien.py
Ghi ra: ket_qua/rq1_du_kien.json, rq1_du_kien.md, images/sv2_week11_rq1_ba_kich_ban.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: F401
                             fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA, ANH = os.path.join(HERE, "ket_qua"), os.path.join(HERE, "images")
os.makedirs(KET_QUA, exist_ok=True); os.makedirs(ANH, exist_ok=True)


def tim_goc():
    if os.environ.get("IDS_ROOT"):
        return os.environ["IDS_ROOT"]
    d = HERE
    for _ in range(8):
        if os.path.isfile(os.path.join(d, "src", "python", "week10", "ket_qua", "srbh_five_seed.csv")):
            return d
        d = os.path.dirname(d)
    raise SystemExit("Không thấy src/python/week10/ket_qua/srbh_five_seed.csv — chạy từ checkout main, hoặc đặt IDS_ROOT.")


ROOT = tim_goc()
W10 = os.path.join(ROOT, "src", "python", "week10", "ket_qua")
DIEM_THO = os.path.join(ROOT, "docs", "logs", "week8", "results", "sv1_results_test_F1_v0.2.1")
BASELINE = ["LSTM-AE", "Isolation Forest", "One-Class SVM", "LOF", "CNN-AE"]
CHI_SO = ["Recall", "AUROC", "Precision", "F1", "FPR"]
so = lambda v, n=4: f"{v:.{n}f}".replace(".", ",")
dau = lambda v, n=4: f"{v:+.{n}f}".replace(".", ",").replace("-", "−")


def p_(p, n=4):
    return "< " + so(10 ** -n, n) if p < 10 ** -n else so(p, n)


def lay_eval_t():
    with open(os.path.join(ROOT, "src", "notebook.ipynb"), encoding="utf-8") as f:
        nb = json.load(f)
    ma = next("".join(c["source"]) for c in nb["cells"]
              if c["cell_type"] == "code" and "def eval_t(" in "".join(c["source"]))
    g = dict(globals()); exec(ma, g)
    return g["eval_t"]


def luot_truoc(eval_t):
    rows = []
    for m in ["MSLG-CAE"] + BASELINE:
        for s in range(1, 6):
            z = np.load(os.path.join(DIEM_THO, f"raw_scores_split{s}_{m.replace(' ', '_')}.npz"))
            _, r = eval_t(z["y_val"], z["s_val"], z["y_test"], z["s_test"], beta=1.0, max_fpr=0.10)
            rows.append({"Model": m, "Split": s, **{c: float(r[1][c]) for c in CHI_SO}})
    return pd.DataFrame(rows)


def so_sanh(bang):
    """MSLG-CAE trừ từng baseline, ghép cặp theo split."""
    ket = {}
    mslg = bang[bang.Model == "MSLG-CAE"].set_index("Split").sort_index()
    for m in BASELINE:
        b = bang[bang.Model == m].set_index("Split").sort_index()
        ket[m] = {}
        for c in ("Recall", "AUROC"):
            d = (mslg[c] - b[c]).to_numpy()
            ket[m][c] = {"mslg": float(mslg[c].mean()), "baseline": float(b[c].mean()), "delta": float(d.mean()),
                         "delta_nho_nhat": float(d.min()), "so_split_thang": int((d > 0).sum()), "n": int(len(d)),
                         "p_ttest": float(ttest_rel(mslg[c], b[c]).pvalue)}
    return ket


if __name__ == "__main__":
    A = luot_truoc(lay_eval_t())
    B = pd.read_csv(os.path.join(W10, "srbh_five_seed.csv"))
    B = B[B["Tập"] == "Test"][["Model", "Split"] + CHI_SO]
    oc = pd.read_csv(os.path.join(W10, "ocsvm_32k.csv"))
    oc = oc[oc["Train"] == "Toàn bộ"].assign(Model="One-Class SVM")[["Model", "Split"] + CHI_SO]

    # Kiểm tra tiền đề của việc ghép: OCSVM toàn bộ (laptop, code mới) phải khớp OCSVM lượt trước (máy SV1).
    # Không trùng tuyệt đối vì code mới đổi SVD đặc trưng (64 thành phần lấy 16 -> thẳng 16); lệch đo được ~3e-4.
    lech = (oc.set_index("Split")["Recall"] - A[A.Model == "One-Class SVM"].set_index("Split")["Recall"]).abs().max()
    assert lech < 1e-3, f"OCSVM toàn bộ trên laptop lệch lượt trước {lech}"
    C = pd.concat([B[~B.Model.isin(["LSTM-AE", "One-Class SVM"])], A[A.Model == "LSTM-AE"], oc], ignore_index=True)

    kich_ban = {"A. Lượt trước": so_sanh(A), "B. Lượt 9/10": so_sanh(B), "C. Dự kiến sau khi sửa": so_sanh(C)}
    vung = {}
    for m in BASELINE:
        k = [kich_ban[t][m]["Recall"] for t in kich_ban]
        cung_dau = len({x["delta"] > 0 for x in k}) == 1
        cung_y_nghia = len({x["p_ttest"] < .05 for x in k}) == 1
        vung[m] = {"dung_vung": bool(cung_dau and cung_y_nghia), "ket_luan": (
            "MSLG-CAE hơn, có ý nghĩa ở cả ba kịch bản" if cung_dau and cung_y_nghia and k[0]["p_ttest"] < .05 else
            "hoà (chưa có ý nghĩa) ở cả ba kịch bản" if cung_dau and cung_y_nghia else "đổi theo kịch bản"),
            "delta_min": float(min(x["delta"] for x in k)), "delta_max": float(max(x["delta"] for x in k))}
    bang_C = {m: {c: {"mean": float(C[C.Model == m][c].mean()), "std": float(C[C.Model == m][c].std(ddof=1))} for c in CHI_SO}
              for m in ["MSLG-CAE"] + BASELINE}
    with open(os.path.join(KET_QUA, "rq1_du_kien.json"), "w", encoding="utf-8") as f:
        json.dump({"kich_ban": kich_ban, "do_vung": vung, "bang_du_kien": bang_C,
                   "tien_de_ghep": {"lech_recall_ocsvm_laptop_so_voi_luot_truoc": float(lech)}}, f, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- markdown
    L = ["# Bảng RQ1 dự kiến sau khi sửa hai điểm — bản làm trước Tuần 11 (SV2)", "",
         "> Bản nháp trên nhánh `test`. Kịch bản C ghép số đã có từ hai lượt chạy; số chính thức phải lấy từ một lượt duy nhất.", "",
         "## Bảng dự kiến (kịch bản C) — SR-BH, Test, mean ± std qua 5 split", "",
         "| Mô hình | Precision | Recall | F1 | AUROC | FPR |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    for m in ["MSLG-CAE"] + BASELINE:
        L.append("| {} | {} |".format(m, " | ".join("{} ± {}".format(so(bang_C[m][c]["mean"]), so(bang_C[m][c]["std"]))
                                                   for c in ("Precision", "Recall", "F1", "AUROC", "FPR"))))
    L += ["", "## ΔRecall của MSLG-CAE so với từng baseline, qua ba kịch bản", "",
          "| So với | A. Lượt trước | B. Lượt 9/10 | C. Dự kiến sau khi sửa | Kết luận |", "| :--- | :---: | :---: | :---: | :--- |"]
    for m in BASELINE:
        o = lambda k: "{} ({}/5), p = {}".format(dau(k["delta"]), k["so_split_thang"], p_(k["p_ttest"]))
        L.append("| {} | {} | {} |".format(m, " | ".join(o(kich_ban[t][m]["Recall"]) for t in kich_ban),
                                         ("✅ " if vung[m]["dung_vung"] else "⚠️ ") + vung[m]["ket_luan"]))
    with open(os.path.join(HERE, "rq1_du_kien.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    # ---------------------------------------------------------------- hình
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    y = np.arange(len(BASELINE)); cao = .25
    for k, (t, mau) in enumerate(zip(kich_ban, ("#9AA7B5", "#C77A33", "#2E5C8A"))):
        v = [kich_ban[t][m]["Recall"]["delta"] for m in BASELINE]
        ax.barh(y + (k - 1) * cao, v, cao, color=mau, label=t)
        for i, m in enumerate(BASELINE):
            r = kich_ban[t][m]["Recall"]
            p_chu = p_(r["p_ttest"], 3)
            ax.text(v[i] + .002, i + (k - 1) * cao, "{}  p {}{}".format(dau(r["delta"]), p_chu if p_chu.startswith("<") else "= " + p_chu,
                                                                        "" if r["p_ttest"] < .05 else "  (chưa có ý nghĩa)"),
                    va="center", fontsize=7.6)
    ax.axvline(0, color="#333", lw=.9)
    ax.set_yticks(y); ax.set_yticklabels(BASELINE, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, .15); ax.set_xlabel("ΔRecall tại FPR ≤ 10% (MSLG-CAE trừ baseline), ghép cặp 5 split")
    ax.set_title("Khoảng cách với từng baseline qua ba kịch bản cấu hình", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(ANH, "sv2_week11_rq1_ba_kich_ban.png"), dpi=150); plt.close()

    print(f"Tiền đề ghép: OCSVM toàn bộ (laptop) lệch lượt trước của SV1 tối đa {lech:.1e} Recall -> chấp nhận được\n")
    print(f"{'ΔRecall MSLG-CAE trừ':22s}" + "".join(f"{t:>34s}" for t in kich_ban))
    for m in BASELINE:
        print(f"{m:22s}" + "".join("{:>34s}".format("{:+.4f} ({}/5) p={:.4f}".format(
            kich_ban[t][m]["Recall"]["delta"], kich_ban[t][m]["Recall"]["so_split_thang"], kich_ban[t][m]["Recall"]["p_ttest"])) for t in kich_ban)
              + ("   ĐỨNG VỮNG" if vung[m]["dung_vung"] else "   ĐỔI") + " — " + vung[m]["ket_luan"])
    print("\nΔAUROC:")
    for m in BASELINE:
        print(f"{m:22s}" + "".join("{:>34s}".format("{:+.4f} ({}/5) p={:.4f}".format(
            kich_ban[t][m]["AUROC"]["delta"], kich_ban[t][m]["AUROC"]["so_split_thang"], kich_ban[t][m]["AUROC"]["p_ttest"])) for t in kich_ban))
