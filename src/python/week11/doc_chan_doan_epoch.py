"""Đọc kết quả chẩn đoán theo epoch và so các quy tắc chọn checkpoint — SV2, Tuần 11.

Đầu vào: file chan_doan_epoch_split{n}.csv do cell_chan_doan_epoch.py sinh ra (mỗi dòng là một epoch
của một mô hình, có Val CE, Val AUROC, Test AUROC, Test Recall@FPR10).

Với TỪNG mô hình, script mô phỏng các quy tắc chọn checkpoint trên cùng một lần huấn luyện:
  - CE, dừng sớm patience 5      (cách hiện tại trên main)
  - CE, dừng sớm patience 10     (kiên nhẫn hơn)
  - CE thấp nhất, không dừng sớm (chạy hết rồi lấy epoch có Val CE nhỏ nhất)
  - Epoch cuối, trần 30 / trần 50 (không chọn gì cả)
  - AUROC, dừng sớm patience 5   (đề xuất của SV1)
  - AUROC cao nhất, không dừng sớm
rồi báo mỗi quy tắc giữ lại epoch nào và epoch đó đạt bao nhiêu trên Test.

Dòng "Tốt nhất có thể trên Test" chỉ là mốc tham chiếu (cận trên), KHÔNG phải một quy tắc dùng được,
vì nó nhìn vào Test.

Cách đọc kết quả: nếu các quy tắc CE cách quy tắc AUROC dưới ~0,002 AUROC trên Test thì giữ CE (không
cần nhãn tấn công). Nếu cách xa thì chọn theo AUROC là có cơ sở, với điều kiện áp cho cả ba mô hình.
Kết quả của MỘT split chỉ đủ để chọn hướng; muốn chắc thì chạy thêm 1–2 split.

Cách chạy:  python src/python/week11/doc_chan_doan_epoch.py <file csv> [thư mục ghi hình]
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def dung_som(gia_tri, patience, nho_la_tot=True, tran=None):
    """Mô phỏng EarlyStopping của notebook (min_delta = 0). Trả về (epoch được giữ, epoch dừng)."""
    tot, giu, dem = None, None, 0
    for epoch, v in enumerate(gia_tri, 1):
        if tran is not None and epoch > tran:
            return giu, tran
        hon = tot is None or (v < tot if nho_la_tot else v > tot)
        if hon:
            tot, giu, dem = v, epoch, 0
        else:
            dem += 1
            if dem >= patience:
                return giu, epoch
    return giu, len(gia_tri)


def cac_quy_tac(x):
    """x: DataFrame của một mô hình, đã xếp theo Epoch. Trả về list (tên, epoch giữ, epoch dừng)."""
    ce, au, n = x["Val CE"].tolist(), x["Val AUROC"].tolist(), len(x)
    qt = [("CE, dừng sớm patience 5 (hiện tại)", *dung_som(ce, 5)),
          ("CE, dừng sớm patience 10", *dung_som(ce, 10)),
          ("CE thấp nhất, không dừng sớm", int(x.loc[x["Val CE"].idxmin(), "Epoch"]), n)]
    for tran in (30, 50):
        if n >= tran:
            qt.append((f"Epoch cuối, trần {tran}", tran, tran))
    if n not in (30, 50):
        qt.append((f"Epoch cuối ({n})", n, n))
    qt += [("AUROC, dừng sớm patience 5", *dung_som(au, 5, nho_la_tot=False)),
           ("AUROC cao nhất, không dừng sớm", int(x.loc[x["Val AUROC"].idxmax(), "Epoch"]), n)]
    return qt


def phan_tich(df):
    ket = {}
    for mo, x in df.groupby("Model", sort=False):
        x = x.sort_values("Epoch").reset_index(drop=True)
        theo_epoch = x.set_index("Epoch")
        dong = []
        for ten, giu, dung in cac_quy_tac(x):
            r = theo_epoch.loc[giu]
            dong.append({"quy_tac": ten, "epoch_giu": int(giu), "epoch_dung": int(dung),
                         "val_ce": float(r["Val CE"]), "val_auroc": float(r["Val AUROC"]),
                         "test_auroc": float(r["Test AUROC"]), "test_recall": float(r["Test Recall@FPR10"])})
        tot = x.loc[x["Test AUROC"].idxmax()]
        ket[mo] = {"so_epoch": int(len(x)), "quy_tac": dong,
                   "tot_nhat_tren_test": {"epoch": int(tot["Epoch"]), "test_auroc": float(tot["Test AUROC"]),
                                          "test_recall": float(x["Test Recall@FPR10"].max())},
                   "tuong_quan_ce_auroc": float(x["Val CE"].corr(x["Val AUROC"], method="spearman"))}
    return ket


def ve(df, ket, duong_dan):
    mo_hinh = list(ket)
    fig, axes = plt.subplots(2, len(mo_hinh), figsize=(5.2 * len(mo_hinh), 6.6), squeeze=False, sharex="col")
    for j, mo in enumerate(mo_hinh):
        x = df[df["Model"] == mo].sort_values("Epoch")
        a1, a2 = axes[0][j], axes[1][j]
        a1.plot(x["Epoch"], x["Val CE"], color="#7A7A7A", lw=1.5)
        a1.set_yscale("log"); a1.set_title(mo, fontsize=10); a1.grid(alpha=.3)
        a2.plot(x["Epoch"], x["Val AUROC"], color="#2E5C8A", lw=1.5, label="Val AUROC")
        a2.plot(x["Epoch"], x["Test AUROC"], color="#C77A33", lw=1.2, ls="--", label="Test AUROC")
        a2.grid(alpha=.3); a2.set_xlabel("Epoch")
        chon = {q["quy_tac"]: q for q in ket[mo]["quy_tac"]}
        for ten, mau in (("CE, dừng sớm patience 5 (hiện tại)", "#A83232"), ("AUROC cao nhất, không dừng sớm", "#3E8E5A")):
            if ten in chon:
                e = chon[ten]["epoch_giu"]
                for a in (a1, a2):
                    a.axvline(e, color=mau, lw=1.1, ls=":")
                a2.annotate(f"{'CE' if ten.startswith('CE') else 'AUROC'} chọn epoch {e}", (e, chon[ten]["val_auroc"]),
                            textcoords="offset points", xytext=(5, -14 if ten.startswith("CE") else 6), fontsize=7.8, color=mau)
        if j == 0:
            a1.set_ylabel("Val CE (thang log)"); a2.set_ylabel("AUROC"); a2.legend(fontsize=8, loc="lower right")
    fig.suptitle("Val CE và AUROC theo epoch\nvạch đỏ: epoch do CE (patience 5) giữ lại; vạch xanh: epoch có Val AUROC cao nhất", fontsize=9.2)
    plt.tight_layout(); plt.savefig(duong_dan, dpi=150); plt.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    csv = sys.argv[1]
    thu_muc = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(csv))
    df = pd.read_csv(csv)
    ket = phan_tich(df)
    goc = os.path.splitext(os.path.basename(csv))[0]
    with open(os.path.join(thu_muc, goc + "_so_quy_tac.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)
    ve(df, ket, os.path.join(thu_muc, goc + ".png"))

    for mo, k in ket.items():
        hien_tai = k["quy_tac"][0]
        print(f"\n== {mo} — {k['so_epoch']} epoch | tương quan hạng Val CE ~ Val AUROC: {k['tuong_quan_ce_auroc']:+.2f} "
              f"(âm = CE giảm thì AUROC tăng, tức CE là chỉ dấu tốt)")
        print(f"   {'Quy tắc chọn checkpoint':38s} {'giữ':>4s} {'dừng':>5s} {'Val AUROC':>10s} {'Test AUROC':>11s} {'so hiện tại':>12s} {'Recall@FPR10':>13s}")
        for q in k["quy_tac"]:
            print(f"   {q['quy_tac']:38s} {q['epoch_giu']:4d} {q['epoch_dung']:5d} {q['val_auroc']:10.4f} {q['test_auroc']:11.4f} "
                  f"{q['test_auroc'] - hien_tai['test_auroc']:+12.4f} {q['test_recall']:13.4f}")
        t = k["tot_nhat_tren_test"]
        print(f"   {'(mốc) Tốt nhất có thể trên Test':38s} {t['epoch']:4d} {'':5s} {'':10s} {t['test_auroc']:11.4f} "
              f"{t['test_auroc'] - hien_tai['test_auroc']:+12.4f} {t['test_recall']:13.4f}")
    print(f"\nĐã ghi: {goc}_so_quy_tac.json, {goc}.png trong {thu_muc}")
