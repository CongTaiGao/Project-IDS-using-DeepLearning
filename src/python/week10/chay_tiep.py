"""Chạy tiếp vòng lặp 5 split / Ablation sau khi Colab bị ngắt — SV2, Tuần 10.

VẤN ĐỀ
------
Trên Colab T4, phần 5 split mất hơn 6 tiếng và hay bị ngắt giữa chừng. Notebook hiện tại:

1. đặt thư mục kết quả theo **giờ chạy** (`SHARED_SPLITS_<timestamp>`), nên chạy lại là sang
   thư mục mới, mất dấu phần đã xong;
2. lưu vào `/content`, mà runtime bị thu hồi thì `/content` mất sạch;
3. giữ kết quả từng split trong biến Python (`rows_5s`, `pred_5s`, `hist_5s`...) — mất kernel
   là mất hết, kể cả những thứ không có trong CSV (lịch sử loss, latent cho t-SNE).

CÁCH LÀM
--------
- Thư mục kết quả **cố định**, đặt trên **Google Drive**.
- Xong mỗi split thì gói **mọi thứ split đó thêm vào các biến** thành một file
  `split{n}.pkl` (ghi ra file tạm rồi đổi tên, nên không bao giờ có file dở dang).
- Chạy lại: split nào đã có `.pkl` thì nạp vào và bỏ qua, chưa có thì chạy.
- Ablation: cặp (cấu hình, split) nào đã có trong `ablation_results.csv` thì bỏ qua.
- Ghi **dấu vân tay cấu hình** lúc chạy lần đầu; chạy tiếp mà cấu hình đã đổi thì **dừng
  ngay**, không trộn kết quả của hai cấu hình vào một bảng.

Bỏ qua phần đã xong không làm đổi kết quả phần sau: mỗi lần huấn luyện đều tự đặt lại seed
(`reset_seed(seed_id)` trước `train_dl`, `run_w6` tự seed ở dòng đầu, mô hình sklearn có
`random_state`). Phần tự kiểm tra cuối file chứng minh điều này trên một vòng lặp mô phỏng.

Giới hạn: đơn vị lưu là **một split**. Bị ngắt giữa split thì chạy lại split đó từ đầu
(trên T4 mất tối đa khoảng 1 tiếng).

CÁCH CẮM VÀO NOTEBOOK: xem docs/logs/week10/huong_dan_chay_tiep_colab.md
"""

import hashlib
import json
import os
import pickle

import pandas as pd

FILE_CAU_HINH = "cau_hinh.json"


def _ghi_an_toan(duong_dan, ghi):
    """Ghi ra file tạm rồi đổi tên: bị ngắt giữa lúc ghi thì file cũ vẫn nguyên vẹn."""
    tam = duong_dan + ".tam"
    ghi(tam)
    os.replace(tam, duong_dan)


def kiem_tra_cau_hinh(thu_muc, cau_hinh, ten=FILE_CAU_HINH):
    """Lần đầu: ghi cấu hình. Các lần sau: cấu hình phải giống hệt, không thì dừng.

    `cau_hinh` là dict bất kỳ (seed, các *_cfg, t_beta...). `ten`: tên file lưu, để phần 5 split
    và phần Ablation giữ dấu vân tay riêng. Trả về mã băm 12 ký tự.

    Chỉ so được **giá trị cấu hình**; sửa code (kiến trúc, hàm loss) thì nó không thấy —
    khi đó tự đổi sang thư mục mới.
    """
    os.makedirs(thu_muc, exist_ok=True)
    noi_dung = json.dumps(cau_hinh, sort_keys=True, ensure_ascii=False, default=str, indent=1)
    ma = hashlib.sha256(noi_dung.encode("utf-8")).hexdigest()[:12]
    duong_dan = os.path.join(thu_muc, ten)
    if os.path.exists(duong_dan):
        with open(duong_dan, encoding="utf-8") as f:
            cu = f.read()
        if cu != noi_dung:
            raise RuntimeError(
                f"Cấu hình KHÁC với lần chạy trước trong {thu_muc}. Không chạy tiếp để tránh trộn "
                f"kết quả hai cấu hình. Đổi CHAY_TIEP_DIR sang thư mục mới, hoặc hoàn lại cấu hình. "
                f"So sánh với file {ten} để biết khác ở đâu.")
        print(f"[chạy tiếp] Cấu hình khớp lần trước (mã {ma}).")
    else:
        _ghi_an_toan(duong_dan, lambda p: open(p, "w", encoding="utf-8").write(noi_dung))
        print(f"[chạy tiếp] Lần chạy đầu, đã ghi cấu hình (mã {ma}).")
    return ma


def chup(kho):
    """Chụp trạng thái các biến tích luỹ trước khi chạy một split.

    `kho`: dict tên -> list hoặc dict (vd {"rows_5s": rows_5s, "pred_5s": pred_5s, ...}).
    """
    return {ten: (len(v) if isinstance(v, list) else {k: id(x) for k, x in v.items()})
            for ten, v in kho.items()}


def luu_split(thu_muc, split_no, kho, truoc, them=None):
    """Lưu phần split vừa chạy thêm vào các biến, cộng `them` (vd vis_data), thành split{n}.pkl."""
    goi = {}
    for ten, v in kho.items():
        if isinstance(v, list):
            goi[ten] = v[truoc[ten]:]
        else:   # dict: lấy khoá mới, hoặc khoá cũ nhưng đã bị gán giá trị khác
            goi[ten] = {k: x for k, x in v.items() if truoc[ten].get(k) != id(x)}
    goi["_them"] = them or {}
    duong_dan = os.path.join(thu_muc, f"split{split_no}.pkl")

    def ghi(p):
        with open(p, "wb") as f:
            pickle.dump(goi, f, protocol=pickle.HIGHEST_PROTOCOL)
    _ghi_an_toan(duong_dan, ghi)
    print(f"[chạy tiếp] Đã lưu split {split_no} -> {duong_dan}")


def nap_split(thu_muc, split_no, kho):
    """Split đã xong thì nạp lại vào các biến và trả về phần `them`; chưa xong thì trả về None."""
    duong_dan = os.path.join(thu_muc, f"split{split_no}.pkl")
    if not os.path.exists(duong_dan):
        return None
    with open(duong_dan, "rb") as f:
        goi = pickle.load(f)
    for ten, v in kho.items():
        if isinstance(v, list):
            v.extend(goi[ten])
        else:
            v.update(goi[ten])
    print(f"[chạy tiếp] Split {split_no} đã xong từ trước -> nạp lại, bỏ qua.")
    return goi["_them"]


def nap_ablation(thu_muc, ten_csv="ablation_results.csv"):
    """Trả về (các dòng đã có, {cấu hình: số tham số}, tập (cấu hình, split) đã xong)."""
    duong_dan = os.path.join(thu_muc, ten_csv)
    if not os.path.exists(duong_dan):
        return [], {}, set()
    df = pd.read_csv(duong_dan, float_precision="round_trip")   # đọc đúng từng bit, không lệch số cuối
    # chỉ tính là xong khi đủ cả hai dòng Validation và Test của cặp đó
    du = df.groupby(["Cấu hình", "Split"])["Tập"].nunique()
    xong = {k for k, n in du.items() if n >= 2}
    df = df[[(c, s) in xong for c, s in zip(df["Cấu hình"], df["Split"])]]
    tham_so = dict(zip(df["Cấu hình"], df["Số tham số"]))
    print(f"[chạy tiếp] Ablation: {len(xong)} cặp (cấu hình, split) đã xong.")
    return df.to_dict("records"), tham_so, xong


if __name__ == "__main__":
    # TỰ KIỂM TRA: mô phỏng vòng lặp 5 split, bị "ngắt" sau split 2 rồi chạy tiếp,
    # so với chạy liền một mạch. Hai kết quả phải giống hệt.
    import shutil
    import tempfile

    import numpy as np

    def mot_split(split_no, kho, vis):
        rng = np.random.default_rng(1000 + split_no)        # tự seed như reset_seed
        kho["rows"].append({"Split": split_no, "AUROC": float(rng.random())})
        kho["params"]["MSLG-CAE"] = 879079                    # khoá bị ghi đè mỗi split
        kho["pred"][(split_no, "MSLG-CAE")] = rng.random(5)
        kho["hist"][(split_no, "MSLG-CAE")] = pd.DataFrame({"Epoch": [1, 2], "L": rng.random(2)})
        return {"z": rng.random(3)} if split_no == 1 else vis

    def chay(thu_muc, ngat_sau=None):
        kho = {"rows": [], "params": {}, "pred": {}, "hist": {}}
        vis = {}
        kiem_tra_cau_hinh(thu_muc, {"seeds": [1, 2, 3, 4, 5], "beta": 2.0})
        for split_no in range(1, 6):
            them = nap_split(thu_muc, split_no, kho)
            if them is not None:
                vis = them.get("vis_data", vis)
                continue
            if ngat_sau is not None and split_no > ngat_sau:
                raise KeyboardInterrupt
            truoc = chup(kho)
            vis = mot_split(split_no, kho, vis)
            luu_split(thu_muc, split_no, kho, truoc, {"vis_data": vis} if split_no == 1 else None)
        return kho, vis

    goc = tempfile.mkdtemp()
    try:
        a, va = chay(os.path.join(goc, "lien_mach"))
        tm = os.path.join(goc, "bi_ngat")
        try:
            chay(tm, ngat_sau=2)
        except KeyboardInterrupt:
            print("-> mô phỏng Colab bị ngắt sau split 2")
        assert sorted(os.listdir(tm)) == ["cau_hinh.json", "split1.pkl", "split2.pkl"]
        b, vb = chay(tm)

        assert a["rows"] == b["rows"] and a["params"] == b["params"]
        assert a["pred"].keys() == b["pred"].keys()
        assert all(np.array_equal(a["pred"][k], b["pred"][k]) for k in a["pred"])
        assert all(a["hist"][k].equals(b["hist"][k]) for k in a["hist"])
        assert np.array_equal(va["z"], vb["z"])

        try:   # đổi cấu hình rồi chạy tiếp -> phải bị chặn
            kiem_tra_cau_hinh(tm, {"seeds": [1, 2, 3, 4, 5], "beta": 1.0})
            raise AssertionError("đáng lẽ phải bị chặn")
        except RuntimeError:
            print("-> đổi cấu hình: bị chặn đúng")

        # Ablation: cặp chỉ có dòng Validation (ghi dở) không được tính là xong
        pd.DataFrame([
            {"Cấu hình": "C1", "Split": 1, "Tập": "Validation", "Số tham số": 10},
            {"Cấu hình": "C1", "Split": 1, "Tập": "Test", "Số tham số": 10},
            {"Cấu hình": "C2", "Split": 1, "Tập": "Validation", "Số tham số": 11},
        ]).to_csv(os.path.join(tm, "ablation_results.csv"), index=False)
        dong, ts, xong = nap_ablation(tm)
        assert xong == {("C1", 1)} and len(dong) == 2 and ts == {"C1": 10}
        print("Tự kiểm tra: ĐẠT — chạy tiếp cho kết quả giống hệt chạy liền mạch")
    finally:
        shutil.rmtree(goc)
