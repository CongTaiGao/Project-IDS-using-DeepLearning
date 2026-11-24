"""Chấm điểm bất thường cho request HTTP bằng MSLG-CAE đã huấn luyện.

Nạp checkpoint MSLG-CAE (cấu hình chính: cổng nhân + L_con + L_sparse, trọng số cố định, trần 30 vòng), chấm điểm request
nhập trên Terminal và so với ngưỡng T* đã chọn trên tập xác thực (F1 lớn nhất với FPR <= 10%). Tô màu từng ký tự theo lỗi
tái tạo (cross-entropy) để thấy phần nào của request làm điểm cao.

Mạng, hàm mất mát, mã hóa ký tự và cách chấm điểm dùng chung module của src/python (models.build_conv_ae,
losses.char_ce_tokens, data.encode_char_level, scoring.ce_scores), cùng mã với lượt huấn luyện. Chuẩn hóa chuỗi giống
clean_text trong data.prep_web: NFKC, ký tự điều khiển thành khoảng trắng, gộp khoảng trắng, chữ thường, nối
"phương thức đích phiên bản".

Mặc định dùng lần chia 1 (seed 986923) của lượt chính thức:
  - checkpoint: models/week11/.../ablation/ab_C3_L_con_split_986923_seed_986923.pth. Điểm thô của MSLG-CAE trong bảng
    RQ1 (lượt GK_02) trùng điểm thô của checkpoint này (log tuần 12, mục 2.2), nên đây là mô hình chính.
  - ngưỡng: cột T* dòng Validation của MSLG-CAE, lần chia 1, trong results_w11_GK_02/five_seed_results.csv.
Kiểm tra tái lập: src/python/week16/kiem_tra_demo.py.

Cách chạy (từ thư mục gốc repo):
    python src/python/demo.py "GET /blog/index.php?id=1' or 1=1-- HTTP/1.1"
    python src/python/demo.py /wp-login.php          # chỉ đường dẫn: tự thêm GET ... HTTP/1.1
    python src/python/demo.py                        # chế độ hỏi đáp, gõ từng request, Enter trống để thoát
    python src/python/demo.py --tep requests.txt     # mỗi dòng một request
    python src/python/demo.py --mau                  # chạy vài ví dụ có sẵn
"""

import argparse
import csv
import importlib
import os
import re
import sys
import unicodedata
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("IDS_ROOT") or PKG_DIR.parents[1])
# Nạp các module cùng thư mục như một package, không phụ thuộc tên thư mục (hiện là src/python)
if str(PKG_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PKG_DIR.parent))
_data = importlib.import_module(f"{PKG_DIR.name}.data")
_losses = importlib.import_module(f"{PKG_DIR.name}.losses")
_models = importlib.import_module(f"{PKG_DIR.name}.models")
_scoring = importlib.import_module(f"{PKG_DIR.name}.scoring")

CKPT = ROOT / "models" / "week11" / "sv1_w11_01" / "SHARED_SPLITS_20261019_130436_557577" / "ablation" / \
    "ab_C3_L_con_split_986923_seed_986923.pth"
KET_QUA = ROOT / "docs" / "logs" / "week11" / "results" / "sv1_results" / "results_w11_GK_02" / "five_seed_results.csv"
# Ví dụ lấy từ tập kiểm thử của lần chia 1 (đúng nhãn trong SR-BH 2020), gồm cả trường hợp mô hình đoán sai
MAU = [
    ("GET /blog/wp-includes/js/wp-embed.min.7z.js HTTP/1.1", "Normal"),
    ("GET /blog/index.php/0w45pz4p/amet-et-deleniti-tenetur-minima/embed HTTP/1.1", "Normal"),
    ("GET /blog/index.php/search%25%27++--+/internet/feed HTTP/1.1", "SQL Injection"),
    ("GET /blog/wp-login.php?loggedout=true%0acat+%2fetc%2fpasswd%0a HTTP/1.1", "OS Command Injection, Path Traversal"),
    ("GET /blog/any%0aset-cookie%3a+tamper%3d8e1bfa12-5f46-4ccd-8412-1d519dcf941a?rsd HTTP/1.1", "HTTP Response Splitting"),
    ("GET /blog/wp-includes/js%27/shortcode.min.js?ver=4.9.5 HTTP/1.1", "SQL Injection (mô hình bỏ sót)"),
    ("GET /blog%7c%7ccat+%2fetc%2fpasswd/index.php/search/context HTTP/1.1",
     "Normal, dù chứa payload cat /etc/passwd (nhãn của bộ dữ liệu, xem mục 4.4.4)"),
]


def nap_mo_hinh(duong_dan):
    """Dựng lại mạng bằng models.build_conv_ae từ cấu hình lưu trong checkpoint."""
    ck = torch.load(duong_dan, map_location="cpu", weights_only=False)
    cfg, pp = ck["config"], ck["preprocess"]
    assert cfg["score_gate_weight"] is None and cfg["score_calibration"] is None, \
        "checkpoint dùng cách chấm điểm khác cấu hình chính"
    model = _models.build_conv_ae(cfg, cfg["vocab_size"], "cpu")
    model.load_state_dict(ck["model_state_dict"])
    return model.eval(), pp["vocab"], pp["max_len"], ck


def doc_nguong(duong_dan, split_seed):
    with open(duong_dan, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Model"] == "MSLG-CAE" and r["Tập"] == "Validation" and int(r["Split Seed"]) == split_seed:
                return float(r["T*"])
    raise SystemExit(f"Không thấy T* của MSLG-CAE, split seed {split_seed} trong {duong_dan}")


def chuan_hoa(dong):
    """Như clean_text trong data.prep_web; thêm GET ... HTTP/1.1 nếu người dùng chỉ gõ đường dẫn."""
    t = unicodedata.normalize("NFKC", dong)
    t = re.sub(r"[\x00-\x1f\x7f]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    # SR-BH có cả phương thức WebDAV và phương thức lạ (copy, lock, track...): coi từ đầu toàn chữ cái, theo sau là
    # khoảng trắng, là phương thức; còn lại (vd. bắt đầu bằng "/") là đường dẫn trần
    if not re.match(r"[a-z]+ ", t):
        t = "get " + t
    if not re.search(r" http/\d(\.\d)?$", t):
        t = t + " http/1.1"
    return t


@torch.no_grad()
def cham(model, vocab, max_len, chuoi):
    ids = torch.tensor([_data.encode_char_level(chuoi, vocab, max_len)])
    logits = model(ids)
    diem = float(_scoring.ce_scores(model, logits, ids)[0])
    loi = _losses.char_ce_tokens(logits / model.score_temperature, ids)[0][: min(len(chuoi), max_len)].tolist()
    return diem, loi


def to_mau(chuoi, loi, co_mau):
    """Tô nền từng ký tự theo lỗi tái tạo: xám < 0,5 ≤ vàng < 2 ≤ đỏ (đơn vị: CE ở nhiệt độ chấm điểm)."""
    if not co_mau:
        return chuoi
    ra = []
    for c, e in zip(chuoi, loi):
        ma = "41;97" if e >= 2 else ("43;30" if e >= 0.5 else None)
        ra.append(f"\033[{ma}m{c}\033[0m" if ma else c)
    return "".join(ra) + chuoi[len(loi):]


def in_ket_qua(model, vocab, max_len, nguong, dong, co_mau, top, nhan_goc=None):
    chuoi = chuan_hoa(dong)
    diem, loi = cham(model, vocab, max_len, chuoi)
    bat_thuong = diem >= nguong
    nhan = "BẤT THƯỜNG" if bat_thuong else "bình thường"
    if co_mau:
        nhan = f"\033[1;{'31' if bat_thuong else '32'}m{nhan}\033[0m"
    print(f"\nRequest  : {to_mau(chuoi, loi, co_mau)}")
    if len(chuoi) > max_len:
        print(f"           (dài {len(chuoi)} ký tự, mô hình chỉ đọc {max_len} ký tự đầu)")
    la = sorted({c for c in chuoi[:max_len] if c not in vocab})
    if la:
        print(f"           ký tự ngoài từ điển (thành <UNK>): {' '.join(repr(c) for c in la)}")
    print(f"Điểm     : {diem:.6f}   ngưỡng T* = {nguong:.6f}   ({diem / nguong:.2f} lần ngưỡng)")
    print(f"Kết luận : {nhan}")
    if nhan_goc:
        print(f"Nhãn gốc : {nhan_goc}")
    if top:
        vt = sorted(range(len(loi)), key=lambda i: -loi[i])[:top]
        print("Ký tự lỗi tái tạo cao nhất: " + ", ".join(f"{chuoi[i]!r}@{i} ({loi[i]:.2f})" for i in sorted(vt)))
    return diem, bat_thuong


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chấm điểm bất thường cho request HTTP bằng MSLG-CAE.")
    ap.add_argument("request", nargs="?", help='ví dụ: "GET /index.php?id=1 HTTP/1.1"; bỏ trống để vào chế độ hỏi đáp')
    ap.add_argument("--tep", help="file văn bản, mỗi dòng một request")
    ap.add_argument("--mau", action="store_true", help="chạy các ví dụ có sẵn")
    ap.add_argument("--checkpoint", default=str(CKPT))
    ap.add_argument("--ket_qua", default=str(KET_QUA), help="five_seed_results.csv để lấy T*")
    ap.add_argument("--nguong", type=float, help="tự đặt ngưỡng thay cho T* trong file kết quả")
    ap.add_argument("--top", type=int, default=8, help="số ký tự có lỗi cao nhất được liệt kê (0 để tắt)")
    ap.add_argument("--khong_mau", action="store_true", help="tắt tô màu (khi terminal không hỗ trợ mã ANSI)")
    args = ap.parse_args()

    for p, ten in ((args.checkpoint, "checkpoint"), (args.ket_qua if args.nguong is None else None, "file kết quả")):
        if p and not os.path.exists(p):
            raise SystemExit(f"Không thấy {ten}: {p}\nChạy từ repo có thư mục models/ và docs/logs/week11/, đặt IDS_ROOT, "
                             f"hoặc dùng --checkpoint / --nguong.")
    if os.name == "nt":
        os.system("")  # bật mã màu ANSI trên cửa sổ console Windows
    model, vocab, max_len, ck = nap_mo_hinh(args.checkpoint)
    nguong = args.nguong if args.nguong is not None else doc_nguong(args.ket_qua, int(ck["split_seed"]))
    co_mau = not args.khong_mau and sys.stdout.isatty()
    print(f"Mô hình: {ck['variant']} | split seed {ck['split_seed']} | epoch {ck['epoch']} | từ điển {len(vocab)} ký tự | "
          f"độ dài {max_len} | T* = {nguong:.6f} ({'tự đặt' if args.nguong is not None else 'chọn trên Validation'})")

    if args.request:
        dong = [(args.request, None)]
    elif args.tep:
        with open(args.tep, encoding="utf-8") as f:
            dong = [(d.rstrip("\n"), None) for d in f if d.strip()]
    elif args.mau:
        dong = MAU
    else:
        dong = None
    if dong is not None:
        for d, nhan_goc in dong:
            in_ket_qua(model, vocab, max_len, nguong, d, co_mau, args.top, nhan_goc)
        return
    print('Gõ một request (vd: GET /index.php?id=1 HTTP/1.1) rồi Enter; Enter trống để thoát.')
    while True:
        try:
            d = input("\n> ").strip()
        except EOFError:
            break
        if not d:
            break
        in_ket_qua(model, vocab, max_len, nguong, d, co_mau, args.top)


if __name__ == "__main__":
    main()
