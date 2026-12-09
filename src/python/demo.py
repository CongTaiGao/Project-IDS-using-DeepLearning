"""Chấm điểm request HTTP bằng MSLG-CAE đã huấn luyện.

Mô hình mặc định là baseline MSLG-CAE của seed 986923: tái tạo chéo entropy, cổng nhân,
latent consistency loss với hệ số 0,1 và sparse gate loss với hệ số 1e-5. Adaptive weighting
được tắt; checkpoint được chọn ở epoch 30. Mô hình nhận chuỗi ký tự dài tối đa 216, dùng từ
điển đã lưu cùng checkpoint.

Điểm bất thường dựa trên lỗi tái tạo chéo entropy ở ký tự. Cách chấm dùng 10% lỗi lớn nhất,
nhiệt độ 2,0, số mũ lỗi 1,25 và hiệu chỉnh theo độ dài với số mũ 0,50. Ngưỡng T* được đọc
từ dòng Validation trong CSV kết quả, khớp với seed của checkpoint; ngưỡng được chọn để tối đa
hóa F1 với beta=1 và FPR không vượt 10%. Nhãn trong các ví dụ chỉ để đối chiếu, không tham gia
vào quyết định của mô hình.

Đầu vào được chuẩn hóa NFKC, ký tự điều khiển được thay bằng khoảng trắng, khoảng trắng được
gộp lại và chữ được chuyển thành chữ thường. Nếu chỉ nhập đường dẫn, chương trình tự thêm GET
và HTTP/1.1. Chuỗi dài hơn 216 ký tự bị cắt; ký tự ngoài từ điển được ánh xạ thành <UNK>. Kết
quả gồm điểm, ngưỡng, kết luận và các vị trí có lỗi tái tạo cao nhất; có thể tắt màu bằng
--khong_mau. Chương trình chỉ suy luận, không huấn luyện lại.

Mặc định dùng checkpoint models/default/mslg_c3_benign_split_986923_seed_986923.pth và ngưỡng
tương ứng trong models/default/five_seed_results.csv. CSV có ngưỡng cho cả năm seed. Khi chọn
seed khác, truyền checkpoint cùng seed bằng --checkpoint.

Ví dụ (chạy từ thư mục gốc repository, sau khi kích hoạt môi trường có PyTorch):
    python src/python/demo.py "GET /index.php?id=1 HTTP/1.1"
    python src/python/demo.py "/wp-login.php"
    python src/python/demo.py --tep requests.txt
    python src/python/demo.py --mau
    python src/python/demo.py  # nhập request liên tục; Enter trống để thoát
    python src/python/demo.py --mau --khong_mau --top 0

Dùng checkpoint của seed khác (CSV mặc định tự tra T* theo seed):
    python src/python/demo.py --mau --checkpoint models/default/mslg_c3_benign_split_175094_seed_175094.pth
"""

import argparse
import csv
import os
import re
import sys
import unicodedata
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("IDS_ROOT") or PKG_DIR.parents[1])
if __package__:
    from . import data as _data
    from . import losses as _losses
    from . import models as _models
    from . import scoring as _scoring
else:
    import data as _data
    import losses as _losses
    import models as _models
    import scoring as _scoring

CKPT = ROOT / "models" / "default" / "mslg_c3_benign_split_986923_seed_986923.pth"
KET_QUA = ROOT / "models" / "default" / "five_seed_results.csv"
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
            raise SystemExit(f"Không thấy {ten}: {p}\nHãy kiểm tra đường dẫn hoặc truyền --checkpoint, --ket_qua / --nguong.")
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
