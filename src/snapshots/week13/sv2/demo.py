"""Chấm nhanh một request HTTP bằng MSLG-CAE đã huấn luyện — SV2, Tuần 13 (kế hoạch dòng Tuần 14). BẢN NHÁP, nhánh test.

Nạp checkpoint MSLG-CAE (cấu hình C3: cổng nhân + L_con + L_sparse, trần 30 epoch), chấm điểm bất thường cho request
nhập trên Terminal và so với ngưỡng T* đã chọn trên Validation (F1 lớn nhất với FPR <= 10%). Tô màu từng ký tự theo
lỗi tái tạo (cross-entropy) để thấy phần nào của request làm điểm cao.

Mặc định dùng split 1 (seed 986923) của lượt chính thức:
  - checkpoint: models/week11/.../ablation/ab_C3_L_con_split_986923_seed_986923.pth. Điểm thô của MSLG-CAE trong bảng
    RQ1 (lượt GK_02) trùng tuyệt đối điểm thô của checkpoint này (log tuần 12, mục 2.2), nên đây đúng là mô hình chính.
  - ngưỡng: cột T* dòng Validation của MSLG-CAE, split 1, trong results_w11_GK_02/five_seed_results.csv.
Mạng và cách chấm điểm chép nguyên văn từ src/notebook.ipynb (cell 34: LatentFeatureGate, MS1DCNNAE; cell 44:
char_ce_tokens; cell 68: ce_scores). Tiền xử lý giống prep_web: NFKC, ký tự điều khiển thành khoảng trắng, gộp khoảng
trắng, chữ thường, nối "phương thức đích phiên bản".

Cách chạy (từ thư mục gốc repo, nhánh main có models/ và docs/logs/week11/):
    python src/snapshots/week13/sv2/demo.py "GET /blog/index.php?id=1' or 1=1-- HTTP/1.1"
    python src/snapshots/week13/sv2/demo.py /wp-login.php          # chỉ đường dẫn: tự thêm GET ... HTTP/1.1
    python src/snapshots/week13/sv2/demo.py                         # chế độ hỏi đáp, gõ từng request, Enter trống để thoát
    python src/snapshots/week13/sv2/demo.py --tep requests.txt      # mỗi dòng một request
    python src/snapshots/week13/sv2/demo.py --mau                   # chạy vài ví dụ có sẵn
"""

import argparse
import os
import re
import sys
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("IDS_ROOT") or os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CKPT = os.path.join(ROOT, "models", "week11", "sv1_w11_01", "SHARED_SPLITS_20261019_130436_557577", "ablation",
                    "ab_C3_L_con_split_986923_seed_986923.pth")
KET_QUA = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_02", "five_seed_results.csv")
# Ví dụ lấy từ tập Test của split 1 (đúng nhãn trong SR-BH 2020), gồm cả trường hợp mô hình đoán sai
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


# =====================================================================================================================
# Chép nguyên văn từ src/notebook.ipynb (cell 34, 44, 68)
# =====================================================================================================================
class LatentFeatureGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Linear(channels, channels)

    def forward(self, z):
        g = torch.sigmoid(self.gate(z.mean(dim=2)))
        return z * g.unsqueeze(2), g


class MS1DCNNAE(nn.Module):
    def __init__(self, vocab_size, embedding_dim=32, branch_channels=(256, 256, 256), channels=(768, 69), kernels=(3, 5, 7), pad_index=0, use_gate=False):
        super().__init__()
        self.vocab_size, self.kernels, self.branch_channels = vocab_size, tuple(kernels), tuple(branch_channels)
        self.use_gate = use_gate
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv1d(embedding_dim, width, kernel, 2, kernel // 2), nn.ReLU()) for kernel, width in zip(kernels, branch_channels)])
        self.encoder = nn.Sequential(nn.Conv1d(sum(branch_channels), channels[1], 4, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose1d(channels[1], channels[0], 4, 2, 1), nn.ReLU(), nn.ConvTranspose1d(channels[0], vocab_size, 4, 2, 1))
        self.gate_module = LatentFeatureGate(channels[1]) if use_gate else None
        self.last_gate_values = None

    def encode(self, input_ids):
        embedded = self.embedding(input_ids).transpose(1, 2)
        latent = self.encoder(torch.cat([branch(embedded) for branch in self.branches], dim=1))
        if self.use_gate:
            latent, g = self.gate_module(latent)
            self.last_gate_values = g.detach()
        else:
            g, self.last_gate_values = torch.ones(latent.shape[:2], device=latent.device), None
        return latent, g

    def forward(self, input_ids, return_latent=False):
        latent, g = self.encode(input_ids)
        reconstruction = self.decoder(latent)
        return (reconstruction, latent, g) if return_latent else reconstruction


def char_ce_tokens(logits, target, smooth=0.0):
    target = target.argmax(1) if target.ndim == 3 else target
    batch, vocab, length = logits.shape
    flat_logits = logits.transpose(1, 2).reshape(-1, vocab)
    flat_target = target.reshape(-1)
    return F.cross_entropy(
        flat_logits, flat_target, ignore_index=0, reduction="none",
        label_smoothing=float(smooth)
    ).view(batch, length)


def ce_scores(model, logits, ids):
    errors = char_ce_tokens(
        logits / getattr(model, "score_temperature", 1.0), ids
    ).masked_fill(ids.eq(model.pad_index), 0)
    lengths = ids.ne(model.pad_index).sum(1).clamp_min(1)
    fraction = getattr(model, "score_top_fraction", 1.0) or 1.0
    counts = (lengths * fraction).ceil().long().clamp_min(1)
    power = getattr(model, "score_error_power", 1.0)
    ordered = errors.sort(1, descending=True).values
    scores = (
        ordered.pow(power).cumsum(1)
        .gather(1, (counts - 1)[:, None]).squeeze(1) / counts
    ).pow(1 / power)
    return scores * (lengths / ids.shape[1]).pow(
        getattr(model, "score_length_power", 0.0)
    )
# =============================================== hết phần chép nguyên văn ==========================================


def nap_mo_hinh(duong_dan):
    """Dựng lại mạng như make_w6 của notebook từ cấu hình lưu trong checkpoint."""
    ck = torch.load(duong_dan, map_location="cpu", weights_only=False)
    cfg, pp = ck["config"], ck["preprocess"]
    model = MS1DCNNAE(cfg["vocab_size"], 32, cfg.get("branch_channels", (256, 256, 256)), (768, 69),
                      cfg.get("kernels", (3, 9, 17)), use_gate=cfg["gate"] != "none")
    model.load_state_dict(ck["model_state_dict"])
    model.pad_index = 0
    model.score_top_fraction, model.score_temperature = cfg["score_fraction"], cfg["score_temperature"]
    model.score_error_power, model.score_length_power = cfg["score_error_power"], cfg["score_length_power"]
    assert cfg["score_gate_weight"] is None and cfg["score_calibration"] is None, "checkpoint dùng cách chấm điểm khác C3"
    return model.eval(), pp["vocab"], pp["max_len"], ck


def doc_nguong(duong_dan, split_seed):
    import csv
    with open(duong_dan, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Model"] == "MSLG-CAE" and r["Tập"] == "Validation" and int(r["Split Seed"]) == split_seed:
                return float(r["T*"])
    raise SystemExit(f"Không thấy T* của MSLG-CAE, split seed {split_seed} trong {duong_dan}")


def chuan_hoa(dong):
    """Như clean_text trong prep_web của notebook; thêm GET ... HTTP/1.1 nếu người dùng chỉ gõ đường dẫn."""
    t = unicodedata.normalize("NFKC", dong)
    t = re.sub(r"[\x00-\x1f\x7f]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    # SR-BH có cả phương thức WebDAV và lạ (copy, lock, track...): coi từ đầu toàn chữ cái, theo sau là khoảng trắng,
    # là phương thức; còn lại (vd. bắt đầu bằng "/") là đường dẫn trần
    if not re.match(r"[a-z]+ ", t):
        t = "get " + t
    if not re.search(r" http/\d(\.\d)?$", t):
        t = t + " http/1.1"
    return t


def ma_hoa(t, vocab, max_len):
    ids = [vocab.get(c, 1) for c in t[:max_len]]
    return ids + [0] * (max_len - len(ids))


@torch.no_grad()
def cham(model, vocab, max_len, chuoi):
    ids = torch.tensor([ma_hoa(chuoi, vocab, max_len)])
    logits = model(ids)
    diem = float(ce_scores(model, logits, ids)[0])
    loi = char_ce_tokens(logits / model.score_temperature, ids)[0][: min(len(chuoi), max_len)].tolist()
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


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chấm điểm bất thường cho request HTTP bằng MSLG-CAE.")
    ap.add_argument("request", nargs="?", help='ví dụ: "GET /index.php?id=1 HTTP/1.1"; bỏ trống để vào chế độ hỏi đáp')
    ap.add_argument("--tep", help="file văn bản, mỗi dòng một request")
    ap.add_argument("--mau", action="store_true", help="chạy các ví dụ có sẵn")
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--ket_qua", default=KET_QUA, help="five_seed_results.csv để lấy T*")
    ap.add_argument("--nguong", type=float, help="tự đặt ngưỡng thay cho T* trong file kết quả")
    ap.add_argument("--top", type=int, default=8, help="số ký tự có lỗi cao nhất được liệt kê (0 để tắt)")
    ap.add_argument("--khong_mau", action="store_true", help="tắt tô màu (khi terminal không hỗ trợ mã ANSI)")
    args = ap.parse_args()

    for p, ten in ((args.checkpoint, "checkpoint"), (args.ket_qua if args.nguong is None else None, "file kết quả")):
        if p and not os.path.exists(p):
            raise SystemExit(f"Không thấy {ten}: {p}\nChạy từ thư mục gốc repo ở nhánh main, đặt IDS_ROOT, hoặc dùng "
                             f"--checkpoint / --nguong.")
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
        dong = [(d.rstrip("\n"), None) for d in open(args.tep, encoding="utf-8") if d.strip()]
    elif args.mau:
        dong = MAU
    else:
        dong = None
    if dong is not None:
        for d, nhan_goc in dong:
            in_ket_qua(model, vocab, max_len, nguong, d, co_mau, args.top, nhan_goc)
    else:
        print('Gõ một request (vd: GET /index.php?id=1 HTTP/1.1) rồi Enter; Enter trống để thoát.')
        while True:
            try:
                d = input("\n> ").strip()
            except EOFError:
                break
            if not d:
                break
            in_ket_qua(model, vocab, max_len, nguong, d, co_mau, args.top)
