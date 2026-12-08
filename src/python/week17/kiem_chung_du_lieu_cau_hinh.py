"""Nhóm kiểm chứng dữ liệu (Bảng 4.1, 4.2) và cấu hình (Chương 3, Bảng 3.2, 4.3, 4.15) — dùng chung hàm ghi của
kiem_chung_bao_cao.py. Được nạp từ đó qua NHOM["dulieu"], NHOM["cauhinh"]."""
import csv
import json
import re
import sys
import unicodedata

import numpy as np

import kiem_chung_bao_cao as K

CSV = K.ROOT / "datasets" / "SR-BH 2020" / "data_capec_multilabel.csv"
REQ = ["request_http_method", "request_http_request", "request_http_protocol"]
_CTRL = re.compile(r"[\x00-\x1f\x7f]+")
_WS = re.compile(r"\s+")


def chuan_hoa(t):
    return _WS.sub(" ", _CTRL.sub(" ", unicodedata.normalize("NFKC", t))).strip().lower()


def lam_sach_doc_lap():
    """Đếm lại bước làm sạch bằng csv + unicodedata (không dùng prep_web)."""
    with open(CSV, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        lab = [c for c in rd.fieldnames if re.match(r"^\d+ - ", c)]
        n_raw = n_null = n_dup = 0
        seen = {}
        for row in rd:
            n_raw += 1
            if any(row[c] in ("", None) for c in REQ):
                n_null += 1
                continue
            key = (" ".join(chuan_hoa(row[c]) for c in REQ), tuple(row[c] for c in lab))
            if key in seen:
                n_dup += 1
                continue
            seen[key] = 1
    by_req = {}
    for req, labs in seen:
        by_req.setdefault(req, []).append(labs)
    conflict = sum(len(v) for v in by_req.values() if len(v) > 1)
    kept = {req: v[0] for req, v in by_req.items() if len(v) == 1}
    return dict(n_raw=n_raw, n_null=n_null, n_dup=n_dup, conflict=conflict, kept=kept, lab=lab)


def nhom_dulieu():
    r = lam_sach_doc_lap()
    i_norm = r["lab"].index("000 - Normal")
    n_norm = sum(1 for v in r["kept"].values() if float(v[i_norm]) == 1)
    n = len(r["kept"])
    B = {row[0]: K.so(row[1])[0] for row in K.BANG["Bảng 4.1"][1:]}
    nguon = "đếm lại độc lập từ data_capec_multilabel.csv (csv + unicodedata, không dùng prep_web)"
    for mo, bc, tl in [("Dữ liệu ban đầu", "Dữ liệu ban đầu", r["n_raw"]),
                       ("Thiếu trường", "Thiếu trường đầu vào, bị loại", r["n_null"]),
                       ("Trùng nội dung và nhãn", "Trùng nội dung và nhãn, bị loại", r["n_dup"]),
                       ("Nhóm nhãn xung đột", "Thuộc nhóm nhãn xung đột, bị loại", r["conflict"]),
                       ("Còn lại", "Còn lại sau làm sạch", n),
                       ("Mẫu thường", "Mẫu thường trong dữ liệu đã làm sạch", n_norm),
                       ("Mẫu tấn công", "Mẫu tấn công trong dữ liệu đã làm sạch", n - n_norm)]:
        K.ghi("Bảng 4.1", mo, B[bc], tl, nguon)
    K.ghi("Mục 4.1.1", "Tỷ lệ tấn công (%)", 75.68, 100 * (n - n_norm) / n, "đếm lại", dung_sai=0.005)
    for k, row in enumerate(K.BANG["Bảng 4.2"][1:], 1):
        pp = json.loads((K.GK02 / f"preprocess_split{k}.json").read_text(encoding="utf-8"))
        z = np.load(K.GK02 / f"raw_scores_split{k}_MSLG-CAE.npz")
        v = [K.so(c)[0] for c in row]
        K.ghi("Bảng 4.2", f"Seed {row[0]}: train mẫu thường", v[1], pp["n_train_benign"], f"GK_02 preprocess_split{k}.json")
        K.ghi("Bảng 4.2", f"Seed {row[0]}: xác thực", v[2], len(z["y_val"]), "GK_02 raw_scores npz")
        K.ghi("Bảng 4.2", f"Seed {row[0]}: kiểm thử", v[3], len(z["y_test"]), "GK_02 raw_scores npz")
        K.ghi("Bảng 4.2", f"Seed {row[0]}: bộ ký tự", v[4], pp["vocab_size"], "preprocess json")
        K.ghi("Mục 4.1.2", f"Seed {row[0]}: mẫu thường val + test = 2 × 12.764", 2 * 12764,
              int((z["y_val"] == 0).sum() + (z["y_test"] == 0).sum()), "raw_scores npz")
        K.ghi("Mục 3.2.2", f"Seed {row[0]}: độ dài 216", 216, pp["max_len"], "preprocess json")


def nhom_cauhinh():
    import torch
    sys.path.insert(0, str(K.ROOT / "src"))
    from python.models import build_conv_ae
    rc_all = json.loads((K.GK02 / "run_config.json").read_text(encoding="utf-8"))
    rc = rc_all["models"]
    ck = torch.load(K.ROOT / "models/week11/sv1_w11_01/SHARED_SPLITS_20261019_130436_557577/ablation/"
                    "ab_C3_L_con_split_986923_seed_986923.pth", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    V = cfg["vocab_size"]
    m = build_conv_ae(cfg, V, "cpu")
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    x = torch.randint(2, V, (2, 216))
    with torch.no_grad():
        e = m.embedding(x).transpose(1, 2)
        br = torch.cat([b(e) for b in m.branches], 1)
        z = m.encoder(br)
        out = m(x)
    nguon = "dựng lại từ checkpoint ab_C3_L_con seed 986923 (week11) và chạy thử"
    K.ghi("Mục 3.3.1", "Sau 3 nhánh: số kênh", 768, br.shape[1], nguon)
    K.ghi("Mục 3.3.1", "Sau 3 nhánh: độ dài", 108, br.shape[2], nguon)
    K.ghi("Mục 3.3.1", "Z: số kênh", 69, z.shape[1], nguon)
    K.ghi("Mục 3.3.1", "Z: độ dài", 54, z.shape[2], nguon)
    K.ghi("Mục 3.3.3", "Đầu ra: độ dài", 216, out.shape[2], nguon)
    K.ghi("Mục 3.3.1", "Nhân 3 nhánh = 3/9/17 (ghép số 3917)", 3917,
          int("".join(str(b[0].kernel_size[0]) for b in m.branches)), nguon)
    K.ghi("Mục 3.3.1", "Kênh mỗi nhánh", 256, m.branches[0][0].out_channels, nguon)
    K.ghi("Mục 3.3.1", "Chiều embedding", 32, m.embedding.embedding_dim, nguon)
    K.ghi("Mục 3.3.2", "Số tham số cổng", 4830, sum(p.numel() for p in m.gate_module.parameters()), nguon)
    K.ghi("Bảng 4.15", f"Tham số MSLG-CAE lần chia 1 (V = {V}) = cột 'Số tham số' GK_02", 838714,
          sum(p.numel() for p in m.parameters()), nguon + " so với five_seed_results.csv")
    C = rc["MSLG-CAE"]
    for mo, bc, tl in [("lr MSLG", 0.0005, C["learning_rate"]), ("λ_con", 0.1, C["lambda_con"]),
                       ("λ_sparse", 1e-5, C["lambda_sparse"]), ("nhiễu", 0.05, C["denoising"]),
                       ("vòng tối đa", 30, C["max_epochs"]), ("vòng chờ", 10, C["patience"]),
                       ("f", 0.10, C["score_fraction"]), ("τ", 2.0, C["score_temperature"]), ("p", 1.25, C["score_error_power"]),
                       ("q", 0.50, C["score_length_power"]), ("thích nghi tắt (0)", 0, int(C["adaptive"])),
                       ("lr CNN-AE", 0.001, rc["CNN-AE"]["learning_rate"]), ("CNN-AE nhân", 17, rc["CNN-AE"]["kernel"]),
                       ("CNN-AE kênh", 576, rc["CNN-AE"]["width"]), ("CNN f", 1.0, rc["CNN-AE"]["score_fraction"]),
                       ("CNN τ", 1.7, rc["CNN-AE"]["score_temperature"]), ("CNN p", 1.0, rc["CNN-AE"]["score_error_power"]),
                       ("CNN q", -0.8, rc["CNN-AE"]["score_length_power"]), ("lr LSTM", 0.003, rc["LSTM-AE"]["learning_rate"]),
                       ("LSTM f", 0.2, rc["LSTM-AE"]["score_fraction"]), ("LSTM τ", 1.0, rc["LSTM-AE"]["score_temperature"]),
                       ("LSTM p", 1.0, rc["LSTM-AE"]["score_error_power"]), ("LSTM q", 0.3, rc["LSTM-AE"]["score_length_power"]),
                       ("FPR tối đa", 0.1, rc_all["max_fpr"]), ("β", 1.0, rc_all["beta"]), ("tỷ lệ train", 0.7, rc_all["ratios"][0])]:
        K.ghi("Chương 3, Bảng 3.2, 4.3", f"Cấu hình: {mo}", bc, tl, "GK_02/run_config.json", dung_sai=1e-12)
    K.ghi("Mục 3.2.3", "5 seed đúng thứ tự (so khớp 1 = đúng)", 1,
          int(rc_all["seeds"] == [986923, 553058, 217872, 778667, 175094]), "GK_02/run_config.json")
    ml = json.loads((K.GK02 / "ml_config_split1.json").read_text(encoding="utf-8"))
    for mo, bc, tl in [("IF số cây", 800, ml["Isolation Forest"]["params"]["n_estimators"]),
                       ("IF max_features", 0.5, ml["Isolation Forest"]["params"]["max_features"]),
                       ("OCSVM γ", 1.5, ml["One-Class SVM"]["params"]["gamma"]),
                       ("OCSVM ν", 0.005, ml["One-Class SVM"]["params"]["nu"]),
                       ("LOF số lân cận", 1, ml["LOF"]["params"]["n_neighbors"]),
                       ("LOF chế độ novelty (1)", 1, int(ml["LOF"]["params"]["novelty"]))]:
        K.ghi("Mục 3.6.2, 4.1.3", f"Cấu hình: {mo}", bc, tl, "GK_02/ml_config_split1.json", dung_sai=1e-12)
    ft = rc_all["ablation_fine_tune"]
    for mo, bc, tl in [("tinh chỉnh vòng", 12, ft["max_epochs"]), ("tinh chỉnh lr", 1e-4, ft["learning_rate"]),
                       ("tinh chỉnh nhiễu", 0.10, ft["denoising"]), ("làm trơn nhãn", 0.005, ft["label_smoothing"]),
                       ("f mới", 0.06, ft["score_fraction"]), ("τ mới", 1.25, ft["score_temperature"]),
                       ("p mới", 1.25, ft["score_error_power"]), ("q mới", 0.30, ft["score_length_power"]),
                       ("PCA thành phần", 8, ft["latent_components"]), ("trọng số phần dư", 0.30, ft["latent_weight"])]:
        K.ghi("Mục 3.7.1, 4.4.6", f"Cấu hình: {mo}", bc, tl, "GK_02/run_config.json (ablation_fine_tune)", dung_sai=1e-12)
