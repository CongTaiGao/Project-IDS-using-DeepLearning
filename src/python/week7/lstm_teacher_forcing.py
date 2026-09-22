"""LSTM-AE mạnh là nhờ kiến trúc tuần tự, hay nhờ teacher forcing? (SV2, Tuần 7)

Đọc kỹ `class LSTMAE` trong notebook:

    decoder_input = F.pad(embedded[:, :-1], (0, 0, 1, 0))
    decoder_out, _ = self.decoder_lstm(decoder_input, (hidden, cell))

Decoder nhận **embedding của ký tự thật đứng ngay trước** ở mỗi bước (teacher forcing).
Nghĩa là khi tính điểm bất thường, mô hình không thực sự "tái tạo chuỗi từ latent" mà
đang **dự đoán ký tự kế tiếp khi đã biết toàn bộ tiền tố** — gần với mô hình ngôn ngữ
ký tự hơn là autoencoder. Trạng thái ẩn của encoder chỉ là điều kiện khởi tạo.

Điều này quan trọng với đồ án: nếu bỏ teacher forcing mà điểm tụt mạnh thì lợi thế của
LSTM-AE đến từ cơ chế mô hình ngôn ngữ, không phải từ "nén qua nút thắt cổ chai" — và
so sánh với MSLG-CAE (tái tạo thật từ latent) là so hai cơ chế khác nhau.

Thí nghiệm: giữ nguyên mọi thứ, chỉ đổi đầu vào decoder thành vector 0 (decoder chỉ còn
latent của encoder), cùng seed, cùng dữ liệu, cùng hàm chấm điểm với `kiem_chung_lstm.py`.

    python src/python/week7/lstm_teacher_forcing.py 7

Ghi ra: ket_qua/lstm_teacher_forcing.json
"""

import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week3"))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week5"))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week6"))
sys.path.insert(0, HERE)

from dataloader import create_dataloaders
from mo_hinh_tham_chieu import cham_diem
from pilot_check import nguong_toi_da_F1, nguong_toi_da_F2
from doi_chieu_cong_bang import nap_tu_notebook
from kiem_chung_lstm import TRAIN_N, VAL_N, EPOCHS, BATCH, LR, CLIP, TOP_FRACTION, TEMPERATURE
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)

KET_QUA = os.path.join(HERE, "ket_qua")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (7,)


def tao_lop_khong_teacher_forcing(LSTMAE, torch_nn_F):
    class LSTMAE_KhongTF(LSTMAE):
        """Y hệt LSTMAE, chỉ khác: decoder nhận vector 0 thay vì ký tự thật đứng trước."""

        def forward(self, input_ids):
            embedded = self.embedding(input_ids)
            _, (hidden, cell) = self.encoder_lstm(embedded)
            decoder_input = torch.zeros_like(embedded)
            decoder_out, _ = self.decoder_lstm(decoder_input, (hidden, cell))
            return self.output_layer(decoder_out).permute(0, 2, 1)

    return LSTMAE_KhongTF


def chay(lop, ten, seed, train_sub, val_sub, vocab_size, CharCE):
    bat_dau = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(train_sub, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    vloader = DataLoader(val_sub, batch_size=256, shuffle=False)
    model = lop(vocab_size).to(DEV)
    model.reconstruction_loss = CharCE()
    model.score_top_fraction, model.score_temperature = TOP_FRACTION, TEMPERATURE
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tong = n = 0
        for input_ids, _ in loader:
            input_ids = input_ids.to(DEV)
            optimizer.zero_grad(set_to_none=True)
            loss = model.reconstruction_loss(model(input_ids), input_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
            tong += loss.item() * len(input_ids); n += len(input_ids)
        print(f"  [{ten} seed={seed}] ep{epoch}/{EPOCHS} L_rec={tong / n:.5f} "
              f"({time.perf_counter() - bat_dau:.0f}s)", flush=True)
    scores, labels = cham_diem(model, vloader, DEV)
    T1, T2 = nguong_toi_da_F1(labels, scores), nguong_toi_da_F2(labels, scores)
    p1, p2 = (scores >= T1).astype(int), (scores >= T2).astype(int)
    ket = {"cau_hinh": ten, "seed": seed, "L_rec_cuoi": tong / n,
           "so_tham_so": sum(p.numel() for p in model.parameters()),
           "AUROC": roc_auc_score(labels, scores), "AUPRC": average_precision_score(labels, scores),
           "F1": f1_score(labels, p1), "F2": fbeta_score(labels, p1, beta=2),
           "Precision": precision_score(labels, p1), "Recall": recall_score(labels, p1),
           "F2_tai_T_F2": fbeta_score(labels, p2, beta=2),
           "giay": time.perf_counter() - bat_dau}
    print(f"  -> AUROC={ket['AUROC']:.5f} F1={ket['F1']:.4f} F2(T*F2)={ket['F2_tai_T_F2']:.4f}\n",
          flush=True)
    return ket


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SEEDS = tuple(int(a) for a in sys.argv[1:])
    torch.set_num_threads(os.cpu_count() or 4)
    train_loader, validation_loader, _, info = create_dataloaders(
        os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
        os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
        batch_size=BATCH, seed=523)
    rng = np.random.default_rng(0)
    train_sub = Subset(train_loader.dataset,
                       rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset,
                     rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())

    G = nap_tu_notebook("class CharCE", "class LSTMAE")
    lop_khong_tf = tao_lop_khong_teacher_forcing(G["LSTMAE"], None)

    duong_dan = os.path.join(KET_QUA, "lstm_teacher_forcing.json")
    ket_qua = json.load(open(duong_dan, encoding="utf-8")) if os.path.exists(duong_dan) else []
    da_co = {(r["cau_hinh"], r["seed"]) for r in ket_qua}
    for seed in SEEDS:
        if ("LSTM không teacher forcing", seed) in da_co:
            continue
        ket_qua.append(chay(lop_khong_tf, "LSTM không teacher forcing", seed,
                            train_sub, val_sub, info["vocab_size"], G["CharCE"]))
        json.dump(ket_qua, open(duong_dan, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("DONE", flush=True)
