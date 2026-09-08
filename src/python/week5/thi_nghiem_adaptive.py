"""Thí nghiệm so sánh Adaptive vs Fixed cho lambda_con — Tuần 5 (SV2).

Sinh ra 2 file JSON trong `ket_qua/`, dùng làm dữ liệu cho `ve_bieu_do.py`:

    lich_su_lambda.json   Quỹ đạo từng bước (G_rec, G_con, λ̂, λ_con, g_mean) của
                          chế độ fixed và adaptive, 24 bước đầu -> Hình 3 và Hình 4.
    ss_adaptive.json      Kết quả cuối của 3 cấu hình × nhiều seed -> Hình 5.

Cách chạy:

    python src/python/week5/thi_nghiem_adaptive.py            # chạy cả hai phần
    python src/python/week5/thi_nghiem_adaptive.py quy_dao    # chỉ phần quỹ đạo (~2 phút)
    python src/python/week5/thi_nghiem_adaptive.py so_sanh    # chỉ phần so sánh (~80 phút CPU)

Muốn chạy trên GPU thì không cần sửa gì — script tự nhận `cuda` nếu có. Lưu ý con số sẽ
KHÔNG trùng khít bản CPU (torch.rand cho dãy khác nhau giữa 2 thiết bị, thêm TF32 trên
GPU Ampere trở lên), nhưng xu hướng phải giữ nguyên.

Quy mô mặc định là bản RÚT GỌN để chạy được trên CPU (15.000 mẫu, 3 epoch, 2 seed).
Khi chạy chính thức ở Tuần 11 thì tăng TRAIN_N / EPOCHS / SEEDS lên.
"""

import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week3"))
sys.path.insert(0, HERE)

from dataloader import create_dataloaders
from composite_loss import AdaptiveLambdaCon, GateActivationMonitor, augment_char_ids, composite_loss, shared_encoder_parameters
from mo_hinh_tham_chieu import MS1DCNNAE, CharCrossEntropy, cham_diem

# ----- Siêu tham số thí nghiệm (giữ khớp với cấu hình MSLG-CAE của SV1) -----
TRAIN_N, VAL_N, EPOCHS, BATCH = 15_000, 15_000, 3, 128
SEEDS = (523, 42)
LAMBDA_CON_FIXED, LAMBDA_SPARSE = 0.1, 1e-5
LR, DENOISING, TOP_FRACTION, TEMPERATURE = 5e-4, 0.05, 0.05, 2.0
N_BUOC_QUY_DAO = 24

CAU_HINH = {
    "fixed": {"mode": "fixed"},
    "adaptive": {"mode": "adaptive", "lambda_max": 1e3},        # tỉ số GradNorm thô, không chặn
    "adaptive_clamp1": {"mode": "adaptive", "lambda_max": 1.0},  # có chặn biên
}
KET_QUA = os.path.join(HERE, "ket_qua")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tai_du_lieu(batch_size=BATCH):
    return create_dataloaders(os.path.join(ROOT, "datasets", "processed", "char_level_dataset.npz"),
                              os.path.join(ROOT, "datasets", "processed", "char_to_index.json"),
                              batch_size=batch_size, seed=254)


def tao_mo_hinh(vocab_size):
    model = MS1DCNNAE(vocab_size, use_gate=True).to(DEV)
    model.reconstruction_loss = CharCrossEntropy()
    model.denoising_probability = DENOISING
    model.score_top_fraction, model.score_temperature = TOP_FRACTION, TEMPERATURE
    return model


def mot_buoc(model, input_ids, optimizer, mode, controller, shared):
    """Một bước huấn luyện; trả về dict loss (giống train_composite_epoch nhưng tách ra để ghi log)."""
    input_ids_prime = augment_char_ids(input_ids, probability=DENOISING)
    train_ids = augment_char_ids(input_ids, probability=model.denoising_probability)
    optimizer.zero_grad()
    reconstruction, z_tilde, g = model(train_ids, return_latent=True)
    z_tilde_prime, _ = model.encode(input_ids_prime)
    losses = composite_loss(reconstruction, input_ids, z_tilde, z_tilde_prime, g,
                            LAMBDA_CON_FIXED, LAMBDA_SPARSE, model.reconstruction_loss,
                            mode=mode, controller=controller, shared_parameters=shared)
    losses["L_total"].backward()
    optimizer.step()
    return losses, g


# =====================================================================
def chay_quy_dao():
    """Ghi lại diễn biến từng bước của fixed và adaptive -> lich_su_lambda.json"""
    train_loader, _, _, info = tai_du_lieu(batch_size=64)
    ket_qua = {}
    for mode in ("fixed", "adaptive"):
        torch.manual_seed(523); np.random.seed(523)
        model = tao_mo_hinh(info["vocab_size"])
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        controller = AdaptiveLambdaCon(beta=0.9, lambda_init=1.0) if mode == "adaptive" else None
        shared = shared_encoder_parameters(model) if mode == "adaptive" else None
        lich_su = []
        for buoc, (input_ids, _) in enumerate(train_loader):
            if buoc >= N_BUOC_QUY_DAO:
                break
            losses, g = mot_buoc(model, input_ids.to(DEV), optimizer, mode, controller, shared)
            lich_su.append({"step": buoc + 1, "L_rec": losses["L_rec"].item(), "L_con": losses["L_con"].item(),
                            "lambda_con": losses["lambda_con"], "lambda_hat": losses.get("lambda_hat", float("nan")),
                            "G_rec": losses.get("G_rec", float("nan")), "G_con": losses.get("G_con", float("nan")),
                            "g_mean": g.mean().item()})
        ket_qua[mode] = lich_su
        print(f"[{mode}] {len(lich_su)} bước | L_rec cuối = {lich_su[-1]['L_rec']:.5f} | "
              f"λ cuối = {lich_su[-1]['lambda_con']:.4f} | g cuối = {lich_su[-1]['g_mean']:.4f}", flush=True)
    os.makedirs(KET_QUA, exist_ok=True)
    json.dump(ket_qua, open(os.path.join(KET_QUA, "lich_su_lambda.json"), "w"), indent=1)
    print("→ ket_qua/lich_su_lambda.json")


# =====================================================================
def nguong_toi_da_F1(labels, scores):
    """T* tối đa F1 trên Validation — đúng cách chọn ngưỡng của SV1."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    mau = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], mau, out=np.zeros_like(mau), where=mau > 0)
    return float(thresholds[int(np.argmax(f1))])


def chay_so_sanh():
    """So sánh 3 cấu hình × các seed -> ss_adaptive.json"""
    train_loader, validation_loader, _, info = tai_du_lieu()
    rng = np.random.default_rng(0)
    train_sub = Subset(train_loader.dataset, rng.choice(len(train_loader.dataset), TRAIN_N, replace=False).tolist())
    val_sub = Subset(validation_loader.dataset, rng.choice(len(validation_loader.dataset), VAL_N, replace=False).tolist())
    ket_qua = []
    for ten, cfg in CAU_HINH.items():
        for seed in SEEDS:
            bat_dau = time.perf_counter()
            torch.manual_seed(seed); np.random.seed(seed)
            loader = DataLoader(train_sub, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
            vloader = DataLoader(val_sub, batch_size=256, shuffle=False)
            model = tao_mo_hinh(info["vocab_size"])
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            controller = AdaptiveLambdaCon(beta=0.9, lambda_init=1.0, lambda_max=cfg.get("lambda_max", 1e3)) if cfg["mode"] == "adaptive" else None
            shared = shared_encoder_parameters(model) if cfg["mode"] == "adaptive" else None
            monitor = GateActivationMonitor(nguong_mo=0.95, kien_nhan=2)
            cuoi = {}
            for epoch in range(1, EPOCHS + 1):
                model.train()
                tong = {k: 0.0 for k in ("L_rec", "L_con", "L_sparse", "g_mean")}
                n = 0
                for input_ids, _ in loader:
                    input_ids = input_ids.to(DEV)
                    losses, g = mot_buoc(model, input_ids, optimizer, cfg["mode"], controller, shared)
                    for k in ("L_rec", "L_con", "L_sparse"):
                        tong[k] += losses[k].item() * len(input_ids)
                    tong["g_mean"] += g.mean().item() * len(input_ids)
                    n += len(input_ids)
                cuoi = {k: v / n for k, v in tong.items()}
                cuoi["lambda_con"] = controller.lambda_value if controller else LAMBDA_CON_FIXED
                canh_bao = monitor.update(cuoi["g_mean"], LAMBDA_SPARSE)["canh_bao"]
                print(f"  [{ten} seed={seed}] ep{epoch} L_rec={cuoi['L_rec']:.5f} L_con={cuoi['L_con']:.6f} "
                      f"λ={cuoi['lambda_con']:.4f} g={cuoi['g_mean']:.4f} cảnh_báo={canh_bao}", flush=True)
            scores, labels = cham_diem(model, vloader, DEV)
            T = nguong_toi_da_F1(labels, scores)
            pred = (scores >= T).astype(int)
            dong = {"cau_hinh": ten, "seed": seed, "AUROC": roc_auc_score(labels, scores),
                    "AUPRC": average_precision_score(labels, scores), "F1": f1_score(labels, pred),
                    "F2": fbeta_score(labels, pred, beta=2), "P": precision_score(labels, pred),
                    "R": recall_score(labels, pred),
                    "FPR": float(((pred == 1) & (labels == 0)).sum() / (labels == 0).sum()),
                    "lambda_cuoi": cuoi["lambda_con"], "L_rec_cuoi": cuoi["L_rec"],
                    "L_con_cuoi": cuoi["L_con"], "g_cuoi": cuoi["g_mean"],
                    "giay": time.perf_counter() - bat_dau}
            ket_qua.append(dong)
            print(f"  → AUROC={dong['AUROC']:.4f} AUPRC={dong['AUPRC']:.4f} F1={dong['F1']:.4f} "
                  f"FPR={dong['FPR']:.4f} ({dong['giay']:.0f}s)\n", flush=True)
    os.makedirs(KET_QUA, exist_ok=True)
    json.dump(ket_qua, open(os.path.join(KET_QUA, "ss_adaptive.json"), "w"), indent=1)
    print("\nTỔNG KẾT")
    for ten in CAU_HINH:
        rs = [r for r in ket_qua if r["cau_hinh"] == ten]
        f = lambda k: f"{np.mean([r[k] for r in rs]):.5f}±{np.std([r[k] for r in rs], ddof=1):.5f}"
        print(f"  {ten:<18} AUROC={f('AUROC')}  AUPRC={f('AUPRC')}  λ={np.mean([r['lambda_cuoi'] for r in rs]):.2f}")
    print("→ ket_qua/ss_adaptive.json")


if __name__ == "__main__":
    phan = sys.argv[1] if len(sys.argv) > 1 else "tat_ca"
    print(f"Thiết bị: {DEV} | torch {torch.__version__}\n")
    if phan in ("tat_ca", "quy_dao"):
        chay_quy_dao()
    if phan in ("tat_ca", "so_sanh"):
        chay_so_sanh()
