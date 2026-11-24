"""Đọc lịch sử từng bước (traces) trong checkpoint ab_C4_Adaptive của lượt week14 để xem trọng số λ_con thực tế.

Chạy từ thư mục gốc repo:
    python src/python/week16/lambda_thich_nghi.py
Ghi ra: src/python/week16/ket_qua/lambda_thich_nghi.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
THU_MUC = ROOT / "models" / "week14" / "SHARED_SPLITS_20261108_174729_560657" / "ablation"
kq = {"thu_muc": str(THU_MUC.relative_to(ROOT)).replace("\\", "/"), "lan_chia": []}
for f in sorted(THU_MUC.glob("ab_C4_Adaptive_split_*.pth")):
    ck = torch.load(f, map_location="cpu", weights_only=False)
    tr = ck["traces"]
    lam = np.array([t["lambda_con"] for t in tr])
    hat = np.array([t["lambda_hat"] for t in tr])
    ti_so = np.array([t["G_rec"] / t["G_con"] for t in tr])
    cfg = ck["config"]
    dong = {"file": f.name, "split_seed": int(ck["split_seed"]), "so_buoc": len(tr),
            "so_buoc_lambda_bang_tran": int(np.sum(lam == 1.0)), "lambda_min": float(lam.min()),
            "lambda_max": float(lam.max()), "buoc_dau_lambda": float(lam[0]),
            "lambda_hat_trung_vi": float(np.median(hat)), "lambda_hat_min": float(hat.min()),
            "ti_so_Grec_Gcon_trung_vi": float(np.median(ti_so)), "ti_so_Grec_Gcon_min": float(ti_so.min()),
            "so_buoc_ti_so_duoi_1": int(np.sum(ti_so < 1)),
            "cau_hinh_lambda": {k: cfg[k] for k in cfg if "lambda" in k.lower() or "adaptive" in k.lower()}}
    kq["lan_chia"].append(dong)
    print(f"{f.name}: {dong['so_buoc_lambda_bang_tran']}/{dong['so_buoc']} bước λ = 1,0 | λ_hat trung vị "
          f"{dong['lambda_hat_trung_vi']:.4f}, nhỏ nhất {dong['lambda_hat_min']:.4f} | G_rec/G_con trung vị "
          f"{dong['ti_so_Grec_Gcon_trung_vi']:.4f}, nhỏ nhất {dong['ti_so_Grec_Gcon_min']:.4f}")
kq["tong_so_buoc"] = sum(d["so_buoc"] for d in kq["lan_chia"])
out = Path(__file__).resolve().parent / "ket_qua" / "lambda_thich_nghi.json"
out.write_text(json.dumps(kq, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print("tổng số bước:", kq["tong_so_buoc"], "| ghi", out.relative_to(ROOT))
