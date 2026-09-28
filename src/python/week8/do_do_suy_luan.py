"""Đo Inference Latency (ms/request) và VRAM khi suy luận — SV2, Tuần 8 theo kế hoạch.

Vì sao cần: từ Tuần 7, MSLG-CAE và LSTM-AE ngang nhau về chất lượng (F2, AUROC), nên
lập luận còn lại cho mô hình đề xuất là **chi phí suy luận**. Tuần 7 mới đo được thời
gian một bước huấn luyện trên CPU; báo cáo cần độ trễ suy luận đúng môi trường triển khai.

Module đo 3 nhóm số cho từng mô hình:

    1. Độ trễ      — ms/request ở batch 1 (tình huống IDS xử lý từng request tới),
                     và ms/request khi gom batch (tình huống xử lý theo lô).
    2. Thông lượng — số request/giây.
    3. Bộ nhớ      — số tham số, dung lượng trọng số, và **VRAM đỉnh** khi suy luận
                     (`torch.cuda.max_memory_allocated`, chỉ có khi chạy trên GPU).

Cách đo: bỏ qua các lần chạy khởi động (warmup), lấy **trung vị** thay vì trung bình để
một lần giật do hệ điều hành không kéo lệch kết quả, và gọi `torch.cuda.synchronize()`
trước khi bấm giờ vì lệnh CUDA chạy bất đồng bộ (không synchronize sẽ đo ra số nhanh giả).

QUAN TRỌNG — phải chạy khi máy RẢNH. Lần đo đầu tiên (28/9) chạy song song với một thí
nghiệm huấn luyện đang chiếm hết CPU, cho ra 30,3 ms/request ở batch 1; đo lại lúc máy
rảnh chỉ còn 3,05 ms — sai lệch 10 lần, và quan trọng hơn là **thứ hạng giữa các mô hình
cũng đổi**. Độ trễ ở batch nhỏ chỉ vài mili giây nên rất nhạy với tải nền.

    python src/python/week8/do_do_suy_luan.py               # mặc định: CPU hoặc GPU nếu có
    python src/python/week8/do_do_suy_luan.py --batch 1 64 256

Ghi ra: ket_qua/do_do_suy_luan_<thiet_bi>.json
"""

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "python", "week7"))

import doi_chieu_cong_bang as nap_nb

KET_QUA = os.path.join(HERE, "ket_qua")
MAX_LEN, VOCAB = 216, 68
SO_LAN_KHOI_DONG, SO_LAN_DO = 5, 30


def tao_mo_hinh(G):
    """Ba mô hình học sâu đang so sánh, dựng đúng cấu hình trong notebook."""
    mslg = G["MS1DCNNAE"](VOCAB, 32, (256, 256, 256), (768, 69), (3, 9, 17), use_gate=True)
    cnn = G["MS1DCNNAE"](VOCAB, 32, (576,), (768, 69), (17,), use_gate=False)
    lstm = G["LSTMAE"](VOCAB)
    for m in (mslg, cnn, lstm):
        m.pad_index = 0
    return {"MSLG-CAE": mslg, "CNN-AE": cnn, "LSTM-AE": lstm}


def sinh_du_lieu(batch, thiet_bi, seed=523):
    """Request giả có độ dài thật (trung bình ~115 ký tự, phần còn lại là padding)."""
    rng = np.random.default_rng(seed)
    ids = np.zeros((batch, MAX_LEN), dtype=np.int64)
    do_dai = rng.integers(40, MAX_LEN, size=batch)
    for i, n in enumerate(do_dai):
        ids[i, :n] = rng.integers(2, VOCAB, size=n)
    return torch.as_tensor(ids, device=thiet_bi)


def dong_bo(thiet_bi):
    if thiet_bi.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def do_mot_mo_hinh(model, thiet_bi, batch):
    model.eval().to(thiet_bi)
    x = sinh_du_lieu(batch, thiet_bi)
    for _ in range(SO_LAN_KHOI_DONG):      # bỏ qua lần đầu: cấp phát bộ nhớ, biên dịch kernel
        model(x)
    dong_bo(thiet_bi)

    if thiet_bi.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    giay = []
    for _ in range(SO_LAN_DO):
        bat_dau = time.perf_counter()
        model(x)
        dong_bo(thiet_bi)                  # phải synchronize, nếu không sẽ đo ra số nhanh giả
        giay.append(time.perf_counter() - bat_dau)

    trung_vi = statistics.median(giay)
    ket = {"batch": batch,
           "ms_moi_batch": trung_vi * 1000,
           "ms_moi_request": trung_vi * 1000 / batch,
           "request_moi_giay": batch / trung_vi,
           "ms_p90_moi_batch": float(np.percentile(giay, 90) * 1000)}
    if thiet_bi.type == "cuda":
        ket["vram_dinh_MB"] = torch.cuda.max_memory_allocated() / 1024 ** 2
    return ket


def dung_luong_trong_so(model):
    """Dung lượng thực tế khi lưu trọng số (MB) — con số dùng cho phần triển khai."""
    tam = os.path.join(KET_QUA, "_tam_trong_so.pt")
    torch.save(model.state_dict(), tam)
    mb = os.path.getsize(tam) / 1024 ** 2
    os.remove(tam)
    return mb


if __name__ == "__main__":
    bo_phan_tich = argparse.ArgumentParser()
    bo_phan_tich.add_argument("--batch", type=int, nargs="+", default=[1, 32, 256])
    bo_phan_tich.add_argument("--cpu", action="store_true", help="ép chạy trên CPU")
    bo_phan_tich.add_argument("--notebook", default=None,
                              help="đường dẫn notebook.ipynb (dùng khi chạy ngoài cấu trúc repo, "
                                   "ví dụ trên Colab trỏ vào bản trên Google Drive)")
    tham_so = bo_phan_tich.parse_args()

    thiet_bi = torch.device("cpu" if tham_so.cpu or not torch.cuda.is_available() else "cuda")
    ten_thiet_bi = (torch.cuda.get_device_name(0) if thiet_bi.type == "cuda"
                    else f"CPU ({os.cpu_count()} luồng)")
    print(f"Thiết bị: {ten_thiet_bi} | torch {torch.__version__} | batch {tham_so.batch}\n",
          flush=True)
    os.makedirs(KET_QUA, exist_ok=True)

    if tham_so.notebook:
        nap_nb.NOTEBOOK = os.path.abspath(tham_so.notebook)
    if not os.path.exists(nap_nb.NOTEBOOK):
        raise SystemExit(f"Không thấy notebook ở {nap_nb.NOTEBOOK}. "
                         f"Dùng --notebook <đường dẫn> để chỉ đúng chỗ.")
    print(f"Nạp lớp mô hình từ: {nap_nb.NOTEBOOK}", flush=True)
    G = nap_nb.nap_tu_notebook("class MS1DCNNAE", "class LSTMAE")
    ket_qua = {"thiet_bi": ten_thiet_bi, "loai_thiet_bi": thiet_bi.type,
               "torch": torch.__version__, "max_len": MAX_LEN,
               "so_lan_do": SO_LAN_DO, "mo_hinh": {}}

    for ten, model in tao_mo_hinh(G).items():
        hang = {"tham_so": sum(p.numel() for p in model.parameters()),
                "dung_luong_trong_so_MB": dung_luong_trong_so(model), "theo_batch": []}
        for batch in tham_so.batch:
            hang["theo_batch"].append(do_mot_mo_hinh(model, thiet_bi, batch))
            r = hang["theo_batch"][-1]
            vram = f" | VRAM đỉnh {r['vram_dinh_MB']:.0f} MB" if "vram_dinh_MB" in r else ""
            print(f"  {ten:10s} batch {batch:>4d} | {r['ms_moi_request']:8.3f} ms/request | "
                  f"{r['request_moi_giay']:9.1f} request/s{vram}", flush=True)
        model.cpu()
        if thiet_bi.type == "cuda":
            torch.cuda.empty_cache()
        ket_qua["mo_hinh"][ten] = hang
        print()

    ten_file = f"do_do_suy_luan_{thiet_bi.type}.json"
    json.dump(ket_qua, open(os.path.join(KET_QUA, ten_file), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)

    print("SO SÁNH (batch 1 — tình huống xử lý từng request):")
    moc = None
    for ten, hang in ket_qua["mo_hinh"].items():
        r = next(x for x in hang["theo_batch"] if x["batch"] == 1)
        moc = moc or r["ms_moi_request"]
        print(f"  {ten:10s} {r['ms_moi_request']:8.3f} ms/request "
              f"({r['ms_moi_request'] / moc:.2f}× so với {list(ket_qua['mo_hinh'])[0]}) | "
              f"{hang['tham_so']:>9,} tham số | {hang['dung_luong_trong_so_MB']:.2f} MB"
              .replace(",", "."))
    print(f"\nĐã ghi: {os.path.join(KET_QUA, ten_file)}")
    if thiet_bi.type != "cuda":
        print("Chưa có GPU nên chưa đo được VRAM — chạy lại script này trên Colab (T4) "
              "để lấy số VRAM và độ trễ GPU.")
    print("DONE")
