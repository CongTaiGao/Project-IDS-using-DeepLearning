"""Đo độ trễ suy luận và VRAM ngay trong pipeline huấn luyện — SV2 nhận lại từ SV1 (Tuần 9).

Theo kế hoạch, đo Inference Latency và VRAM là phần của SV2. SV1 đã cài tạm một phép đo
trong `train_dl`:

    latency = 1000 * (thời gian chấm hết tập Test) / số mẫu

Phép đo đó **đúng nhưng đo một thứ khác** với cái báo cáo cần: nó là *thông lượng chấm điểm
đầu-cuối theo lô* (gồm cả vòng lặp DataLoader, ở batch 256), không phải *độ trễ xử lý một
request*. Một IDS đặt trực tuyến xử lý từng request khi nó tới, nên con số dùng để nói về
triển khai phải là độ trễ ở batch 1.

Module này đo cả hai, gắn nhãn rõ ràng, và xử lý ba cái bẫy thường gặp:

1. **Bỏ qua các lần chạy khởi động** — lần đầu còn cấp phát bộ nhớ và biên dịch kernel.
2. **Lấy trung vị** thay vì trung bình — một lần giật của hệ điều hành không kéo lệch kết quả.
3. **`torch.cuda.synchronize()` trước khi bấm giờ** — lệnh CUDA chạy bất đồng bộ; thiếu bước
   này sẽ chỉ đo thời gian *gửi lệnh*, ra số nhanh giả.

Lưu ý khi chạy: **đừng chạy việc nặng nào khác cùng lúc**. Độ trễ ở batch nhỏ chỉ vài mili
giây nên rất nhạy với tải nền — SV2 từng đo sai gấp 10 lần vì chạy song song một thí nghiệm
huấn luyện khác.

CÁCH CẮM VÀO NOTEBOOK
---------------------
Dán nội dung file này thành một cell (hoặc `from do_tre_trong_pipeline import do_tre_va_vram`),
rồi trong `train_dl`, ngay sau khi đã có `s_test` và trước khi trả về:

    mau = next(iter(test_loader))[0][:1]          # một request thật để đo
    do_tre = do_tre_va_vram(model, mau, device)

và thêm vào dict trả về:

    "do_tre": do_tre,

Trong vòng lặp shared split, ghi thêm cột:

    "Độ trễ batch 1 (ms/request)": result["do_tre"][1]["ms_moi_request"],
    "Thông lượng batch 256 (ms/mẫu)": result["do_tre"][256]["ms_moi_request"],
    "VRAM đỉnh batch 256 (MB)": result["do_tre"][256].get("vram_dinh_MB"),

Giữ luôn cột `latency` cũ của SV1 cũng được, nhưng nên đổi tên thành
`Thông lượng chấm điểm đầu-cuối (ms/mẫu, batch 256)` cho khỏi nhầm.
"""

import statistics
import time

import numpy as np
import torch

SO_LAN_KHOI_DONG, SO_LAN_DO = 5, 30


def _dong_bo(thiet_bi):
    if torch.device(thiet_bi).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def do_tre_va_vram(model, mau, thiet_bi, batches=(1, 256),
                   so_lan_khoi_dong=SO_LAN_KHOI_DONG, so_lan_do=SO_LAN_DO):
    """Đo độ trễ và VRAM đỉnh của `model` ở từng cỡ batch.

    `mau`: một tensor id ký tự lấy từ tập Test, dạng (n, max_len) với n >= 1. Dùng mẫu thật
    thay vì dữ liệu ngẫu nhiên để độ dài request (và do đó khối lượng tính toán) đúng thực tế;
    nếu cần nhiều hơn số mẫu có sẵn thì lặp lại cho đủ batch.

    Trả về {batch: {ms_moi_request, ms_moi_batch, request_moi_giay, ms_p90_moi_batch,
                    vram_dinh_MB (chỉ khi chạy GPU)}}.
    """
    che_do_cu = model.training
    model.eval().to(thiet_bi)
    mau = mau.to(thiet_bi)
    ket = {}
    for batch in batches:
        lap = (batch + len(mau) - 1) // len(mau)
        x = mau.repeat(lap, 1)[:batch]
        for _ in range(so_lan_khoi_dong):
            model(x)
        _dong_bo(thiet_bi)
        if torch.device(thiet_bi).type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        giay = []
        for _ in range(so_lan_do):
            bat_dau = time.perf_counter()
            model(x)
            _dong_bo(thiet_bi)
            giay.append(time.perf_counter() - bat_dau)

        trung_vi = statistics.median(giay)
        ket[batch] = {"batch": batch, "ms_moi_batch": trung_vi * 1000,
                      "ms_moi_request": trung_vi * 1000 / batch,
                      "request_moi_giay": batch / trung_vi,
                      "ms_p90_moi_batch": float(np.percentile(giay, 90) * 1000)}
        if torch.device(thiet_bi).type == "cuda":
            ket[batch]["vram_dinh_MB"] = torch.cuda.max_memory_allocated() / 1024 ** 2
    model.train(che_do_cu)
    return ket


def tom_tat(do_tre, ten_mo_hinh=""):
    """Một dòng tóm tắt để in trong lúc chạy."""
    phan = []
    for batch, r in sorted(do_tre.items()):
        vram = f", VRAM {r['vram_dinh_MB']:.0f} MB" if "vram_dinh_MB" in r else ""
        phan.append(f"batch {batch}: {r['ms_moi_request']:.3f} ms/request{vram}")
    return f"{ten_mo_hinh} | " + " | ".join(phan)


if __name__ == "__main__":
    # Tự kiểm tra bằng một mô hình nhỏ, không cần dataset.
    import torch.nn as nn

    class MoHinhGia(nn.Module):
        def __init__(self, vocab=68):
            super().__init__()
            self.embedding = nn.Embedding(vocab, 32, padding_idx=0)
            self.conv = nn.Conv1d(32, 64, 9, padding=4)
            self.ra = nn.Conv1d(64, vocab, 1)

        def forward(self, ids):
            return self.ra(torch.relu(self.conv(self.embedding(ids).transpose(1, 2))))

    thiet_bi = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mau = torch.randint(2, 68, (4, 216))
    mau[:, 150:] = 0
    kq = do_tre_va_vram(MoHinhGia(), mau, thiet_bi, batches=(1, 32))
    print(tom_tat(kq, "MoHinhGia"))
    assert kq[1]["ms_moi_request"] > 0 and kq[32]["request_moi_giay"] > kq[1]["request_moi_giay"]
    print("Tự kiểm tra: ĐẠT")
