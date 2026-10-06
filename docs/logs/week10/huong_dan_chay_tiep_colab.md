# Chạy tiếp trên Colab khi bị ngắt

Phần 5 split trên Colab T4 mất hơn 6 tiếng và hay bị ngắt giữa chừng. Hướng dẫn này sửa notebook để **chạy lại thì tự bỏ qua phần đã xong** — mất kết nối chỉ mất tối đa một split (khoảng 1 tiếng), không phải làm lại từ đầu.

Module: [`src/python/week10/chay_tiep.py`](../../../src/python/week10/chay_tiep.py)

## Vì sao notebook hiện tại không chạy tiếp được

1. Thư mục kết quả đặt theo **giờ chạy** (`SHARED_SPLITS_<timestamp>`) → chạy lại là sang thư mục mới.
2. Lưu trong `/content` → runtime bị thu hồi là mất sạch.
3. Nhiều thứ chỉ nằm trong biến Python, không có trong CSV: lịch sử loss (`hist_5s`), gradient (`grad_5s`), dự đoán cho phân tích theo loại tấn công (`pred_5s`), latent cho t-SNE (`vis_data`).

## Cách làm

- Thư mục kết quả **cố định**, trên **Google Drive**.
- Xong mỗi split → gói mọi thứ split đó tạo ra thành `split{n}.pkl`. Ghi ra file tạm rồi mới đổi tên, nên bị ngắt lúc đang ghi cũng không để lại file hỏng.
- Ablation: cặp (cấu hình, split) nào đã có **đủ cả dòng Validation lẫn Test** trong `ablation_results.csv` thì bỏ qua.
- Lần đầu ghi **dấu vân tay cấu hình**. Chạy tiếp mà cấu hình đã đổi → **dừng ngay**, không trộn kết quả của hai cấu hình vào một bảng.

**Bỏ qua phần đã xong không làm đổi kết quả phần sau**, vì mỗi lần huấn luyện đều tự đặt lại seed: `reset_seed(seed_id)` trước `train_dl`, `run_w6` tự seed ở dòng đầu, mô hình sklearn có `random_state` riêng.

## Bốn chỗ sửa trong notebook

### Bước 1 — Thêm một cell ở ĐẦU notebook

```python
# === Chạy tiếp khi Colab bị ngắt ===
import os, sys
try:
    from google.colab import drive
    drive.mount("/content/drive")
    CHAY_TIEP_DIR = "/content/drive/MyDrive/IDS_ket_qua/chinh_thuc_01"
except ImportError:                      # chạy trên máy: lưu trong repo
    CHAY_TIEP_DIR = os.path.abspath(os.path.join("..", "docs", "results", "chinh_thuc_01"))
sys.path.append(os.path.abspath(os.path.join("python", "week10") if os.path.basename(os.getcwd()) == "src"
                                else os.path.join("src", "python", "week10")))
from chay_tiep import kiem_tra_cau_hinh, chup, luu_split, nap_split, nap_ablation
print("Kết quả lưu tại:", CHAY_TIEP_DIR)
```

> Nếu repo trên Colab chưa có `src/python/week10/chay_tiep.py` (ví dụ đang dùng nhánh `test`): dán **toàn bộ nội dung file** `chay_tiep.py` vào một cell ngay trên cell này, rồi xoá dòng `from chay_tiep import ...`.

**Mỗi lượt chạy chính thức dùng một tên thư mục mới** (`chinh_thuc_01`, `chinh_thuc_02`...). Chỉ dùng lại tên cũ khi muốn *chạy tiếp*.

### Bước 2 — Cell khởi tạo vòng 5 split (cell có `exp_dir = os.path.join(`)

**Giữ nguyên** đoạn tạo `exp_dir`/`results_dir` cũ. Ngay sau dòng `os.makedirs(results_dir, exist_ok=True)` trong cell này, thêm:

```python
results_dir = CHAY_TIEP_DIR                          # chạy tiếp: thư mục cố định
exp_dir = os.path.join(results_dir, "checkpoints")
os.makedirs(results_dir, exist_ok=True)
```

Ghi đè sau như vậy thay vì sửa đoạn cũ, vì đoạn cũ khác nhau giữa các phiên bản notebook (bản `eb56f3e` chèn thêm `reuse_model_dir` vào giữa). Tác dụng phụ duy nhất: dòng cũ vẫn tạo một thư mục rỗng `docs/results/SHARED_SPLITS_<giờ chạy>`, xoá đi cũng được.

### Bước 3 — Cell vòng 5 split (cell có `for name in ("MSLG-CAE", "CNN-AE", "LSTM-AE"):`)

**3a.** Ngay sau dòng `five_seed_results = pd.DataFrame()`, thêm:

```python
kho_5s = {"rows_5s": rows_5s, "params_5s": params_5s, "hist_5s": hist_5s,
          "grad_5s": grad_5s, "fallback_5s": fallback_5s, "cnn_score_5s": cnn_score_5s,
          "pred_5s": pred_5s, "split_tests": split_tests,
          "stage_rows_5s": stage_rows_5s, "feature_times": feature_times}
kiem_tra_cau_hinh(results_dir, {
    "split_seeds": split_seeds, "init_seeds": init_seeds, "t_beta": t_beta,
    "mslg_5s_cfg": mslg_5s_cfg, "mslg_ft_cfg": mslg_ft_cfg,
    "cnn_cfg": cnn_cfg, "lstm_cfg": lstm_cfg, "plot_split": plot_split})
```

**3b.** Ngay sau dòng `print(f"\n===== SPLIT {split_no} | ...")` trong vòng lặp, thêm:

```python
    them = nap_split(results_dir, split_no, kho_5s)
    if them is not None:
        vis_data = them.get("vis_data", vis_data)
        continue
    truoc = chup(kho_5s)
```

**3c.** Ngay sau dòng `print(split_test.round(6).to_string(index=False))` (cuối thân vòng lặp, trước `del features, ...`), thêm:

```python
    luu_split(results_dir, split_no, kho_5s, truoc,
              {"vis_data": vis_data} if split_no == plot_split else None)
```

**3d.** Ngay sau dòng `split_seed = base_split_seed` (sau vòng lặp), thêm:

```python
five_seed_results = pd.DataFrame(rows_5s)     # đủ cả khi mọi split đều nạp lại
five_seed_results.to_csv(os.path.join(results_dir, "five_seed_results.csv"), index=False)
pd.DataFrame(stage_rows_5s).to_csv(os.path.join(results_dir, "mslg_stage_results.csv"), index=False)
```

Thiếu 3d thì khi cả 5 split đã xong, vòng lặp bỏ qua hết, `five_seed_results` vẫn rỗng và các cell tổng hợp phía sau in ra bảng trống.

### Bước 4 — Cell Ablation (cell có `ablation_cfg = {`)

**4a.** Thay dòng:

```python
run_ablation, ablation_rows, ablation_params = True, [], {}
```

bằng:

```python
run_ablation = True
kiem_tra_cau_hinh(results_dir, {"mslg_cfg": mslg_cfg, "ablation_cfg": ablation_cfg,
                                "split_seeds": split_seeds[:3], "init_seeds": init_seeds[:3],
                                "ablation_beta": ablation_beta},
                  ten="cau_hinh_ablation.json")
ablation_rows, ablation_params, ab_xong = nap_ablation(results_dir)
```

**4b.** Ngay sau dòng `split_seed = int(split_id)` trong vòng Ablation, thêm:

```python
        if all((name, split_no) in ab_xong for name in ablation_cfg):
            print(f"[chạy tiếp] Ablation split {split_no}: đã xong cả {len(ablation_cfg)} cấu hình, bỏ qua.")
            continue
```

**4c.** Ngay sau dòng `for name, flags in ablation_cfg.items():`, thêm:

```python
            if (name, split_no) in ab_xong:
                print(f"[chạy tiếp] Ablation {name} | split {split_no}: đã xong, bỏ qua.")
                continue
```

**4d.** Ngay trước dòng `print(f"\nAblation | Split {split_no} ...")`, thêm:

```python
        ablation_results = pd.DataFrame(ablation_rows)
```

(để dòng in kết quả không lỗi khi mọi cấu hình của split đó đều được nạp lại).

## Khi bị ngắt thì làm gì

1. Kết nối lại runtime (chọn lại GPU T4 nếu bị đổi).
2. **Runtime → Run all**. Không cần sửa gì: các split và cấu hình đã xong sẽ in `[chạy tiếp] ... bỏ qua`, phần còn lại chạy tiếp.
3. Thấy lỗi `Cấu hình KHÁC với lần chạy trước` → có ai đó đã đổi cấu hình. Hoặc hoàn lại cấu hình cũ, hoặc đổi `CHAY_TIEP_DIR` sang thư mục mới để chạy lại từ đầu.

## Đã kiểm chứng như thế nào

- **Tự kiểm tra của module** (`python src/python/week10/chay_tiep.py`): mô phỏng ngắt sau split 2 → ĐẠT.
- **Kiểm tra trên đúng code notebook**: áp đủ 4 bước lên bản sao của **cả hai** phiên bản — `sv1_week_notebook_01.ipynb` (commit `ed8511f`, nhánh `test`) và `src/notebook.ipynb` (commit `eb56f3e`, `main`, có thêm dùng lại checkpoint) — cho chạy thật cell vòng 5 split và cell Ablation đã vá, thay phần huấn luyện bằng hàm giả có dùng RNG toàn cục như huấn luyện thật. So *chạy liền mạch* với *bị ngắt giữa split 3 → chạy tiếp → lại bị ngắt giữa Ablation → chạy tiếp tới hết*: cả 9 đầu ra **khớp tuyệt đối** — `five_seed_results`, `mslg_stage_results`, `pred_5s`, `split_tests`, `hist_5s`, `vis_data`, `params_5s`, `ablation_results` và file CSV trên đĩa. Chỉ các cột **thời gian** là khác giữa hai lần chạy, như mọi lần chạy.
- Lần kiểm tra đầu lệch ở mức 1e-16 trong bảng Ablation, do `pandas.read_csv` mặc định đọc số thực không chính xác tới bit cuối. Đã sửa bằng `float_precision="round_trip"`, kiểm tra lại khớp tuyệt đối.

## Giới hạn

- Đơn vị lưu là **một split**. Bị ngắt giữa split thì split đó chạy lại từ đầu.
- Dấu vân tay chỉ so **giá trị cấu hình**. Nếu **sửa code** (kiến trúc, hàm loss, cách chấm điểm trong hàm) thì nó không phát hiện được → khi sửa code, luôn đổi sang thư mục mới.
- Không mở hai phiên Colab cùng ghi vào một thư mục.
- Cột thời gian huấn luyện của các split chạy ở phiên khác nhau có thể chênh nếu Colab cấp GPU khác loại. Khi báo cáo thời gian, nên ghi rõ loại GPU.
