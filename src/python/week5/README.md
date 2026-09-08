# Tuần 5 — SV2: Adaptive Gradient Weighting

| File | Nội dung |
| :--- | :--- |
| `composite_loss.py` | **Sản phẩm chính.** Phần A của SV1 (`augment_char_ids`, `fixed_composite_loss`) + Phần B của SV2 (`gradient_norm_ratio`, `AdaptiveLambdaCon`, `GateActivationMonitor`, `composite_loss(mode=...)`) |
| `test_composite_loss.py` | 28 unit test. Không cần dataset, chạy vài giây |
| `mo_hinh_tham_chieu.py` | **Bản sao** kiến trúc MSLG-CAE từ notebook, để script chạy độc lập. SV1 sửa notebook thì phải cập nhật file này |
| `thi_nghiem_adaptive.py` | Thí nghiệm so sánh Adaptive vs Fixed → ghi JSON vào `ket_qua/` |
| `ve_bieu_do.py` | Đọc `ket_qua/*.json` → sinh 5 ảnh vào `docs/logs/week5/images/` |
| `ket_qua/` | Kết quả JSON đã chạy, để vẽ lại hình mà không phải chạy lại thí nghiệm |

## Cách chạy

```bash
# Kiểm tra module (vài giây, không cần dataset)
python src/python/week5/test_composite_loss.py

# Vẽ lại 5 hình từ kết quả có sẵn (vài giây)
python src/python/week5/ve_bieu_do.py

# Chạy lại thí nghiệm
python src/python/week5/thi_nghiem_adaptive.py quy_dao   # ~2 phút CPU
python src/python/week5/thi_nghiem_adaptive.py so_sanh   # ~80 phút CPU, nhanh hơn nhiều trên GPU
```

Thí nghiệm cần `datasets/processed/char_level_dataset.npz` — sinh ra từ `src/notebook.ipynb`.

## Lưu ý CPU / GPU

Script tự nhận `cuda` nếu có, không cần sửa. Nhưng con số **sẽ không trùng khít** giữa hai thiết bị:
`torch.rand` cho dãy ngẫu nhiên khác nhau nên mặt nạ augment khác → `L_con` khác → `λ̂` khác;
thêm nữa GPU Ampere trở lên có thể dùng TF32. Xu hướng thì phải giữ nguyên — `G_rec` lớn hơn
`G_con` khoảng 2 bậc, `λ` leo lên hàng trăm khi không chặn biên.

Quy mô mặc định trong `thi_nghiem_adaptive.py` là bản **rút gọn** để chạy được trên CPU
(15.000 mẫu, 3 epoch, 2 seed). Chạy chính thức ở Tuần 11 thì tăng `TRAIN_N` / `EPOCHS` / `SEEDS`.
