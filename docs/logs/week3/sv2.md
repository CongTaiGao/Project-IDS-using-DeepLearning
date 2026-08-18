
---
## *Tuần 3: Xây dựng dataloader & mô hình 1d-CNN-AE*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb), [baseline_ae.py](../../../src/python/week3/baseline_ae.py)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu:

Lập trình hàm `validate_epoch()` theo dõi Val Loss để trigger Early Stopping và tự động lưu checkpoint `best_model.pth`. Phác thảo dàn ý Chương 1 & 2.

---

## DANH MỤC

### 1. [validate_epoch() - Val Loss trên tập Benign](#validate1)
### 2. [EarlyStopping & checkpoint best_model.pth](#earlystop2)
### 3. [Kết quả tích hợp thử nghiệm](#result3)
### 4. [Dàn ý Chương 1 & 2](#outline4)

---

<a id="validate1"></a>
### 1. validate_epoch() - Val Loss trên tập Benign

`validate_epoch()` có cấu trúc song song với `train_epoch()` của SV1 (cùng cách dựng target one-hot, cùng `criterion`), khác ở 2 điểm: chạy ở chế độ `eval()` + `no_grad()` (không cập nhật trọng số), và **chỉ tính loss trên các mẫu Benign (`label == 0`) trong batch**.

**Vì sao lọc riêng Benign thay vì dùng nguyên `validation_loader` (vốn trộn cả Benign lẫn Attack theo `dataloader.py`):** mục tiêu huấn luyện của Autoencoder ở đây là one-class - chỉ học tái tạo dữ liệu lành tính. Nếu tính Val Loss trên cả tập trộn, chỉ số này sẽ bị pha loãng bởi reconstruction error của mẫu Attack (vốn dĩ *nên* cao - đó chính là tín hiệu để phát hiện bất thường), khiến việc chọn checkpoint "tốt nhất" không còn khớp với mục tiêu huấn luyện thật sự. Tập `validation_loader` đầy đủ (cả Benign/Attack) vẫn được giữ nguyên, không đổi - sẽ dùng để dò ngưỡng T* và tính AUROC/AUPRC ở Tuần 8 theo đúng kế hoạch gốc.

***Mã nguồn***:

```python
def validate_epoch(model, loader, criterion, device):
    # Chỉ tính Val Loss trên mẫu Benign (label == 0): khớp đúng mục tiêu huấn luyện one-class
    # của AE (chỉ học tái tạo Benign) - dùng để chọn checkpoint/early-stop, KHÔNG dùng chung
    # với tập Validation trộn cả Attack (vốn để dành tính ngưỡng T*/AUROC ở các tuần sau).
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for input_ids, label in loader:
            benign_mask = label == 0
            if benign_mask.sum() == 0:
                continue
            input_ids = input_ids[benign_mask].to(device, non_blocking=True)
            target = F.one_hot(input_ids, num_classes=model.vocab_size).permute(0, 2, 1).float()
            reconstruction = model(input_ids)
            loss = criterion(reconstruction, target)
            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)
    return total_loss / total_samples if total_samples else float("nan")
```
*Code: Hàm validate_epoch - Val Loss chỉ trên phần Benign của Validation set*

Trước khi tích hợp vào pipeline thật, hàm được kiểm tra độc lập bằng dummy model + dummy data: (1) kết quả `validate_epoch` trên batch trộn Benign/Attack phải khớp số với tính tay chỉ trên phần Benign, (2) batch không có mẫu Benign nào phải trả về an toàn (không crash chia 0).

![Sanity check validate_epoch](images/sv2_validate_sanity.png)

---
<a id="earlystop2"></a>
### 2. EarlyStopping & checkpoint best_model.pth

Lớp `EarlyStopping` theo dõi Val Loss (kết quả `validate_epoch()`) qua từng epoch: nếu cải thiện so với `best_loss` hiện tại (trừ hao `min_delta`) thì lưu checkpoint và reset bộ đếm; nếu không, tăng bộ đếm `counter` và bật cờ `early_stop` khi `counter` chạm `patience`. `patience`, `min_delta` là **giá trị khởi điểm có cơ sở** (5 epoch, 1e-5), có thể tinh chỉnh qua thực nghiệm ở các tuần sau, không phải hằng số cố định tuyệt đối.

Checkpoint lưu tại `models/best_model.pth` (theo đúng quy ước đã ghi trong [models/README.md](../../../models/README.md)), gồm `epoch`, `model_state_dict`, `val_loss` - đủ để nạp lại đúng trạng thái tốt nhất trước khi đánh giá/test, thay vì lỡ dùng nhầm trọng số ở epoch cuối (có thể đã overfit nếu Early Stopping không được dùng).

***Mã nguồn***:

```python
class EarlyStopping:
    """Theo dõi Val Loss qua từng epoch: lưu checkpoint khi cải thiện, bật early_stop khi
    không cải thiện quá `patience` epoch liên tiếp. patience/min_delta là giá trị khởi điểm,
    có thể tinh chỉnh qua thực nghiệm."""

    def __init__(self, patience=5, min_delta=0.0, checkpoint_path="best_model.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def step(self, val_loss, model, epoch=None):
        improved = val_loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = val_loss
            self.counter = 0
            checkpoint_dir = os.path.dirname(self.checkpoint_path)
            if checkpoint_dir:
                os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_loss": val_loss}, self.checkpoint_path)
        else:
            self.counter += 1
            self.early_stop = self.counter >= self.patience
        return improved
```
*Code: Lớp EarlyStopping - checkpoint theo Val Loss*

Kiểm tra độc lập bằng chuỗi Val Loss giả `[1.0, 0.8, 0.81, 0.82, 0.83]`: xác nhận checkpoint chỉ được ghi ở 2 epoch đầu (cải thiện), `counter` tăng đúng 3 epoch không cải thiện tiếp theo, `early_stop = True` kích hoạt đúng ở epoch thứ 5, và nội dung checkpoint đã lưu khớp epoch 2 (`val_loss = 0.8` - giá trị tốt nhất thật sự).

![Sanity check EarlyStopping](images/sv2_earlystop_sanity.png)

---
<a id="result3"></a>
### 3. Kết quả tích hợp thử nghiệm

Đã chạy thử `validate_epoch()` + `EarlyStopping` tích hợp trực tiếp với `dataloader.py` và `baseline_ae.py` thật của SV1 trên toàn bộ dataset SR-BH20 đã xử lý (3 epoch, `patience=2`, seed=523):

| Loader | Số mẫu | Benign | Attack |
| :--- | :---: | :---: | :---: |
| Train (AE) | 119.248 | 119.248 | 0 |
| Validation | 80.158 | 25.556 | 54.602 |
| Test | 80.172 | 25.553 | 54.619 |

| Epoch | Train Loss | Val Loss (Benign) | Checkpoint |
| :---: | :---: | :---: | :--- |
| 1 | 0,005563 | 0,003826 | Lưu (best) |
| 2 | 0,003526 | 0,003296 | Lưu (best) |
| 3 | 0,003196 | 0,003122 | Lưu (best) |

Cả Train Loss lẫn Val Loss (Benign) đều giảm đều qua 3 epoch → chưa chạm ngưỡng `patience=2` nên Early Stopping chưa kích hoạt trong lần thử này (đúng theo cơ chế: chỉ dừng khi Val Loss ngừng cải thiện). Checkpoint tại `models/best_model.pth` được cập nhật ở epoch 3 (Val Loss thấp nhất = 0,003122), sau đó được nạp lại đúng vào `model` trước khi chạy `test_model()`.

***Mã nguồn (vòng lặp huấn luyện tích hợp)***:

```python
early_stopping = EarlyStopping(patience=5, min_delta=1e-5, checkpoint_path=os.path.join(models_dir, "best_model.pth"))

for epoch in range(epochs):
    train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
    val_loss = validate_epoch(model, validation_loader, criterion, device)
    improved = early_stopping.step(val_loss, model, epoch=epoch + 1)
    print(f"Epoch {epoch+1}: train_loss = {train_loss:.6f} | val_loss (benign) = {val_loss:.6f}")
    if early_stopping.early_stop:
        print(f"Early stopping tại epoch {epoch+1}")
        break

# Nạp lại trọng số tốt nhất (không phải trọng số ở epoch cuối) trước khi đánh giá/test
best_checkpoint = torch.load(early_stopping.checkpoint_path, map_location=device)
model.load_state_dict(best_checkpoint["model_state_dict"])
```
*Code: Vòng lặp Training/Validation tích hợp Early Stopping + checkpoint*

**Lưu ý:** đây là kết quả chạy thử ngắn (3 epoch) để xác nhận cơ chế `validate_epoch`/`EarlyStopping`/checkpoint hoạt động đúng, không lỗi khi ghép với dataloader/model thật - **không phải kết quả huấn luyện chính thức**. Các chỉ số Accuracy/Precision/Recall/F1/ROC-AUC ở bước test vẫn còn thấp (mô hình mới train 3 epoch, threshold vẫn đang chọn thủ công) - việc tuning baseline đầy đủ và dò ngưỡng T* chuẩn hóa thuộc phạm vi các tuần sau theo kế hoạch (Tuần 7-8).

![Vòng lặp Train/Validate](images/sv2_train_validate_loop.png)

---
<a id="outline4"></a>
### 4. Dàn ý Chương 1 & 2

Đã soạn dàn ý chi tiết cho Chương 1 (Tổng quan) và Chương 2 (Cơ sở lý thuyết), mỗi mục kèm ghi chú nội dung cần triển khai và nguồn/minh chứng thật trong repo để dùng khi viết bản thảo đầy đủ ở Tuần 15.

Xem chi tiết: [docs/report/dan_y_chuong_1_2.md](../../report/dan_y_chuong_1_2.md)
