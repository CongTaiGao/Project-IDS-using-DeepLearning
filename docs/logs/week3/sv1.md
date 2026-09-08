
---
## *Tuần 3: Xây dựng dataloader & mô hình 1d-CNN-AE*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái

---

### Mục tiêu:

Lập trình Standard 1D-CNN-AE đơn tỷ lệ + MSE Loss thuần làm baseline kỹ thuật. Cập nhật dataloader chia tập Train / Validation / Test độc lập

---

## DANH MỤC

### 1. [Dataloader](#index1)
### 2. [Mô hình 1d-CNN-AE và huấn luyện trên MSE](#index2)
### 3. [Đánh giá sơ khai](#index3)


---

<a id="index1"></a>
### 1. Dataloader

Tổng số mẫu ban đầu sau tiền xử lý: 349.925 (Normal: 85.091 / Attack: 264.834)

*(Số cập nhật theo bản chuẩn hóa 3 trường đang dùng; bản 14 trường trước đây: 534.460 / 170.363 / 364.097.)*

- Dataloader sẽ lấy đầu vào tập mảng các chuỗi dữ liệu numpy .npz


- Gộp tất cả các mẫu thành các nhóm nhằm đưa các mẫu request giống nhau vào cùng 1 nhóm. Từ đó xét phân chia Train/Valid/Test dựa trên nhóm thay vì mẫu để tránh nhiều mẫu giống nhau xuất hiện ở nhiều tập dữ liệu gây data leakage

- Riêng Nếu trong số các nhóm có số mẫu lặp lại ở cả 2 nhãn (Attack / Normal) sẽ không đủ cơ sở để mô hình phân biệt => loại (Ghi nhận 13 mẫu bị loại trong 6 nhóm)

- Phân bố khởi điểm chia tập dữ liệu với tỉ lệ là $\approx$  70/15/15 %. Tuy nhiên trong mô hình AutoEncoder, ta sẽ giữ lại ở tập train mỗi dữ liệu lành tính (Benign hay Normal) và từ đó phán đoán attack ở 2 tập còn lại


![Chia tập dữ liệu](images/sv1_data_split.png)

<div align="center">
    <i>Hình ảnh kết quả chia tập dữ liệu</i>
</div>

<!-- ***Mã nguồn***: 

```bash
data["normalized_request"] = (
    data[request_columns[0]] + " " +
    data[request_columns[1]] + " " +
    data[request_columns[2]]
)

for column in request_columns[3:]:
    data["normalized_request"] += np.where(
        data[column].eq(""),
        "",
        " " + column.removeprefix("request_") + "=" + data[column]
    )
```

*Code: Ghép các trường cần thiết trong request* -->


---
<a id="index2"></a>
### 2. Mô hình 1d-CNN-AE và huấn luyện trên MSE

Sử dụng hàm có sẵn nn.conv1d trong thư viện Pytorch để xây dựng mô hình học baseline + MSE Loss. Tuy nhiên mô hình sẽ đặt tạm các giá trị tham số để kiểm tra cơ bản mô hình. Phần tuning sẽ được thực hiện trong các lần sau.


- Embedding: biến  index của 69 ký tự trong từ điển thành vector 16 chiều
- Encode: Có các giá trị tham số đặt như sau
    
    - Kênh Input = số chiều biểu diễn ký tự (16)

    - Kênh Output lần 1  (Đặc trưng) = 32 kênh

    - Kênh Output làn 2 (Biểu diễn ẩn) = 64 kênh

    - Kích thước kernel: 4

    - Hàm kích hoạt được sử dụng: ReLU
- Decode: Tương tự với encode nhưng làm ngược lại
    
    - Nhưng kết quả output đầu ra sẽ là kích thước từ điển (69) để biểu diễn dựa trên các ký tự được xác định trên từ điển thay vì khía cạnh đơn lẻ được tạo từ embedding

- Hàm huấn luyện MSE: Để mô hình học được, ta sẽ sử dụng kỹ thuật one-hot để chuyển giá trị cần valid hiện tại (Các index ký tự) sang vector có dãy số [0,1] kích thước 69 chiều tương đương với decode (69)

- seed = 523; Learning rate = 0.001 ; Weight decay = 0.0

<div align="center">


![Huấn luyện mô hình](images/sv1_train_10epoch.png)

<i>Kết quả MSE giảm khi huấn luyện trên tập train</i>


</div>



<!-- ***Mã nguồn***: 

```bash
error_reason.loc[data[request_columns[:3]].isna().any(axis=1)] = "null_request_line"
data = data.loc[error_reason.eq("")].copy()
```
*Code: lọc các bản ghi có request không hợp lệ (Trường hợp 2 bản ghi NULL)*

```bash
data[request_columns] = (
    data[request_columns]
    .fillna("")
    .apply(
        lambda column:
        column.str.normalivectorze("NFKC")
              .str.replace(r"[\x00-\x1f\x7f]+", " ", regex=True)
              .str.replace(r"\s+", " ", regex=True)
              .str.strip()
              .str.lower()
    )
)
```
*Code: Chuẩn hóa dữ liệu unicode, khử NULL, lowercase các ký tự*

```bash
before_deduplication = len(data)

data = data.drop_duplicates(
    subset=["normalized_request"] + label_columns
).copy()

duplicate_size = before_deduplication - len(data)

conflicts = data["normalized_request"].duplicated(keep=False)

conflict_size = int(conflicts.sum())

data = data.loc[
    ~conflicts,
    ["source_record_id", "normalized_request"] + label_columns
].reset_index(drop=True)
```
*Code: Loại bỏ các bản ghi trùng lặp* -->

---
<a id="index3"></a>
### 3. Đánh giá sơ khai

Đây là phần đo lường tạm do mô hình chưa lựa chọn threshold phù hợp dựa trên validation set nên về mặt huấn luyện mới ở mức thử nghiệm mà chưa thật sự tối ưu khả năng học của nó.

Trong thời gian tới nhóm sẽ cập nhật mô hình thêm cơ chế kiểm định + Early Stopping và tuning cơ bản từ SV2 để đảm bảo mô hình baseline phát huy khả năng học của nó

Dưới đây là chỉ số tham khảo (Acc, Pre, Recall, F1, ROC-AUC) khi mô hình train với số epoch cố định và thiết lập threshold thủ công


<div align="center">


![Huấn luyện mô hình 1](images/sv1_test_10epoch.png)

<i>Đánh giá thử nghiệm mô hình (threshhold 95)</i>

![Huấn luyện mô hình 2](images/sv1_test_th15.png)

<i>Đánh giá thử nghiệm mô hình (threshhold 15)</i>


</div>

**Trường hợp khác** : nếu chỉ giữ lại 3 trường chính METHOD/REQUEST/PROTOCOL khi chuẩn hóa dữ liệu được thực hiện ở Tuần 2
```bash
request_columns = ["request_http_method", "request_http_request", "request_http_protocol"]
```

thay vì

```bash
request_columns = ["request_http_method", "request_http_request", "request_http_protocol", "request_user_agent", "request_referer", "request_origin", "request_cookie", "request_content_type", "request_accept", "request_accept_language", "request_accept_encoding", "request_do_not_track", "request_connection", "request_body"]
```

thì mô hình phân biệt tốt hơn từ `ROC-AUC` $\approx$ `0.59` -> $\approx$ `0.708` gợi ý rằng các trường mở rộng khác có rủi ro gây nhiễu cho mô hình hiện tại (Ví dụ: `user-agent` Mozilla có thể xuất hiện ở các tập attack và normal)

![Chia tập dữ liệu](images/sv1_split2.png)

<div align="center">
    <i>Hình ảnh kết quả chia tập dữ liệu (normalized trên 3 trường chính)</i>
</div>



<div align="center">

![Huấn luyện mô hình 2](images/sv1_test_3h.png)

<i>Đánh giá thử nghiệm mô hình (Khi giữ lại 3 trường chính)</i>

</div>

<!-- 
***Mã nguồn***: 

```bash
characters = set()

for request in data["normalized_request"]:
    characters.update(request)

char_to_index = {
    "<PAD>": 0,
    "<UNK>": 1
}

char_to_index.update({
    character: index
    for index, character in enumerate(sorted(characters), start=2)
})
```
*Code: Tạo bảng từ điển* -->


