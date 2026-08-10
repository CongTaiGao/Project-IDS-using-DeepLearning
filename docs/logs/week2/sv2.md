
---
## *Tuần 2: Xử lý dữ liệu*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Tập dữ liệu xử lý: SR-BH20

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu:

Thực hiện mã hóa Char-level Indexing: chuyển các truy vấn dạng chuỗi (đã được SV1 chuẩn hóa tại `normalized_request`) thành vector số nguyên có độ dài cố định để làm đầu vào cho mạng CNN. Thống kê đặc điểm dữ liệu sau tiền xử lý (độ dài chuỗi, phân bố ký tự, tỷ lệ Benign/Attack).

---

## DANH MỤC

### 1. [Char-level Indexing](#encoding1)
### 2. [Thống kê độ dài chuỗi](#length2)
### 3. [Thống kê phân bố ký tự](#charfreq3)
### 4. [Thống kê tỷ lệ Benign/Attack](#ratio4)
### 5. [Sản phẩm bàn giao](#deliverable5)

---

<a id="encoding1"></a>
### 1. Char-level Indexing

Hàm `encode_char_level` dùng lại bộ từ điển `char_to_index` do SV1 xây dựng (mục "Từ điển ký tự" trong [sv1.md](sv1.md)) để ánh xạ từng ký tự trong `normalized_request` sang chỉ số nguyên:

- Nếu chuỗi dài hơn `max_len`: cắt bớt phần dư (giữ phần đầu chuỗi, gồm HTTP method/URI - phần thường chứa payload tấn công rõ ràng nhất).
- Nếu chuỗi ngắn hơn `max_len`: đệm `<PAD>` (index 0) ở cuối cho đủ độ dài.
- Ký tự nào không có trong từ điển: gán `<UNK>` (index 1).

***Mã nguồn***:

```python
def encode_char_level(text, char_to_index, max_len, unk_index=1, pad_index=0):
    indices = [char_to_index.get(character, unk_index) for character in text[:max_len]]
    indices += [pad_index] * (max_len - len(indices))
    return indices
```
*Code: Hàm mã hóa Char-level Indexing*

Trước khi chạy trên toàn bộ dữ liệu thật, hàm được kiểm tra (sanity check) độc lập bằng 3 trường hợp: đệm `<PAD>`, cắt bớt (truncation), và ký tự ngoài từ điển (`<UNK>`).

![Sanity check](images/sv2_sanity_check.png)

---

**Chọn `MAX_LEN` (độ dài cố định đầu ra):**

`MAX_LEN` được chọn dựa trên **percentile 95%** độ dài chuỗi thực tế trên tập dữ liệu đã làm sạch (không lấy độ dài lớn nhất tuyệt đối), sau đó làm tròn lên bội số của 8. Đây là **giá trị khởi điểm có cơ sở**, không phải hằng số cố định tuyệt đối - có thể tinh chỉnh qua thực nghiệm trên tập Validation ở các tuần sau (theo đúng nguyên tắc đã thống nhất trong Technical Note Chương 3).

**Lý do chọn percentile 95% thay vì max tuyệt đối:** một vài request bất thường (rất dài) có thể kéo `MAX_LEN` lên quá cao, làm phần lớn các mẫu còn lại phải đệm `<PAD>` quá nhiều - vừa lãng phí bộ nhớ/tính toán, vừa loãng tín hiệu thật trong chuỗi. Percentile 95% giữ lại phần lớn thông tin của đa số request trong khi chấp nhận cắt bớt một tỷ lệ nhỏ các request dài bất thường.

Kết quả thực nghiệm trên tập SR-BH20 sau cleaning (534.460 mẫu):

| Percentile | Độ dài (ký tự) |
| :---: | :---: |
| 50% | 503 |
| 90% | 732 |
| 95% | 794 |
| 99% | 913 |
| 100% (max) | 1.207 |

→ **MAX_LEN = 800** (794 làm tròn lên bội số 8) → **4,71%** số request bị cắt bớt phần cuối.

***Mã nguồn***:

```python
request_lengths = clean_data["normalized_request"].str.len()
length_percentiles = request_lengths.quantile([0.50, 0.90, 0.95, 0.99, 1.0])

MAX_LEN = int(np.ceil(length_percentiles[0.95] / 8) * 8)
truncated_ratio = request_lengths.gt(MAX_LEN).mean() * 100
```
*Code: Chọn MAX_LEN theo percentile 95% độ dài chuỗi*

![Chọn MAX_LEN](images/sv2_maxlen.png)

---

**Vector hóa toàn bộ dataset:**

Áp dụng `encode_char_level` cho toàn bộ `normalized_request`, lưu kết quả dạng ma trận NumPy dtype `int16` (đủ chứa index vì kích thước từ điển hiện tại là 69, nhỏ hơn nhiều so với giới hạn `int16` là 32.767) để giảm dung lượng so với `int64` mặc định.

Kích thước dataset sau mã hóa: **(534.460, 800)** tương ứng (N mẫu, MAX_LEN).

***Mã nguồn***:

```python
encoded_matrix = np.array(
    [encode_char_level(request, char_to_index, MAX_LEN) for request in clean_data["normalized_request"]],
    dtype=np.int16
)
```
*Code: Vector hóa toàn bộ dataset*

![Vector hóa dataset](images/sv2_encoded_shape.png)

--- 
<a id="length2"></a>
### 2. Thống kê độ dài chuỗi

| Thống kê | Giá trị |
| :--- | :---: |
| Số mẫu | 534.460 |
| Trung bình (mean) | 492,70 |
| Độ lệch chuẩn (std) | 191,06 |
| Nhỏ nhất (min) | 14 |
| 25% | 343 |
| 50% (median) | 503 |
| 75% | 630 |
| Lớn nhất (max) | 1.207 |

***Mã nguồn***:

```python
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.histplot(request_lengths, bins=60, ax=ax, color="#4C72B0")
ax.axvline(MAX_LEN, color="red", linestyle="--", label=f"MAX_LEN = {MAX_LEN}")
ax.set_title("Phân bố độ dài chuỗi normalized_request")
plt.show()
```
*Code: Vẽ biểu đồ phân bố độ dài chuỗi*

![Phân bố độ dài chuỗi](images/sv2_length_hist.png)

---
<a id="charfreq3"></a>
### 3. Thống kê phân bố ký tự

Số ký tự khác nhau xuất hiện trong dữ liệu sau cleaning: **67** (chưa tính 2 token dự phòng `<PAD>`, `<UNK>` → khớp với kích thước từ điển 69 mà SV1 đã xây dựng).

*Top 20 ký tự xuất hiện nhiều nhất:*

| Ký tự | Số lần xuất hiện | Tỷ lệ |
| :---: | :---: | :---: |
| e | 21.032.565 | 7,99% |
| o | 12.121.566 | 4,60% |
| a | 10.660.216 | 4,05% |
| t | 10.164.804 | 3,86% |
| c | 9.829.863 | 3,73% |
| f | 9.553.463 | 3,63% |
| 2 | 9.034.281 | 3,43% |
| 0 | 8.890.180 | 3,38% |
| 3 | 8.597.508 | 3,26% |
| d | 7.915.448 | 3,01% |
| ... | ... | ... |

Nhận xét: các ký tự chiếm tỷ trọng cao nhất là chữ cái phổ biến trong URL/User-Agent (`e`, `o`, `a`, `t`) và các chữ số/dấu `/` xuất hiện trong đường dẫn, version, timestamp - phù hợp với đặc trưng dữ liệu HTTP request đã được lowercase.

***Mã nguồn***:

```python
character_counter = Counter()
for request in clean_data["normalized_request"]:
    character_counter.update(request)

char_freq = pd.DataFrame(character_counter.items(), columns=["Ký tự", "Số lần xuất hiện"])
char_freq["Tỷ lệ"] = (char_freq["Số lần xuất hiện"] / char_freq["Số lần xuất hiện"].sum() * 100).round(2)
```
*Code: Thống kê tần suất ký tự*

![Phân bố ký tự](images/sv2_char_freq.png)

---
<a id="ratio4"></a>
### 4. Thống kê tỷ lệ Benign/Attack

Nhãn gốc của SR-BH20 là **đa nhãn (multilabel)** theo chuẩn CAPEC (cột `"000 - Normal"` và 13 cột loại tấn công khác do SV1 giữ lại). Để phục vụ huấn luyện Autoencoder one-class (chỉ học trên Benign) ở các tuần sau, SV2 quy về nhãn nhị phân:

- **Benign**: `"000 - Normal" == 1`
- **Attack**: bất kỳ cột nhãn tấn công nào khác `== 1`

| Nhãn | Số lượng | Tỷ lệ |
| :--- | :---: | :---: |
| Benign | 170.363 | 31,88% |
| Attack | 364.097 | 68,12% |
| Mâu thuẫn nhãn (Normal + Attack cùng lúc) | 0 | 0,00% |

Không phát hiện mẫu nào vừa gắn `"000 - Normal"` vừa gắn nhãn tấn công khác - dữ liệu nhãn sạch, không mâu thuẫn. Tập dữ liệu mất cân bằng nghiêng về Attack (~68%), cần lưu ý khi tách tập Train/Validation/Test ở tuần 3 (Train chỉ nên lấy từ phần Benign cho hướng Autoencoder one-class).

***Mã nguồn***:

```python
normal_column = "000 - Normal"
attack_columns = [column for column in label_columns if column != normal_column]

is_attack = clean_data[attack_columns].sum(axis=1).gt(0)
is_benign = clean_data[normal_column].eq(1) & ~is_attack
binary_label = is_attack.astype("int8")  # 0 = Benign, 1 = Attack
```
*Code: Gán nhãn nhị phân Benign/Attack*

![Tỷ lệ Benign/Attack](images/sv2_benign_attack.png)

---
<a id="deliverable5"></a>
### 5. Sản phẩm bàn giao

Dataset Char-level đã mã hóa và từ điển ký tự được lưu cục bộ (không commit lên git vì dung lượng lớn, xem `.gitignore` - `datasets/processed/`) tại `datasets/processed/`, gồm:

| File | Nội dung |
| :--- | :--- |
| `char_level_dataset.npz` | `X` (534.460 × 800, int16 - dữ liệu Char-level đã mã hóa), `y_binary` (nhãn Benign/Attack), `y_multilabel` (14 cột nhãn CAPEC gốc), `max_len` |
| `char_to_index.json` | Từ điển ký tự do SV1 xây dựng, dùng lại khi load model/inference sau này |

***Mã nguồn***:

```python
np.savez_compressed(
    os.path.join(processed_dir, "char_level_dataset.npz"),
    X=encoded_matrix,
    y_binary=binary_label.to_numpy(),
    y_multilabel=clean_data[label_columns].to_numpy(dtype="int8"),
    max_len=np.array([MAX_LEN]),
)
with open(os.path.join(processed_dir, "char_to_index.json"), "w", encoding="utf-8") as f:
    json.dump(char_to_index, f, ensure_ascii=False, indent=2)
```
*Code: Lưu dataset Char-level và từ điển ký tự*

**Lưu ý:** toàn bộ số liệu trong log này (kích thước dataset, phân vị độ dài, MAX_LEN, phân bố ký tự, tỷ lệ Benign/Attack) đã được chạy thử và xác nhận khớp trên chính file `SR-BH 2020.zip` hiện có trong `datasets/`.
