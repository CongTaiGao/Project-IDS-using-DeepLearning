
---
## *Tuần 3: Xây dựng dataloader & mô hình 1d-CNN-AE*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái

---

### Mục tiêu:

Lập trình Standard 1D-CNN-AE đơn tỷ lệ + MSE Loss thuần làm baseline kỹ thuật. Cập nhật dataloader chia tập Train / Validation / Test độc lập

---

## DANH MỤC

### 1. [Dataloader](#normalize1)
### 2. [Mô hình 1d-CNN-AE và huấn luyện trên MSE](#cleaning2)
### 3. [Kết quả đánh giá sơ khai](#vocab3)


---

<a id="normalize1"></a>
### 1. Dataloader

Tổng số mẫu ban đầu sau tiền xử lý: 534.460 (Normal: 170.363 / Attack: 364.097)

- Dataloader sẽ lấy đầu vào tập mảng các chuỗi dữ liệu numpy .npz

- Gọp tất cả các mẫu có chung 1 request thành các nhóm

    -  

-


![Chia tập dữ liệu](images/sv1_data_split.png)

<div align="center">
    <i>Hình ảnh kết quả chia tập dữ liệu</i>
</div>

***Mã nguồn***: 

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

*Code: Ghép các trường cần thiết trong request*


---
<a id="cleaning2"></a>
### 2.Kết quả thống kê làm sạch dữ liệu
- Trong SR-BH20 (data_capec_multilabel.csv): có tất cả 907.815 dòng bản ghi được lưu vào
- Các truy vấn có dữ liệu trùng là: 372.758 + 595 (41.06 + 0.07%)
- Những dữ liệu truy vấn có dữ liệu trùng có thể khiến mô hình khó phân biệt được tấn công thật hay bình thường đặc biệt là nhãn xuất hiện ở cả hai (Beign và Attack)
- 2 Dữ liệu bị NULL chủ yếu trong tập có 2 bản ghi ở dòng (14412) và (163886) chứa khoảng trống rỗng xuống dòng


![Lỗi dữ liệu](images/sv1_dulieuNull.png)

*Hình ảnh dữ liệu rõng tại hàng 14412*

![Bảng thong ke lam sach](images/sv1_locdulieu.png)
*Hình ảnh output sau chạy chuẩn hóa và làm sạch*


***Mã nguồn***: 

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
        column.str.normalize("NFKC")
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
*Code: Loại bỏ các bản ghi trùng lặp*

---
<a id="vocab3"></a>
### 3.Từ điển ký tự

Bảng từ điển được dùng trong việc ánh xạ các ký tự đầu với con số index tương ứng trong bảng từ điển nhằm đưa vào lớp embedding chuyển hóa  thành các vector đa chiều cho mô hình CNN.

**Trong đó:**

- \<PAD>: Là "Padding" dùng để tạo phần đệm ở phần cuối nếu chuỗi độ dài nhỏ hơn kích thước đã quy định nhằm chuẩn hóa về cùng 1 độ dài đầu vào
- \<UNK>: Là "Unknown" Các ký tự nằm ngoài danh sách các ký tự đã định trong từ điển sẽ được quy định là ký tự này


![Bang ky tu](images/sv1_vocab_tudien.png)

*Hình ảnh 20 mục trong bảng từ điển*

- Thống kê phân loại nhóm ký tự

| Nhóm ký tự | Số lượng | Danh sách Index | Mô tả |
| :--- | :---: | :---: | :--- |
| **Reserved Tokens** | 2 | `0`, `1` | Token dự phòng: `<PAD>` (0) và `<UNK>` (1) |
| **Chữ cái thường (a-z)** | 26 | `40` – `65` | Các ký tự chữ cái tiếng Anh từ `a` đến `z` |
| **Chữ số (0-9)** | 10 | `18` – `27` | Các ký tự số từ `0` đến `9` |
| **Ký tự đặc biệt & Dấu câu** | 34 | `2`–`17`, `28`–`39`, `66`–`71` | Khoảng trắng, ký tự mã hóa URL, toán tử, ký tự đặc biệt (`ñ`, ``) |

- Bảng Chi tiết Bộ từ điển Ký tự

| Index | Token | Index | Token | Index | Token | Index | Token |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `<PAD>` | **18** | `0` | **36** | `\` | **54** | `o` |
| **1** | `<UNK>` | **19** | `1` | **37** | `]` | **55** | `p` |
| **2** | ` ` *(space)* | **20** | `2` | **38** | `_` | **56** | `q` |
| **3** | `!` | **21** | `3` | **39** | `` ` `` | **57** | `r` |
| **4** | `"` | **22** | `4` | **40** | `a` | **58** | `s` |
| **5** | `#` | **23** | `5` | **41** | `b` | **59** | `t` |
| **6** | `$` | **24** | `6` | **42** | `c` | **60** | `u` |
| **7** | `%` | **25** | `7` | **43** | `d` | **61** | `v` |
| **8** | `&` | **26** | `8` | **44** | `e` | **62** | `w` |
| **9** | `'` | **27** | `9` | **45** | `f` | **63** | `x` |
| **10** | `(` | **28** | `:` | **46** | `g` | **64** | `y` |
| **11** | `)` | **29** | `;` | **47** | `h` | **65** | `z` |
| **12** | `*` | **30** | `<` | **48** | `i` | **66** | `{` |
| **13** | `+` | **31** | `=` | **49** | `j` | **67** | `\|` |
| **14** | `,` | **32** | `>` | **50** | `k` | **68** | `}` |
| **15** | `-` | **33** | `?` | **51** | `l` | **69** | `~` |
| **16** | `.` | **34** | `@` | **52** | `m` | **70** | `ñ` |
| **17** | `/` | **35** | `[` | **53** | `n` | **71** | `` |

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
*Code: Tạo bảng từ điển*


