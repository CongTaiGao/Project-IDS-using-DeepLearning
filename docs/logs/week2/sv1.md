
> **⚠ ĐÍNH CHÍNH SỐ LIỆU (cập nhật 08/09/2026).** Log này ban đầu ghi số của bản chuẩn hóa **14 trường** (gộp cả `user_agent`, `referer`, `cookie`, `body`...). Từ Tuần 3, nhóm đã chuyển sang bản **3 trường** `method / URI / protocol` sau khi thực nghiệm cho thấy các header mở rộng gây nhiễu (ROC-AUC ≈ 0,59 → ≈ 0,708 — xem [week3/sv1.md](../week3/sv1.md) mục 3). Toàn bộ số liệu dưới đây **đã được tính lại** trên bản 3 trường đang dùng thật; số của bản 14 trường ghi trong ngoặc để đối chiếu.
>
> | Chỉ tiêu | Bản 14 trường (cũ) | **Bản 3 trường (đang dùng)** |
> | :--- | :---: | :---: |
> | Số mẫu sau cleaning | 534.460 | **349.925** |
> | MAX_LEN | 800 | **216** |
> | Kích thước từ điển | 69 | **68** |
> | Tỷ lệ Benign / Attack | 31,88% / 68,12% | **24,32% / 75,68%** |

---

---
## *Tuần 2: Xử lý dữ liệu*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Tập dữ liệu xử lý: SR-BH20

Thực hiện SV1: Cao Thông Thái

---

### Mục tiêu:

Xây dựng pipeline tiền xử lý dữ liệu truy vấn Web/HTTP: làm sạch log, loại bỏ request lỗi hoặc nhiễu, chuẩn hóa chuỗi đầu vào và xây dựng bộ từ điển ký tự 

---

## DANH MỤC

### 1. [Chuẩn hóa dữ liệu](#normalize1)
### 2. [Kết quả làm sạch dữ liệu](#cleaning2)
### 3. [Từ điển ký tự](#vocab3)


---

<a id="normalize1"></a>
### 1.Chuẩn hóa dữ liệu
***Format chuẩn hóa (bản đang dùng — 3 trường)***: *<HTTP_METHOD> <REQUEST_URI> <HTTP_PROTOCOL>*

*Format ban đầu (bản 14 trường, đã thay thế): <HTTP_METHOD> <REQUEST_URI> <HTTP_PROTOCOL> user_agent=<USER_AGENT> referer=<REFERER> host=<HOST> origin=<ORIGIN> cookie=<COOKIE> content_type=<CONTENT_TYPE> accept=<ACCEPT> accept_language=<ACCEPT_LANGUAGE> accept_encoding=<ACCEPT_ENCODING> do_not_track=<DO_NOT_TRACK> connection=<CONNECTION> body=<REQUEST_BODY>*

***Trong đó***: 

- Các trường dữ liệu metadata thuộc lưu lượng Network (như ip src, dst, port) hoặc phản hồi (404, 500, 200) đều bị loại bỏ để tập trung vào truy vấn web, giảm nguy cơ nhiễu và data leakage đặc biệt đối với mô hình CNN
- Trường dữ liệu host sẽ được loại bỏ do đều cùng 1 nơi "test-site.com"
- Các ký tự đều chuyển sang dạng lowercase để tối ưu số lượng phần "từ điển ký tự" 
- Trường user-agent tuy dài và đôi lúc có thể bị làm fake nhưng cũng đáng cân nhắc vì chứa các bot quét như Nmap

*Dưới đây là kết quả 5 mẫu dữ liệu ban đầu được chuẩn hóa*

| source_record_id | normalized_request | 
| :---: | :---: |
| 1 | get / http/1.1 user_agent=mozilla/5.0 (macintosh; intel mac os x 10_10_3) applewebkit/537.36 (khtml, like gecko) chrome/44.0.2403.130 safari/537.36 accept=*/* accept_encoding=gzip, deflate connection=keep-alive|
| 2 | get /blog/index.php/2020/04/04/voluptatum-reprehenderit-maiores-ab-sequi-quaerat/ http/1.1 user_agent=mozilla/5.0 (macintosh; intel mac os x 10.6; rv:36.0) gecko/20100101 firefox/36.0 accept=*/* accept_encoding=gzip, deflate connection=keep-alive |
| 3 | get /blog/xmlrpc.php?rsd http/1.1 user_agent=mozilla/4.0 (compatible; msie 6.0; windows nt 5.1; wow64; trident/4.0; slcc2; .net clr 2.0.50727; .net clr 3.5.30729; .net clr 3.0.30729; .net4.0c; .net4.0e) accept=*/* accept_encoding=gzip, deflate connection=keep-alive |
| 4 | get / http/1.1 user_agent=mozilla/5.0 (linux; android 4.2.2; sm-t110 build/jdq39) applewebkit/537.36 (khtml, like gecko) chrome/45.0.2454.84 safari/537.36 accept=*/* accept_encoding=gzip, deflate connection=keep-alive |
| 5 | get /blog/index.php/2020/04/04/nihil-tenetur-et-ad-in-dolores/ http/1.1 user_agent=mozilla/5.0 (macintosh; intel mac os x 10_10_2) applewebkit/537.36 (khtml, like gecko) chrome/44.0.2403.125 safari/537.36 accept=*/* accept_encoding=gzip, deflate connection=keep-alive |

![Chuan hoa du lieu](images/sv1_chuanhoa.png)
*Hình ảnh output sau khi chuẩn hóa*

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
- Các truy vấn có dữ liệu trùng là: 555.520 + 2.368 (61.19 + 0.26%) — *bản 14 trường trước đây: 372.758 + 595 (41,06 + 0,07%)*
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
| **Chữ cái thường (a-z)** | 26 | `38` – `63` | Các ký tự chữ cái tiếng Anh từ `a` đến `z` |
| **Chữ số (0-9)** | 10 | `17` – `26` | Các ký tự số từ `0` đến `9` |
| **Ký tự đặc biệt & Dấu câu** | 30 | rải rác `2`–`67` | Khoảng trắng, ký tự mã hóa URL, toán tử, ký tự đặc biệt |

**Tổng kích thước từ điển: 68** (bản 14 trường trước đây là 69 — nhiều hơn vì các header mở rộng chứa thêm ký tự lạ).

*Lưu ý: bảng chi tiết bên dưới là của bản 14 trường (index chạy tới 71), giữ lại để đối chiếu; từ điển đang dùng thật có 68 mục, sinh lại tự động từ `notebook.ipynb`.*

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


