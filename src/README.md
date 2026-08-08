
---
## *Tuần 2: Xử lý dữ liệu*

Tập dữ liệu xử lý: SR-BH20

---


### Chuẩn hóa dữ liệu
***Format chuẩn hóa***: *<HTTP_METHOD> <REQUEST_URI> <HTTP_PROTOCOL> user_agent=<USER_AGENT> referer=<REFERER> host=<HOST> origin=<ORIGIN> cookie=<COOKIE> content_type=<CONTENT_TYPE> accept=<ACCEPT> accept_language=<ACCEPT_LANGUAGE> accept_encoding=<ACCEPT_ENCODING> do_not_track=<DO_NOT_TRACK> connection=<CONNECTION> body=<REQUEST_BODY>*

![alt text](../docs/images/Preprocess/image-1.png)

---

### Tử điển ký tự

![alt text](../docs/images/Preprocess/image-2.png)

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


