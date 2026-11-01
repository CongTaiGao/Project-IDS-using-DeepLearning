# Tuần 13 (SV2) — `demo.py`: chấm nhanh một request bằng MSLG-CAE · BẢN NHÁP

> **Trạng thái: bản nháp trên nhánh `test`.** Kế hoạch dòng Tuần 14 (26/10 – 1/11/2026), phần SV2: *"Lập trình script suy luận nhanh CLI (demo.py) load checkpoint để test trực tiếp chuỗi URL trên Terminal. Sản phẩm: demo.py, README.md hướng dẫn chạy code."*

## Script làm gì

1. Nạp checkpoint MSLG-CAE (cấu hình C3: cổng nhân + L_con + L_sparse, trần 30 epoch) của **split 1** (seed 986923).
2. Chuẩn hoá request giống bước làm sạch của notebook (`prep_web`): NFKC, ký tự điều khiển thành khoảng trắng, gộp khoảng trắng, chữ thường. Nếu chỉ gõ đường dẫn thì tự thêm `GET … HTTP/1.1`.
3. Mã hoá ký tự bằng từ điển lưu trong checkpoint (học từ Train benign của split 1), cắt hoặc đệm về 216 ký tự.
4. Tính điểm bất thường đúng như lượt chính thức (`ce_scores`: trung bình luỹ thừa 1,25 của 10% lỗi tái tạo lớn nhất, nhiệt độ 2, nhân với (độ dài/216)^0,5).
5. So với ngưỡng **T\* = 0,056552**, là ngưỡng chọn trên Validation của split 1 (F1 lớn nhất với FPR ≤ 10%), đọc từ `results_w11_GK_02/five_seed_results.csv`.
6. Tô màu từng ký tự theo lỗi tái tạo: **nền vàng** khi lỗi ≥ 0,5, **nền đỏ** khi lỗi ≥ 2. Liệt kê thêm các ký tự có lỗi cao nhất.

Mạng (`LatentFeatureGate`, `MS1DCNNAE`) và hàm chấm điểm (`char_ce_tokens`, `ce_scores`) được chép nguyên văn từ `src/notebook.ipynb`, nên script chạy độc lập, chỉ cần PyTorch.

## Cách chạy

Chạy từ **thư mục gốc repo, ở nhánh `main`**, vì nhánh này có `models/` và `docs/logs/week11/`. Có thể chép `demo.py` sang `main`, hoặc đặt biến `IDS_ROOT` trỏ tới checkout `main`. Cũng có thể truyền đường dẫn trực tiếp bằng `--checkpoint` và `--ket_qua`.

```bash
python src/snapshots/week13/sv2/demo.py --mau
python src/snapshots/week13/sv2/demo.py "GET /blog/index.php?s=1' union select 1-- HTTP/1.1"
python src/snapshots/week13/sv2/demo.py
python src/snapshots/week13/sv2/demo.py --tep danh_sach_request.txt
```

Lệnh thứ hai chấm một request. Lệnh thứ ba vào chế độ hỏi đáp: gõ từng request, Enter trống để thoát. Lệnh cuối chấm mỗi dòng của file là một request.

| Tham số | Ý nghĩa |
| :--- | :--- |
| `--mau` | Chạy 7 ví dụ lấy từ tập Test của split 1, có in kèm nhãn gốc |
| `--nguong 0.05` | Tự đặt ngưỡng thay cho T\* |
| `--top 8` | Số ký tự có lỗi cao nhất được liệt kê (0 để tắt) |
| `--khong_mau` | Tắt tô màu |
| `--checkpoint`, `--ket_qua` | Dùng checkpoint hoặc file kết quả khác |

**Lưu ý với Git Bash trên Windows:** một tham số bắt đầu bằng `/` (ví dụ `/wp-login.php`) sẽ bị Git Bash đổi thành đường dẫn ổ đĩa (`C:/Program Files/Git/wp-login.php`). Có ba cách tránh: gõ đủ `"GET /wp-login.php HTTP/1.1"`, chạy bằng PowerShell, hoặc thêm `MSYS_NO_PATHCONV=1` trước lệnh.

## Kiểm tra đã làm (1/11/2026)

Chạy lại toàn bộ tập Test của split 1 (52.512 request), dựng bằng chính các hàm `prep_web` và `split_web` của notebook. Sau đó so với điểm thô của MSLG-CAE trong lượt GK_02:

| Hạng mục | Kết quả |
| :--- | :--- |
| Từ điển và ID mẫu Test | Khớp tuyệt đối với checkpoint và `raw_scores_split1_MSLG-CAE.npz` |
| Tiền xử lý của demo áp lên chuỗi đã làm sạch của notebook (Train, Val, Test: 164.555 chuỗi) | **0 chuỗi bị đổi** |
| Điểm của demo so với điểm thô GK_02 | Lệch tuyệt đối lớn nhất 0,0013, trung bình 0,0001 (lệch tương đối tối đa 0,2%) |
| Số request đổi phía so với ngưỡng | **2 / 52.512** |
| Recall / FPR trên Test tại T\* | 0,956325 / 0,101222. Bảng chính thức ghi 0,956375 / 0,101222 |

Phần lệch nhỏ nhiều khả năng do lượt chính thức chạy trên GPU còn demo chạy trên CPU (thứ tự cộng số thực và độ chính xác phép tích chập khác nhau). Đây là giả thuyết, chưa kiểm chứng.

Lần kiểm tra đầu tiên phát hiện một lỗi: demo đã tự thêm `GET` vào 523 request dùng phương thức lạ như `copy`, `lock`, `track`. Nguyên nhân là SR-BH có các phương thức WebDAV và phương thức không chuẩn. Lỗi đã sửa: giờ demo coi từ đầu tiên toàn chữ cái là phương thức.

## Kết quả của 7 ví dụ (`--mau`)

| Request (rút gọn) | Nhãn gốc | Điểm / T\* | Demo kết luận |
| :--- | :--- | ---: | :--- |
| `get /blog/wp-includes/js/wp-embed.min.7z.js` | Normal | 0,33 | bình thường |
| `get /blog/index.php/0w45pz4p/amet-et-.../embed` | Normal | 0,35 | bình thường |
| `get /blog/index.php/search%25%27++--+/internet/feed` | SQL Injection | 17,23 | **bất thường** |
| `get /blog/wp-login.php?loggedout=true%0acat+%2fetc%2fpasswd%0a` | OS Command Injection | 9,50 | **bất thường** |
| `get /blog/any%0aset-cookie%3a+tamper%3d…?rsd` | HTTP Response Splitting | 11,85 | **bất thường** |
| `get /blog/wp-includes/js%27/shortcode.min.js?ver=4.9.5` | SQL Injection | 0,65 | bình thường (**bỏ sót**) |
| `get /blog%7c%7ccat+%2fetc%2fpasswd/index.php/search/context` | **Normal** | 1,48 | bất thường (báo nhầm theo nhãn) |

Hai điều demo cho thấy rõ:

- **Ví dụ bị bỏ sót** chỉ khác request bình thường đúng một ký tự mã hoá `%27`. Phần còn lại của chuỗi tái tạo tốt nên điểm thấp. Đây là khuôn mẫu bỏ sót đã ghi ở mục 4.4.3 của báo cáo.
- **Ví dụ cuối mang nhãn Normal dù chứa `||cat /etc/passwd`.** Đây đúng là ví dụ mà bài X-WAD (arXiv 2608.27172, 2026) dùng để chỉ ra lỗi nhãn của SR-BH. Các ký tự có lỗi cao nhất lại *không* nằm ở phần payload: mô hình đã học phần này như dữ liệu bình thường, vì lớp Normal chứa rất nhiều payload loại này (mục 4.4.4).

## Giới hạn

- Mô hình chỉ học request của **một máy chủ WordPress** trong SR-BH. Một URL bình thường nhưng tự gõ, ví dụ `/blog/index.php/2020/04/04/hello-world/`, cũng có điểm 9,8 lần ngưỡng. Demo không phải bộ lọc dùng chung cho website khác.
- Demo chỉ đọc dòng yêu cầu (phương thức, đích, phiên bản) và 216 ký tự đầu. Header và body không được dùng.
- Ký tự ngoài từ điển (ví dụ `<`, `>`, `:` ở split 1) được đổi thành `<UNK>` và có lỗi tái tạo rất cao. Demo in danh sách các ký tự này để người dùng biết.
- Ngưỡng là của split 1, tương ứng FPR khoảng 10% trên Validation. Khi chạy thật cần chọn lại ngưỡng theo mức báo nhầm chấp nhận được (xem mục 4.4.2).
