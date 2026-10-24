# Tuần 12 (SV2) — Phân tích mẫu đoán sai · BẢN LÀM TRƯỚC

> **Trạng thái: bản nháp trên nhánh `test`, chưa phải bản chốt.** Làm trước hai tuần so với kế hoạch.
> Điểm thô dùng ở đây là của **lượt chạy trước** (bản `v0.2`), vì lượt 9/10 chưa có điểm thô từng mẫu. Với MSLG-CAE hai lượt gần như trùng (AUROC 0,9838 và 0,9837). Khi SV1 gửi điểm thô mới, đổi biến `DIEM_THO` rồi chạy lại.

**Kế hoạch Tuần 12, phần SV2:** *"Trích xuất các mẫu False Positive / False Negative, phân tích nguyên nhân mô hình đoán sai để đưa vào nhận xét."*

| File | Nội dung |
| :--- | :--- |
| `sv2_phan_tich_fp_fn.py` | Chốt ngưỡng, trích FP/FN, phân tích theo loại tấn công, theo nhóm nhãn, theo khuôn mẫu |
| `sv2_kiem_tra_nhan_csv_goc.py` | Kiểm tra nhãn Normal trên file CSV gốc của bộ dữ liệu |
| `sv2_ve_bieu_do.py` | Vẽ 3 hình trong `images/` |
| `ket_qua/mau_fp_fn_split1.csv` | Danh sách FP và FN của MSLG-CAE ở split 1, kèm request đã giải mã |
| `ket_qua/*.json` | Mọi con số trong file này |

Cách chạy: cần checkout nhánh `main` đã có `datasets/processed/` — chép thư mục này vào `src/snapshots/week12/sv2/` của checkout đó, hoặc đặt biến môi trường `IDS_ROOT`.

### Cập nhật 20/10: mô hình đối chứng (SOTA) và chạy lại FP/FN trên lượt GK_01, GK_02

| File | Nội dung |
| :--- | :--- |
| `sv2_sota_mo_hinh.py` | Deep SVDD (Ruff 2018), MemAE (Gong 2019); NeuTraL AD gọi từ file riêng. chuyển sang chuỗi ký tự, khung CNN-AE của nhóm. Hàm `chay_sota(...)` trả điểm thô cùng định dạng các mô hình khác để chèn vào vòng lặp 5 split của notebook. Bộ nhớ MemAE chép nguyên văn code chính thức (MIT). Mọi điểm khác paper ghi trong `KHAC_VOI_PAPER` |
| `sv2_neutral_ad.py` | NeuTraL AD (Qiu 2021, ICML) cho chuỗi ký tự: mạng và loss DCL chép nguyên văn code chính thức (**AGPL-3.0**, để file riêng), đầu vào one-hot, cấu hình Epilepsy của paper. Gọi qua `chay_sota("NeuTraL AD", ...)` |
| `ket_qua/sota_chay_thu_NeuTraLAD.json` | Chạy thử NeuTraL AD trên CPU (3.000 mẫu, 4 epoch), chỉ kiểm tra code |
| `sv2_sota_chay_thu.py` | Chạy thử hai mô hình trên SR-BH với tiền xử lý đọc thẳng từ `src/notebook.ipynb` (quy mô rút gọn, chỉ để kiểm tra code) |
| `ket_qua/sota_chay_thu.json` | Kết quả lượt chạy thử |
| `ket_qua/phan_tich_fp_fn_results_w11_GK_02.json`, `ket_qua/mau_fp_fn_split1_results_w11_GK_02.csv` | Phân tích FP/FN trên lượt **GK_02** (bảng RQ1 chính thức, trần 30): `python src/snapshots/week12/sv2/sv2_phan_tich_fp_fn.py docs/logs/week11/results/sv1_results/results_w11_GK_02` |
| `ket_qua/phan_tich_fp_fn_results_w11_GK_01.json`, `ket_qua/mau_fp_fn_split1_results_w11_GK_01.csv` | Cùng phân tích trên lượt GK_01 (MSLG-CAE trần 50), để đối chiếu |

Chi tiết và số liệu: `docs/logs/week12/sv2.md` mục 5 và 6 (nhánh `main`).

### Cập nhật 24/10: NeuTraL AD suy biến, chạy lại biến thể "mul" trên Colab

Lượt GPU của SV1 (cấu hình Epilepsy, "residual") suy biến ở cả 5 split: val loss benign 0,4507 từ epoch 1–2, đúng bằng đáy lý thuyết của DCL (12 view, nhiệt độ 0,2), và 83–87% mẫu tấn công trên Test cũng có điểm sát đáy. Giả thuyết (chưa kiểm chứng) và cấu hình mới ghi ở đầu `sv2_neutral_ad.py`.

| File | Nội dung |
| :--- | :--- |
| `sv2_neutral_ad.py` | Thêm `NEUTRAL_CFG_MUL` (nguyên `config_characters.yml` của paper), `day_ly_thuyet_dcl`, `chan_doan_phu_thuoc_dau_vao` |
| `sv2_sota_mo_hinh.py` | `chay_sota("NeuTraL AD (mul)", ...)` |
| `sv2_sota_colab.py` | Chạy 5 split: kiểm tra ID mẫu Validation/Test khớp lượt GPU của SV1 (`ids_chuan.npz`), ghi từng split ngay khi xong, chạy lại thì bỏ qua split đã có; cột `sota_results.csv` giống lượt của SV1 |
| `sv2_neutral_mul_colab.ipynb` | Notebook Colab: kiểm tra nhanh 2 epoch → chạy chính thức → nén kết quả |

Gói tải lên Drive (`colab_neutral_mul.zip`: 4 file .py ở trên, `notebook.ipynb` của `main`, `SR-BH 2020.zip`, `ids_chuan.npz`) không đưa vào repo. Đã chạy thử trên CPU (512 mẫu, 1 epoch, đủ 5 split): ID và nhãn khớp cả 5 split, chạy lại bỏ qua split đã xong đúng.

---

## Phát hiện chính: lớp "Normal" của SR-BH 2020 chứa rất nhiều payload tấn công

Khi đọc các mẫu False Positive, SV2 thấy nhiều request **mang nhãn Normal** nhưng chứa payload tấn công rõ ràng ngay trong URL:

```
get /blog/wp-includes'&cat /etc/passwd&'/js/mediaelement http/1.1
get /blog/index.php&cat /etc/passwd&/search/cell/feed http/1.1
get /https://8501779237819759495.owasp.org/index.php/.../feed http/1.1
```

Đo trên **file CSV gốc** của bộ dữ liệu (chưa qua tiền xử lý của nhóm), bằng một bộ biểu thức chính quy thận trọng:

| | Con số |
| :--- | :--- |
| Request nhãn Normal có payload trong URL | **62.960 / 525.195 (12,0%)** |
| Sau khi khử trùng lặp như pipeline của nhóm | **42.718 / 84.871 URL duy nhất (50,3%)** |
| Mã trả về của nhóm này | 98% là 404 |
| User-agent | 97% đến từ cùng một user-agent |
| Cùng payload `/etc/passwd` trong URL | **27.512 request nhãn Normal, 9.865 nhãn Attack** |

Ba điều rút ra:

1. **Hiện tượng có sẵn trong bộ dữ liệu, không do pipeline của nhóm tạo ra.** Tỉ lệ nhảy từ 12% lên 50% sau khi khử trùng lặp vì request duyệt web bình thường lặp lại rất nhiều (gộp lại còn ít), còn payload do máy quét sinh ra thì cái nào cũng khác nhau.
2. **Nhãn không nhất quán với nội dung:** `../../../../etc/passwd` mang nhãn Normal trong khi `/etc/passwd` mang nhãn Attack. Theo bài báo gốc, nhãn lấy từ ModSecurity chạy ở chế độ chỉ phát hiện rồi được rà soát lại; nhiều khả năng đây là các request mà ModSecurity bỏ sót. (Suy luận, bài báo không mô tả chi tiết quy tắc gán nhãn.)
3. **Con số 50% là cận dưới.** Bộ chữ ký bỏ sót payload bị làm rối, ví dụ `&cat$jj $jj/etc$jj/passwd&` vẫn bị xếp vào nhóm "URL sạch".

Hệ quả trực tiếp: **tập Train "chỉ gồm lành tính" có 50,2% là request mang payload tấn công.** Autoencoder học tái tạo chúng như dữ liệu bình thường.

---

## Mô hình xử lý từng nhóm thế nào

Tỉ lệ bị báo là tấn công trên tập Test (mean 5 split, T\* = F1 lớn nhất với FPR ≤ 10%):

![Tỉ lệ bị báo theo nhóm](images/sv2_week12_nhom_nhan.png)

| Nhóm | Số mẫu Test | MSLG-CAE | LSTM-AE | Isolation Forest |
| :--- | ---: | :---: | :---: | :---: |
| Normal, URL sạch | ≈ 6.388 | 16,5% | 18,1% | 17,3% |
| **Normal, URL có payload** | ≈ 6.376 | **3,4%** | 2,1% | 2,6% |
| Attack, URL có payload | ≈ 20.725 | 97,7% | 96,1% | 94,8% |
| Attack, URL không có payload | ≈ 18.999 | 95,8% | 96,1% | 94,6% |

- **Cả ba mô hình học theo nhãn, không theo payload.** Request Normal có payload gần như không bị báo (2–3%), trong khi request Attack có payload bị báo 95–98%. Mô hình đã học được ranh giới mà bộ dữ liệu vẽ ra, tức phân biệt *payload mà ModSecurity bắt được* với *payload mà nó bỏ sót*.
- **Báo động giả thật sự cao hơn con số danh nghĩa:** FPR chung là 10%, nhưng trên nhóm Normal có URL sạch là 16,5%, vì nhóm Normal-có-payload (một nửa lớp Normal) kéo trung bình xuống. Trong số FP của MSLG-CAE, 82,7% là request có URL sạch.
- **AUROC phụ thuộc vào việc tin nhãn tới đâu** (MSLG-CAE):

| Cách tính | AUROC |
| :--- | :---: |
| Nhãn gốc của bộ dữ liệu | 0,9838 |
| Bỏ nhóm Normal-có-payload khỏi tập Test | 0,9742 |
| Coi Normal-có-payload là tấn công | 0,8889 |

![AUROC và mẫu khó](images/sv2_week12_auroc_va_mau_kho.png)

**Điều này KHÔNG có nghĩa kết quả của nhóm sai.** Mọi mô hình và baseline được đánh giá trên cùng một bộ nhãn nên phép so sánh giữa chúng vẫn hợp lệ. Nhưng nó giới hạn cách diễn giải: con số đo *khả năng tái hiện nhãn của SR-BH*, chưa phải *khả năng phát hiện tấn công nói chung*. Đây là nội dung bắt buộc phải có trong phần giới hạn của Chương 4 và 5.

---

## False Negative: mô hình bỏ sót loại tấn công nào

MSLG-CAE mỗi split có trung bình **1.272 ± 62 FP** và **1.262 ± 203 FN** (trên khoảng 52.500 mẫu Test).

![Recall theo loại tấn công](images/sv2_week12_recall_theo_loai.png)

| Loại tấn công (CAPEC) | Số mẫu Test | MSLG-CAE | LSTM-AE | CNN-AE | Isolation Forest |
| :--- | ---: | :---: | :---: | :---: | :---: |
| 88 - OS Command Injection | ≈ 493 | **0,775** | 0,833 | 0,600 | 0,697 |
| 16 - Dictionary-based Password Attack | ≈ 23 | 0,829 | 0,854 | 0,937 | 0,947 |
| 272 - Protocol Manipulation | ≈ 583 | 0,854 | 0,811 | 0,613 | 0,631 |
| 126 - Path Traversal | ≈ 1.847 | **0,926** | 0,798 | 0,571 | 0,480 |
| 66 - SQL Injection | ≈ 26.685 | 0,963 | 0,961 | 0,838 | 0,967 |
| Sáu loại còn lại | | ≥ 0,983 | | | |

- **Khó nhất là OS Command Injection (Recall 0,775).** Khớp với phát hiện ở trên: payload lệnh hệ điều hành (`cat /etc/passwd`, `sleep`) chính là loại xuất hiện nhiều nhất trong lớp Normal, nên mô hình đã học coi chúng là bình thường.
- **MSLG-CAE vượt trội ở Path Traversal** (0,926 so với 0,798 của LSTM-AE và 0,48–0,57 của hai mô hình còn lại).
- **FN thường là request ngắn với payload rất nhỏ:** độ dài trung vị của FN là 84 ký tự so với 113 của TP. Khuôn mẫu hay gặp nhất là URL ảnh bình thường gắn thêm một hai ký tự mã hoá ở cuối (`.../<uuid>.jpg%27`) — phần lớn chuỗi vẫn tái tạo tốt nên sai số tổng thể thấp.
- **Lỗi không tập trung:** 908 FN của split 1 rải trên 728 khuôn, 10 khuôn đầu chỉ chiếm 7,2%; với FP là 1.140 khuôn, 10 khuôn đầu chiếm 4,2%. Không có một vài khuôn mẫu nào để vá bằng luật.

## MSLG-CAE và LSTM-AE sai ở những mẫu khác nhau

Trung bình mỗi split, trong 1.262 mẫu MSLG-CAE bỏ sót:

| | Số mẫu |
| :--- | ---: |
| Cả ba mô hình học sâu cùng bỏ sót | 360 |
| LSTM-AE bắt được | 842 |
| Ngược lại: LSTM-AE bỏ sót mà MSLG-CAE bắt được | 1.135 |

Hai mô hình ngang nhau về tổng thể (RQ1: hoà) nhưng **bù nhau ở từng mẫu**: hai phần ba số mẫu MSLG-CAE bỏ sót thì LSTM-AE bắt được, và ngược lại. Kết hợp hai mô hình là một hướng phát triển có cơ sở để nêu trong Chương 5.

---

## Giới hạn của phân tích này

- "Payload" nhận diện bằng biểu thức chính quy do SV2 tự viết, là ước lượng theo chữ ký. Nó bỏ sót payload bị làm rối và các kiểu tấn công không có chuỗi đặc trưng, ở cả hai lớp.
- Dùng điểm thô của lượt chạy trước; cần chạy lại khi có điểm thô lượt 9/10.
- Chưa phân tích bộ CSIC 2010.
- Giải thích về nguồn gốc nhãn (ModSecurity bỏ sót) là suy luận từ mô tả trong bài báo gốc và từ mẫu hình dữ liệu (98% mã 404, một user-agent), chưa được tác giả bộ dữ liệu xác nhận.

Nguồn về bộ dữ liệu: Sureda Riera và cộng sự, *A new multi-label dataset for Web attacks CAPEC classification using machine learning techniques*, Computers & Security 120 (2022), 102788.
