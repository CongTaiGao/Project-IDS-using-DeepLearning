
---
## *Tuần 7 (14/9 - 20/9/2026): Baseline LSTM-AE và Isolation Forest — kiểm chứng, kiểm định và soát điều kiện so sánh*

*Ghi chú mốc thời gian: theo lịch chạy của nhóm đây là tuần 14/9 - 20/9/2026, nội dung là **Tuần 7 của kế hoạch** (lùi một tuần do nghỉ lễ 2/9).*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb) (SV1 chạy 5 shared split), [src/python/week7/](../../../src/python/week7/) (script kiểm chứng của SV2)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu (theo kế hoạch):

Xây dựng và đánh giá hai baseline **LSTM-AE** và **Isolation Forest**, đặt cạnh MSLG-CAE trên cùng dữ liệu, cùng cách chọn ngưỡng.

SV1 đã tích hợp sẵn cả hai vào notebook và chạy 5 shared split trên Colab (commit `8a1f964`, 21/9). Vì vậy phần của SV2 tuần này chuyển thành **kiểm chứng độc lập**: số liệu có đứng vững không, hai mô hình có được so sánh công bằng không, và baseline mạnh nhờ đâu.

---

## DANH MỤC

### 1. [Kết quả 5 shared split và kiểm định ghép cặp](#kiemdinh1)
### 2. [LSTM-AE đang ngang/nhỉnh hơn MSLG-CAE](#lstm2)
### 3. [Soát điều kiện so sánh: kích thước, chi phí, ngân sách huấn luyện](#congbang3)
### 4. [Recall theo từng loại tấn công](#theoloai4)
### 5. [Phát hiện: LSTM-AE chạy theo cơ chế mô hình ngôn ngữ, không phải nén qua nút thắt](#teacherforcing5)
### 6. [Isolation Forest: sức mạnh nằm ở pipeline đặc trưng](#if6)
### 7. [Rà soát rò rỉ dữ liệu và các điểm cần chú ý](#rasoat7)
### 8. [Đề xuất và việc tuần tới](#tuantoi8)

---

<a id="kiemdinh1"></a>
### 1. Kết quả 5 shared split và kiểm định ghép cặp

SV1 chạy 5 **shared split**: mỗi split chia lại dữ liệu bằng một seed riêng, và **cả 5 mô hình dùng chung split đó**. Nhờ vậy so sánh giữa các mô hình có thể **ghép cặp theo split**, mạnh hơn so sánh hai trung bình độc lập.

SV2 trích bảng từng split thẳng từ output notebook bằng script ([trich_ket_qua_5split.py](../../../src/python/week7/trich_ket_qua_5split.py)) thay vì chép tay, và đối chiếu lại với bảng mean ± std mà notebook in ra — **khớp toàn bộ** ở cả 6 chỉ số × 5 mô hình.

| Mô hình | F2 | AUROC | AUPRC | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LSTM-AE** | **0,98202 ± 0,00172** | **0,98457 ± 0,00151** | **0,99470 ± 0,00053** | 0,93573 | **0,99432** |
| MSLG-CAE | 0,98001 ± 0,00118 | 0,98383 ± 0,00083 | 0,99443 ± 0,00030 | **0,93821** | 0,99105 |
| Isolation Forest | 0,96522 ± 0,00085 | 0,97497 ± 0,00099 | 0,99137 ± 0,00045 | 0,90898 ± 0,04686 | 0,98113 |
| One-Class SVM | 0,95609 ± 0,00055 | 0,96472 ± 0,00072 | 0,98974 ± 0,00021 | 0,91476 | 0,96701 |
| LOF | 0,95278 ± 0,00114 | 0,93995 ± 0,00064 | 0,97296 ± 0,00034 | 0,92937 | 0,95882 |

*Tập Test, T\* chọn trên Validation theo tối đa F2 (`t_beta = 2.0`), trung bình ± độ lệch chuẩn qua 5 split.*

![Tổng quan 5 split](images/sv2_week7_tong_quan.png)

Paired t-test theo split (MSLG-CAE so với từng baseline):

| So sánh | ΔF2 | ΔAUROC | ΔAUPRC | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| MSLG-CAE − Isolation Forest | **+0,0148** | **+0,0089** | **+0,0031** | p < 0,0001 ở cả 3 — thắng rõ |
| MSLG-CAE − One-Class SVM | **+0,0239** | **+0,0191** | **+0,0047** | p < 0,0001 ở cả 3 — thắng rõ |
| MSLG-CAE − LOF | **+0,0272** | **+0,0439** | **+0,0215** | p < 0,0001 ở cả 3 — thắng rõ |
| MSLG-CAE − LSTM-AE | −0,0020 | −0,0007 | −0,0003 | p = 0,076 / 0,27 / 0,15 — **không thắng** |

→ **RQ1 có câu trả lời rõ cho 3 baseline cổ điển**: MSLG-CAE hơn Isolation Forest, One-Class SVM và LOF ở mọi chỉ số, trên cả 5/5 split, với p rất nhỏ. Riêng với LSTM-AE thì chưa.

---

<a id="lstm2"></a>
### 2. LSTM-AE đang ngang/nhỉnh hơn MSLG-CAE

![MSLG-CAE vs LSTM-AE từng split](images/sv2_week7_mslg_vs_lstm.png)

| Chỉ số | Δ (LSTM − MSLG) | Số split LSTM cao hơn | p (paired) |
| :--- | :---: | :---: | :---: |
| F2 | +0,0020 | **5/5** | 0,076 |
| Recall | +0,0033 | 4/5 | 0,059 |
| AUROC | +0,0007 | 3/5 | 0,27 |
| F1 | +0,0002 | 3/5 | 0,88 |
| Precision | −0,0025 | 2/5 | 0,49 |

Đọc đúng mức: **chưa có chỉ số nào khác biệt có ý nghĩa thống kê ở mức 0,05.** Nhưng F2 — chỉ số mục tiêu của đồ án — thì LSTM-AE cao hơn ở **cả 5/5 split**, và p = 0,076 là sát ngưỡng. Không thể tuyên bố "MSLG-CAE tốt hơn LSTM-AE"; cách nói đúng là **hai mô hình học sâu ngang nhau, LSTM-AE nhỉnh hơn về F2 và Recall**.

**Kiểm chứng độc lập ở quy mô rút gọn.** Bảng 5 split chạy trên Colab với rất nhiều thứ khác nhau cùng lúc (hai giai đoạn huấn luyện, hai cách chấm điểm). Để tách riêng ảnh hưởng của kiến trúc, SV2 huấn luyện lại LSTM-AE trong điều kiện tối giản và đồng nhất với PILOT CHECK Tuần 6 ([kiem_chung_lstm.py](../../../src/python/week7/kiem_chung_lstm.py)): cùng 15.000 mẫu Train / 15.000 mẫu Validation, 3 epoch, 3 seed (7, 99, 2024), và **cùng một hàm chấm điểm** (trung bình 5% token sai nhất, nhiệt độ 2,0). Điểm của MSLG-CAE lấy lại từ file đã lưu Tuần 6, không huấn luyện lại.

![LSTM-AE quy mô rút gọn](images/sv2_week7_lstm_rut_gon.png)

| Chỉ số | MSLG-CAE (C2) | LSTM-AE | Δ | p (paired, n = 3) |
| :--- | :---: | :---: | :---: | :---: |
| AUROC | 0,91171 ± 0,00334 | **0,93376 ± 0,00223** | **+0,0220** | **0,004** |
| AUPRC | 0,96962 ± 0,00109 | **0,97738 ± 0,00068** | **+0,0078** | **0,003** |
| F1 (T\* tối đa F1) | 0,89967 ± 0,00331 | **0,91704 ± 0,00397** | **+0,0174** | **0,015** |
| F2 (T\* tối đa F2) | 0,94022 ± 0,00027 | **0,94315 ± 0,00054** | **+0,0029** | **0,011** |
| FPR | 0,34605 | **0,23079** | **−0,1153** | — |

LSTM-AE cao hơn ở **3/3 seed** trên mọi chỉ số, và ở quy mô này khác biệt **có ý nghĩa thống kê**.

> **Lưu ý khi trích dẫn bảng này:** cấu hình MSLG-CAE dùng để so là **Cấu hình 2 của pilot Tuần 6** — chỉ có Gate, huấn luyện bằng Reconstruction Loss thuần, **không có `L_con`**. Mà `L_con` chính là thành phần đóng góp nhiều nhất cho MSLG-CAE (+0,0168 AUROC ở Ablation). Vì vậy đây **không phải** so sánh với MSLG-CAE đầy đủ; nó chỉ cho thấy ở cùng ngân sách nhỏ và cùng cách chấm điểm, kiến trúc LSTM đọc chuỗi mạnh hơn phần nền của MSLG-CAE. Kết luận đầy đủ vẫn phải dựa vào bảng 5 split ở trên.

---

<a id="congbang3"></a>
### 3. Soát điều kiện so sánh: kích thước, chi phí, ngân sách huấn luyện

Nếu LSTM-AE thắng vì được ưu ái (to hơn, huấn luyện lâu hơn) thì kết quả trên không có nhiều ý nghĩa. SV2 nạp thẳng lớp mô hình từ notebook rồi **đếm tham số thật và đo thời gian thật** ([doi_chieu_cong_bang.py](../../../src/python/week7/doi_chieu_cong_bang.py)):

| | MSLG-CAE | LSTM-AE |
| :--- | ---: | ---: |
| Tổng tham số | **879.079** | **176.836** (ít hơn **4,97 lần**) |
| Tham số phần Encoder | 452.549 | 85.120 |
| Thời gian 1 bước huấn luyện (CPU, batch 64) | 586 ms | **1.916 ms** (chậm hơn **3,27 lần**) |
| Giai đoạn huấn luyện | Fixed base ≤ 50 epoch + **Adaptive fine-tune 12 epoch** | một giai đoạn ≤ 50 epoch |
| Chấm điểm | top 6% CE, nhiệt độ 1,25, mũ lỗi 1,25, mũ độ dài 0,30, **+ điểm phần dư latent (PCA 8 chiều, trọng số 0,3)** | top 20% CE, nhiệt độ 1,0, mũ độ dài 0,30 |

![Chi phí hai mô hình](images/sv2_week7_chi_phi.png)

**Kết luận:** LSTM-AE **không** được ưu ái. Ngược lại, MSLG-CAE có nhiều tham số hơn 5 lần, được huấn luyện thêm một giai đoạn fine-tune, và có hệ thống chấm điểm phức tạp hơn hẳn (thêm thành phần latent). Dù vậy LSTM-AE vẫn ngang bằng. Đây là điểm **phải nêu trung thực** trong báo cáo.

Điểm có lợi cho MSLG-CAE: **nhanh hơn 3,27 lần mỗi bước** vì tích chập chạy song song còn LSTM phải chạy tuần tự qua 216 bước thời gian. Với IDS đặt trực tuyến thì đây là lập luận thực tế đáng giá, nhưng cần đo lại độ trễ suy luận trên GPU (Tuần 13 theo kế hoạch) chứ không dùng con số CPU này.

---

<a id="theoloai4"></a>
### 4. Recall theo từng loại tấn công

Chỉ số tổng bị chi phối bởi SQL Injection (≈26.700/39.700 mẫu tấn công, tức 67%). Tách theo nhãn CAPEC ([so_sanh_theo_loai_tan_cong.py](../../../src/python/week7/so_sanh_theo_loai_tan_cong.py)):

![Recall theo loại tấn công](images/sv2_week7_theo_loai.png)

| Loại tấn công | n ≈ | MSLG-CAE | LSTM-AE | Δ | IF |
| :--- | ---: | :---: | :---: | :---: | :---: |
| SQL Injection | 26.685 | 0,9907 | 0,9945 | −0,0039 | 0,9963 |
| Fake the Source of Data | 5.325 | 0,9984 | 0,9983 | +0,0001 | 0,9980 |
| HTTP Response Splitting | 2.716 | 1,0000 | 1,0000 | 0 | 1,0000 |
| **Path Traversal** | 1.847 | **0,9798** | 0,9703 | **+0,0095** | **0,6794** |
| Code Injection | 1.557 | 0,9888 | 0,9934 | −0,0045 | 0,9938 |
| HTTP Verb Tampering | 723 | 1,0000 | 1,0000 | 0 | 1,0000 |
| **Protocol Manipulation** | 583 | 0,9209 | **0,9833** | **−0,0624** | 0,9366 |
| **OS Command Injection** | 493 | 0,8937 | **0,9597** | **−0,0660** | 0,8779 |
| Scanning for Vulnerable Software | 372 | 0,9956 | 1,0000 | −0,0044 | 1,0000 |
| HTTP Request Smuggling | 140 | 1,0000 | 1,0000 | 0 | 1,0000 |
| Dictionary-based Password Attack | 23 | 0,9046 | 0,9317 | −0,0270 | 0,9566 |

**Ba điều rút ra:**

1. MSLG-CAE chỉ cao hơn LSTM-AE ở **2/11** loại, và chênh lệch lớn hơn dao động giữa các split chỉ ở **Path Traversal** (+0,0095).
2. Hai loại MSLG-CAE **thua rõ** là Protocol Manipulation (−0,062) và OS Command Injection (−0,066) — đều là chuỗi mà ngữ cảnh tuần tự dài có ý nghĩa, đúng thế mạnh của LSTM.
3. **Isolation Forest sập hẳn ở Path Traversal: Recall 0,679** trong khi mọi mô hình khác ≥ 0,93. Đây là loại tấn công dựa vào chuỗi `../` lặp lại — đặc trưng đếm tần suất ký tự làm mờ mất thông tin thứ tự này. Đó là một luận cứ tốt cho việc dùng mô hình đọc chuỗi thay vì đếm ký tự.

---

<a id="teacherforcing5"></a>
### 5. Phát hiện: LSTM-AE chạy theo cơ chế mô hình ngôn ngữ, không phải nén qua nút thắt

Đọc kỹ `class LSTMAE` trong notebook:

```python
decoder_input = F.pad(embedded[:, :-1], (0, 0, 1, 0))     # embedding của ký tự THẬT đứng trước
decoder_out, _ = self.decoder_lstm(decoder_input, (hidden, cell))
```

Decoder nhận **ký tự thật đứng ngay trước** ở mỗi bước (teacher forcing). Nghĩa là điểm bất thường của LSTM-AE không phải "sai số khi tái tạo chuỗi từ latent", mà là **sai số dự đoán ký tự kế tiếp khi đã biết toàn bộ tiền tố** — tức mô hình ngôn ngữ ký tự có điều kiện. Trạng thái ẩn của encoder chỉ đóng vai trò khởi tạo.

Trong khi đó MSLG-CAE tái tạo **hoàn toàn từ latent** đã nén (69 kênh × 27 vị trí), không được nhìn ký tự thật nào.

Vì vậy **đây là so sánh hai cơ chế phát hiện khác nhau**, không chỉ là "CNN so với LSTM". Cần nêu rõ trong Chương 4, nếu không sẽ bị hiểu nhầm là so sánh kiến trúc thuần tuý.

**Đã kiểm chứng bằng thí nghiệm** ([lstm_teacher_forcing.py](../../../src/python/week7/lstm_teacher_forcing.py)): giữ nguyên mọi thứ — cùng kiến trúc, cùng seed, cùng dữ liệu, cùng hàm chấm điểm — chỉ thay đầu vào decoder bằng vector 0, tức buộc decoder phải dựa hoàn toàn vào latent của encoder.

| Chỉ số | Có teacher forcing | Bỏ teacher forcing | Δ |
| :--- | :---: | :---: | :---: |
| **AUROC** | **0,93528** | **0,66635** | **−0,2689** |
| AUPRC | 0,97806 | 0,84955 | −0,1285 |
| F1 (T\* tối đa F1) | 0,92006 | 0,86242 | −0,0576 |
| Precision | 0,93931 | 0,76130 | −0,1780 |
| Recall | 0,90159 | 0,99453 | +0,0929 |
| `L_rec` cuối | 0,68184 | 2,88986 | +2,2080 |

*Quy mô rút gọn: 15.000 mẫu, 3 epoch, seed 7, CPU.*

**AUROC tụt từ 0,935 xuống 0,666** — gần như mất hết khả năng xếp hạng. Precision tụt mạnh trong khi Recall tăng lên 0,995: mô hình không còn phân biệt được nữa nên chấm điểm cao gần như mọi mẫu.

→ Sức mạnh của LSTM-AE đến từ **cơ chế mô hình ngôn ngữ (đoán ký tự kế tiếp)**, không phải từ việc nén thông tin qua latent. Latent của nó gần như không mang khả năng phát hiện.

*Giới hạn của kết luận này:* mới chạy **1 seed, 3 epoch** ở quy mô rút gọn. Bản bỏ teacher forcing giải bài toán khó hơn hẳn nên có thể cần nhiều epoch hơn để hội tụ; nhưng mức chênh 0,27 AUROC là quá lớn để giải thích chỉ bằng thiếu epoch.

**Ý nghĩa cho đồ án:** đây là luận cứ tốt cho MSLG-CAE. Nếu muốn dùng latent cho việc khác (phân cụm, t-SNE, giải thích kết quả, phát hiện trôi dữ liệu) thì latent của MSLG-CAE mới dùng được, còn latent của LSTM-AE thì không. Nên đưa vào Chương 4 như một khác biệt về bản chất, không chỉ so F2.

---

<a id="if6"></a>
### 6. Isolation Forest: sức mạnh nằm ở pipeline đặc trưng

Isolation Forest trong notebook đạt AUROC 0,975 — cao hơn hẳn mức thường thấy của một mô hình chỉ đếm đặc trưng thủ công. Câu hỏi: sức mạnh đó đến từ thuật toán hay từ pipeline đặc trưng?

`make_features` của SV1 dựng đặc trưng cho IF qua 4 bước chồng lên nhau:

1. **cơ bản** — tần suất 68 ký tự + tỉ lệ độ dài + 8 cờ mẫu tấn công (`--`, `../`, `%2`, `or`, `union`, `drop`, `select`, `script`)
2. **+ n-gram** — CountVectorizer ký tự 2–3 gram, tối đa 1024 chiều, chuẩn hoá theo độ dài
3. **+ PCA** — khử tương quan, bỏ thành phần phương sai ≈ 0
4. **+ QuantileTransformer** — đưa mọi chiều về phân phối đều

SV2 chạy lại IF ở từng mức trên cùng tập con 15.000 mẫu của PILOT Tuần 6, 5 seed ([if_dac_trung_day_du.py](../../../src/python/week7/if_dac_trung_day_du.py)):

| Mức đặc trưng | Số chiều | AUROC (5 seed) | FPR tại ngưỡng tối đa F2 |
| :--- | ---: | :---: | :---: |
| 1. cơ bản | 58 | 0,81534 ± 0,00352 | 0,980 |
| 2. + n-gram (chưa chuẩn hoá) | 1.082 | **0,50130 ± 0,02605** — mức đoán ngẫu nhiên | 1,000 |
| 3. **+ PCA** | 946 | **0,97856 ± 0,00010** | 0,314 |
| 4. + Quantile — bản của SV1 | 946 | 0,97331 ± 0,00038 | 0,397 |

![Isolation Forest theo mức đặc trưng](images/sv2_week7_if_dac_trung.png)

**Ba điều rút ra:**

1. **Đặc trưng thủ công thuần tuý chỉ đạt AUROC 0,815**, kém xa 0,975 của bản đầy đủ. Phần lớn sức mạnh của baseline IF đến từ **kỹ thuật đặc trưng**, không phải từ thuật toán Isolation Forest.
2. **Thêm n-gram thô làm mô hình sập xuống mức ngẫu nhiên (0,501).** Lý do: Isolation Forest cắt theo từng chiều với ngưỡng ngẫu nhiên; khi thêm hơn 1.000 chiều n-gram thưa và lệch thang đo, cây gần như luôn chọn phải chiều vô nghĩa.
3. **PCA là bước quyết định: 0,501 → 0,979 (+0,477).** Còn `QuantileTransformer` — bước cuối trong pipeline của SV1 — **không giúp thêm, thậm chí giảm nhẹ** (0,97856 → 0,97331). Ở quy mô rút gọn này có thể bỏ bước Quantile mà không mất gì; nếu SV1 bỏ được ở quy mô đầy đủ thì pipeline gọn hơn một tầng.

Con số 0,9786 ở mức 3 cũng rất gần AUROC 0,975 mà SV1 đo trên toàn tập, nên pipeline rút gọn này tái lập được kết quả gốc — tức kết luận trên không phải do chạy ở quy mô nhỏ.

Đây là một điểm đáng viết vào Chương 4: so sánh "mô hình học sâu với Isolation Forest" thực chất là so **học biểu diễn tự động** với **một pipeline đặc trưng thủ công nhiều tầng do người thiết kế**. IF không hề là baseline "ngây thơ".

Một quan sát nữa từ bảng 5 split: **Precision của IF dao động rất mạnh (0,909 ± 0,047)** trong khi F2 gần như không đổi (0,965 ± 0,001); hai split có `T*` âm và FPR ~0,51 còn ba split kia FPR ~0,18. Nguyên nhân là đường F2 theo ngưỡng rất phẳng quanh cực đại nên `argmax F2` nhảy xa mà F2 gần như không đổi. Ở quy mô rút gọn, SV2 đo được: trong vùng ngưỡng mà F2 chỉ giảm dưới 0,001, **FPR của IF trải rộng trung bình 5,2 điểm phần trăm** (mức đặc trưng đầy đủ). Khi triển khai thật thì nên chốt ngưỡng theo **ràng buộc FPR** (ví dụ FPR ≤ 5%) thay vì theo argmax F2.

---

<a id="rasoat7"></a>
### 7. Rà soát rò rỉ dữ liệu và các điểm cần chú ý

Đã đọc lại toàn bộ đường đi dữ liệu trong notebook mới của SV1:

| Hạng mục | Kết quả rà soát |
| :--- | :--- |
| Chọn ngưỡng T\* | Chọn trên **Validation**, áp nguyên sang **Test** — đúng, không rò rỉ |
| CountVectorizer / PCA / QuantileTransformer / TruncatedSVD | `fit` trên **Train** (chỉ Benign), `transform` cho Validation và Test — đúng |
| Chuẩn hoá điểm latent của MSLG-CAE (`fit_mslg_score`) | `fit` trên **Train** — đúng |
| Chọn checkpoint tốt nhất | Theo **val loss** (EarlyStopping / best state) cho cả hai mô hình — đúng |
| Seed | 5 split seed cố định trong code, tái lập được — đúng |

**Ablation chạy lại với Cross-Entropy cho cùng kết luận như Tuần 6.** SV1 đã chạy lại bảng Ablation 4 cấu hình (3 seed) sau khi chuyển toàn bộ sang Cross-Entropy và chọn ngưỡng theo F2. SV2 kiểm định lại từ bảng mean ± std:

| Bước thêm vào | ΔF2 | ΔAUROC | ΔAUPRC |
| :--- | :---: | :---: | :---: |
| + Gate | +0,0002 (p = 0,96) | −0,0004 (p = 0,89) | −0,0002 (p = 0,82) |
| **+ L_con** | **+0,0132 (p = 0,006)** | **+0,0171 (p = 0,002)** | **+0,0056 (p = 0,001)** |
| + Adaptive | −0,0075 (p = 0,055) | −0,0044 (p = 0,10) | −0,0011 (p = 0,14) |

Kết luận Tuần 6 giữ nguyên qua một lần chạy hoàn toàn khác: **Gate không đóng góp đo được, `L_con` mới là nguồn cải thiện, Adaptive không giúp thêm.** Lưu ý là cấu hình chính thức hiện nay của SV1 là *A + Adaptive fine-tune* (giai đoạn fine-tune ngắn, lr nhỏ, β = 0,99999) — khác với C4 trong Ablation (Adaptive ngay từ đầu), nên hai thứ này không mâu thuẫn nhau; nhưng nếu Chương 4 muốn nói fine-tune có ích thì cần một bảng so *có fine-tune* với *không fine-tune*, hiện chưa có.

**Các điểm nên chú ý (không phải lỗi):**

- `t_beta = 2.0` đã sửa được sự bất nhất mà SV2 nêu ở Tuần 6 (trước đây chọn ngưỡng theo F1 rồi phán xử bằng F2). Nhưng bảng Ablation ở cuối notebook vẫn còn gọi `eval_t(...)` và chỉ đánh giá trên Validation, chưa có Test.
- `LocalOutlierFactor(n_neighbors=1)`: k = 1 nghĩa là điểm bất thường của một mẫu chỉ dựa vào **đúng một** hàng xóm gần nhất, rất nhạy với nhiễu. LOF cũng đang là mô hình yếu nhất (AUROC 0,940). Nên thử k = 20–50 trước khi kết luận về LOF trong báo cáo.
- Mọi so sánh đang dùng **cùng một tập đặc trưng cho IF/OCSVM/LOF** nhưng **khác nhau ở tiền xử lý** (IF có n-gram + PCA + Quantile; OCSVM có SVD 16 chiều; LOF dùng đặc trưng thô). Khi viết Chương 4 phải mô tả đúng từng pipeline, không gộp chung.

---

<a id="tuantoi8"></a>
### 8. Đề xuất và việc tuần tới

**Về cách trình bày kết quả (quan trọng nhất):**

Số liệu hiện tại **không cho phép** viết "MSLG-CAE là mô hình tốt nhất". Cách trình bày trung thực và vẫn có giá trị khoa học:

> MSLG-CAE vượt rõ rệt cả ba baseline cổ điển (Isolation Forest, One-Class SVM, LOF) ở mọi chỉ số với p < 0,0001 trên 5 shared split. So với LSTM-AE, hai mô hình **ngang nhau về chất lượng** (không chỉ số nào khác biệt có ý nghĩa), nhưng MSLG-CAE **nhanh hơn ~3,5 lần mỗi bước** nhờ tích chập song song, **tạo được latent dùng được** (latent của LSTM-AE gần như không mang khả năng phát hiện — Mục 5), còn LSTM-AE nhỉnh hơn ở Recall với các loại tấn công phụ thuộc ngữ cảnh dài.

Ngoài ra cần nói rõ rằng baseline Isolation Forest **không phải baseline ngây thơ**: nó dựa trên một pipeline đặc trưng thủ công 4 tầng, và nếu chỉ dùng đặc trưng cơ bản thì AUROC chỉ còn 0,815 (Mục 6).

**Việc tuần tới:**

- Chạy thêm seed cho thí nghiệm teacher forcing (hiện mới 1 seed) và thử để lâu hơn 3 epoch, để kết luận ở Mục 5 chắc hơn.
- Báo SV1: ở quy mô rút gọn, **bỏ `QuantileTransformer`** trong pipeline IF không làm giảm chất lượng (0,97856 → 0,97331 khi thêm vào), có thể rút gọn được một tầng.
- Đo **độ trễ suy luận** của hai mô hình trên GPU (kế hoạch Tuần 13) để lập luận "nhanh hơn" có số liệu đúng môi trường triển khai.
- Đề nghị SV1 chạy lại LOF với `n_neighbors` lớn hơn, và bổ sung tập Test cho bảng Ablation.
- Theo kế hoạch Tuần 8: tinh chỉnh ngưỡng và phân tích lỗi (FP/FN) — sẽ bám vào bảng theo loại tấn công ở Mục 4.


---

> **Đính chính 28/9/2026:** hai con số thời gian trong Mục 3 ban đầu đo khi máy đang chạy một thí nghiệm khác nên bị chậm đi; bảng trên đã cập nhật theo lần đo lại lúc máy rảnh (586 ms so với 1.916 ms, tỉ lệ 3,27 lần thay vì 3,45 lần — kết luận không đổi). Phép đo **độ trễ suy luận** ở Tuần 8 thì bị ảnh hưởng nặng hơn nhiều và có đổi kết luận: xem [log Tuần 8, Mục 2](../week8/sv2.md#dotre2).
