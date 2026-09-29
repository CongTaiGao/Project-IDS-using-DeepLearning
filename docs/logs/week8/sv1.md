
---
## *Tuần 8*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái


---

## DANH MỤC

### 1. [Kết quả baseline trên 5 shared split (Bổ sung CNN-AE)](#index1)

### 2. [Kết quả theo nhãn tấn công (Bổ sung CNN-AE)](#index2) 

### 3. [Ablation study: Gate, Latent Consistency Loss và Multi-Scale (Bổ sung 2 cấu hình CNN-AE)](#index3)



---

<a id="index1"></a>
### 1. Kết quả baseline trên 5 shared split (Bổ sung CNN-AE)

Ngưỡng $T^*$ chỉ được chọn trên Validation Set rồi áp dụng nguyên trạng sang Test Set. Hai lần đánh giá sử dụng cùng dữ liệu và mô hình, nhưng khác giá trị $\beta$ trong tiêu chí $F_\beta$ dùng để chọn ngưỡng: $\beta=1{,}0$ cân bằng Precision và Recall, còn $\beta=2{,}0$ ưu tiên Recall hơn.

<div align="center">

![Bảng metrics beta 1](images/sv1_F1_base_table.png)

<i>Hình 1.1: Bảng metrics của sáu mô hình với T* chọn trên Validation, β=1,0</i>

</div>

Với $\beta=1{,}0$, MSLG-CAE và LSTM-AE đạt kết quả gần nhau trên Test. MSLG-CAE có Precision khoảng 0,961 và F1 khoảng 0,970; LSTM-AE có Recall khoảng 0,984 và F1 khoảng 0,969. CNN-AE đạt F1 khoảng 0,923, thấp hơn hai mô hình trên nhưng vẫn là baseline cần thiết để đánh giá liệu cải thiện đến từ cấu trúc Multi-Scale hay từ Gate kết hợp Latent Consistency Loss. Chênh lệch nhỏ giữa MSLG-CAE và LSTM-AE chưa đủ để khẳng định một mô hình vượt trội toàn diện.

<div align="center">

![Ma trận nhầm lẫn beta 1](images/sv1_F1_matrix.png)

<i>Hình 1.2: Ma trận nhầm lẫn trung bình với T* chọn trên Validation, β=1,0</i>

</div>

Ma trận nhầm lẫn cho thấy MSLG-CAE và LSTM-AE có hai dạng đánh đổi hơi khác nhau: MSLG-CAE tạo ít False Positive hơn, còn LSTM-AE tạo ít False Negative hơn. CNN-AE có cả False Positive và False Negative cao hơn đáng kể so với hai mô hình này, phù hợp với Precision, Recall và F1 thấp hơn trong bảng metrics. Kết quả cho thấy CNN-AE cơ bản chưa phân tách Benign và Attack tốt bằng MSLG-CAE hoặc LSTM-AE ở cách chọn $T^*$ với $\beta=1{,}0$.

<div align="center">

![Bảng metrics beta 2](images/sv1_F2_base_table.png)

<i>Hình 1.3: Bảng metrics của sáu mô hình với T* chọn trên Validation, β=2,0</i>

</div>

Với $\beta=2{,}0$, MSLG-CAE đạt Recall khoảng 0,991 và Precision khoảng 0,938 trên Test; LSTM-AE đạt Recall khoảng 0,994 và Precision khoảng 0,936. Hai mô hình tiếp tục cho kết quả gần nhau, trong đó MSLG-CAE có Precision nhỉnh hơn một chút còn LSTM-AE có Recall nhỉnh hơn một chút. CNN-AE cũng tăng Recall lên khoảng 0,979 nhưng Precision giảm còn khoảng 0,832, cho thấy mô hình này nhạy hơn với cách chọn $T^*$ ưu tiên Recall.

<div align="center">

![Ma trận nhầm lẫn beta 2](images/sv1_F2_matrix.png)

<i>Hình 1.4: Ma trận nhầm lẫn trung bình với T* chọn trên Validation, β=2,0</i>

</div>

So với $\beta=1{,}0$, cách chọn $T^*$ với $\beta=2{,}0$ làm giảm False Negative nhưng tăng False Positive ở cả ba mô hình học sâu. MSLG-CAE và LSTM-AE vẫn giữ số False Negative thấp với mức False Positive gần nhau. CNN-AE giảm mạnh False Negative nhưng số False Positive tăng lên khoảng 7.863 mẫu, cao hơn rõ rệt so với MSLG-CAE và LSTM-AE. Điều này giải thích vì sao Recall của CNN-AE cao nhưng Precision giảm mạnh ở bảng metrics.

<a id="index2"></a>
### 2. Kết quả theo nhãn tấn công (Bổ sung CNN-AE)

Đối chiếu hai tệp `attack_results.csv` cho thấy MSLG-CAE, CNN-AE, LSTM-AE, One-Class SVM và LOF hiện có Recall và F1 theo từng nhãn trùng nhau giữa $\beta=1{,}0$ và $\beta=2{,}0$. Vì vậy, hai bản xuất hiện tại chưa đủ để kết luận việc thay đổi $\beta$ đã làm các mô hình này thay đổi ở cấp nhãn; tệp kết quả $F_2$ cần được đồng bộ với đúng lần chạy và ngưỡng trước khi dùng cho kết luận. Isolation Forest là mô hình duy nhất thay đổi rõ giữa hai tệp: Protocol Manipulation tăng Recall khoảng 0,066 và F1 khoảng 0,023, nhưng Path Traversal giảm Recall khoảng 0,051 và F1 khoảng 0,036. Các nhãn còn lại thay đổi nhỏ và không cùng chiều, cho thấy ảnh hưởng của $T^*$ phụ thuộc vào loại tấn công.

SQL Injection là nhãn ổn định nhất, với F1 cao ở MSLG-CAE, LSTM-AE và Isolation Forest. Ngược lại, Dictionary-based Password Attack và HTTP Request Smuggling có Recall cao nhưng F1 rất thấp ở nhiều mô hình; do đó, Recall cao chưa đồng nghĩa với khả năng phân biệt tốt theo từng nhãn. MSLG-CAE nổi bật hơn CNN-AE ở Path Traversal, Code Injection, HTTP Response Splitting và SQL Injection; LSTM-AE có Recall tốt hơn ở OS Command Injection và Protocol Manipulation. Tuy nhiên, MSLG-CAE và LSTM-AE vẫn có đánh đổi theo từng nhãn, nên chưa thể khẳng định một mô hình tốt nhất cho mọi loại tấn công.

<div align="center">

<i>Bảng 2.1: Kết quả trung bình 5 shared split của CNN-AE và MSLG-CAE theo từng nhãn tấn công</i>

| Nhãn tấn công | CNN-AE Precision | CNN-AE Recall | CNN-AE F1 | MSLG-CAE Precision | MSLG-CAE Recall | MSLG-CAE F1 |
|---|---:|---:|---:|---:|---:|---:|
| Path Traversal | 0,332 | 0,884 | 0,482 | 0,526 | 0,961 | 0,680 |
| Dictionary-based Password Attack | 0,007 | 1,000 | 0,014 | 0,013 | 0,862 | 0,025 |
| Fake the Source of Data | 0,618 | 0,999 | 0,764 | 0,768 | 0,996 | 0,867 |
| Code Injection | 0,318 | 0,981 | 0,480 | 0,490 | 0,985 | 0,654 |
| Protocol Manipulation | 0,118 | 0,754 | 0,204 | 0,244 | 0,885 | 0,382 |
| HTTP Verb Tampering | 0,181 | 1,000 | 0,306 | 0,311 | 1,000 | 0,475 |
| Scanning for Vulnerable Software | 0,101 | 0,987 | 0,183 | 0,188 | 0,996 | 0,316 |
| HTTP Request Smuggling | 0,041 | 1,000 | 0,079 | 0,081 | 1,000 | 0,149 |
| HTTP Response Splitting | 0,443 | 0,963 | 0,607 | 0,629 | 1,000 | 0,773 |
| SQL Injection | 0,881 | 0,911 | 0,896 | 0,942 | 0,976 | 0,959 |
| OS Command Injection | 0,102 | 0,753 | 0,179 | 0,201 | 0,818 | 0,323 |

</div>

Precision trong Bảng 2.1 được tính theo từng split từ TP và FP rồi lấy trung bình; Recall và F1 được lấy trực tiếp từ kết quả từng split. Do kết quả CNN-AE và MSLG-CAE trong hai tệp attack hiện trùng nhau, bảng chỉ trình bày một lần để tránh lặp dữ liệu.

Khi đối chiếu riêng hai mô hình, dấu hiệu rõ nhất nằm ở khả năng lọc nhiễu trên mẫu Benign. CNN-AE tạo trung bình khoảng 3.289 dự đoán dương sai trên mỗi split, trong khi MSLG-CAE còn khoảng 1.599, giảm xấp xỉ 51%. Mức cải thiện F1 tuyệt đối thể hiện mạnh ở Path Traversal (+0,198), Protocol Manipulation (+0,178), Code Injection (+0,174), HTTP Verb Tampering (+0,169), HTTP Response Splitting (+0,166) và OS Command Injection (+0,144). Ở Path Traversal, Protocol Manipulation và OS Command Injection, Recall cũng tăng lần lượt khoảng 0,077, 0,131 và 0,065, nên mức tăng F1 không xuất phát từ việc đổi Recall lấy Precision.

CNN-AE đặc biệt dễ biểu hiện kiểu phát hiện gần hết nhưng lẫn nhiều Benign ở các nhãn hiếm. HTTP Request Smuggling có Recall 1,000 nhưng Precision chỉ khoảng 0,041; Scanning for Vulnerable Software có Recall 0,987 nhưng Precision khoảng 0,101; HTTP Verb Tampering có Recall 1,000 nhưng Precision khoảng 0,181. Với MSLG-CAE, Precision tương ứng tăng lên khoảng 0,081, 0,188 và 0,311 trong khi Recall gần như được giữ nguyên. Quan sát này phù hợp với giả thuyết rằng Latent Gate và $L_{con}$ giúp ổn định biểu diễn latent, qua đó giảm nhiễu và báo động giả. Tuy nhiên, đây là bằng chứng kết hợp của toàn bộ MSLG-CAE, không phải bằng chứng nhân quả riêng cho Gate hoặc $L_{con}$ vì mô hình còn có nhánh Multi-Scale. Dictionary-based Password Attack dù F1 tăng từ 0,014 lên 0,025 vẫn còn rất thấp, nên chưa thể xem là đã xử lý tốt nhóm này.

<a id="index3"></a>
### 3. Ablation study: Gate, Latent Consistency Loss và Multi-Scale (Bổ sung 2 cấu hình CNN-AE)

<div align="center">

![Ablation beta 1](images/sv1_F1_ablation.png)

<i>Hình 3.1: Ablation study 3 seed với T* chọn trên Validation, β=1,0</i>

</div>

Ở nhánh MS-CNN-AE, C2 chỉ bổ sung Gate nên mức thay đổi so với C1 còn nhỏ. Khi bổ sung Latent Consistency Loss ở C3, F1 trên Test tăng từ khoảng 0,940 lên 0,961; AUROC tăng từ khoảng 0,961 lên 0,978. Xu hướng tương tự xuất hiện ở CNN-AE: cấu hình CNN-AE + Gate + $L_{con}$ tăng F1 từ khoảng 0,940 lên 0,959. Kết quả này cho thấy lợi ích quan sát được chủ yếu xuất hiện khi Gate được huấn luyện cùng ràng buộc nhất quán latent, còn Gate đứng riêng chưa tạo thay đổi rõ.

<div align="center">

![Ablation beta 2](images/sv1_F2_ablation.png)

<i>Hình 3.2: Ablation study 3 seed với T* chọn trên Validation, β=2,0</i>

</div>

Với $\beta=2{,}0$, C3 tiếp tục cải thiện rõ so với C2 về Precision và F1, trong khi CNN-AE + Gate + $L_{con}$ cũng cải thiện theo hướng tương tự so với CNN-AE. Tuy nhiên, khi so C3 với CNN-AE + Gate + $L_{con}$, mức chênh lệch còn nhỏ và không cùng chiều ở toàn bộ chỉ số: C3 nhỉnh nhẹ F1/F2 nhưng Recall, AUROC hoặc AUPRC có thể gần như ngang nhau hoặc thấp hơn rất ít. Vì vậy, thí nghiệm hiện tại chỉ cho thấy Multi-Scale mang lại cải thiện nhỏ, chưa đủ cơ sở để khẳng định đóng góp lớn.

Một nguyên nhân hợp lý là hai kiến trúc đã được cân tương đối gần về số tham số, dùng chung latent và decoder, trong khi nhánh CNN-AE kernel lớn đã có khả năng bao phủ phần đáng kể mẫu ký tự. Phần tăng mạnh hơn đến từ Gate kết hợp $L_{con}$ nên lợi ích riêng còn lại của các nhánh đa tỷ lệ bị thu hẹp. Ngoài ra, ablation mới có 3 split và độ lệch chuẩn giữa seed vẫn hiện diện; nhận định về Multi-Scale vì thế được giữ ở mức quan sát thực nghiệm.
