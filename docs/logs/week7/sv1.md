
---
## *Tuần 7*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái


---

## DANH MỤC

### 1. [Kết quả metrics phương án A/A'/B/Fallback](#index1)

### 2. [Phân loại tấn công và t-SNE](#index2)



---

<a id="index1"></a>
### 1. Kết quả metrics phương án A/A'/B/Fallback

Tiếp tục các giai đoạn kiểm thử của tuần 6 <[Log tuần 6](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/main/docs/logs/week6/sv1.md)>

<div align="center">



<i>Bảng 1.1: Bảng so sánh metrics giữa các phương án</i>

| Phương án | Precision | Recall | F1 | F2 | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| Phương án A | 0.948736 ± 0.004108 | 0.970737 ± 0.003243 | 0.959602 ± 0.002098 | 0.966250 ± 0.002379 | 0.977090 ± 0.000347 | 0.992370 ± 0.000085 |
| Phương án A + adaptive | 0.947767 ± 0.004021 | 0.958848 ± 0.008987 | 0.953252 ± 0.004487 | 0.956596 ± 0.007033 | 0.972833 ± 0.003914 | 0.991205 ± 0.001122 |
| Phương án A + fallback | 0.950601 ± 0.003527 | 0.969927 ± 0.005549 | 0.960153 ± 0.002211 | 0.965990 ± 0.004016 | 0.977384 ± 0.001260 | 0.992458 ± 0.000310 |
| Phương án A' | 0.948331 ± 0.003729 | 0.971894 ± 0.002835 | 0.959961 ± 0.001577 | 0.967084 ± 0.001898 | 0.977397 ± 0.001135 | 0.992398 ± 0.000424 |
| Phương án A' + adaptive | 0.948571 ± 0.004076 | 0.957414 ± 0.004415 | 0.952971 ± 0.004083 | 0.955631 ± 0.004245 | 0.972303 ± 0.003391 | 0.991051 ± 0.000978 |
| Phương án A' + fallback | 0.947955 ± 0.008817 | 0.970737 ± 0.003756 | 0.959193 ± 0.005060 | 0.966082 ± 0.003662 | 0.976993 ± 0.002537 | 0.992283 ± 0.000776 |
| Phương án B | 0.925175 ± 0.012034 | 0.938410 ± 0.010797 | 0.931640 ± 0.002875 | 0.935664 ± 0.006471 | 0.953106 ± 0.002947 | 0.984799 ± 0.000657 |
| Phương án B + adaptive | 0.925175 ± 0.012034 | 0.938410 ± 0.010797 | 0.931640 ± 0.002875 | 0.935664 ± 0.006471 | 0.953106 ± 0.002947 | 0.984799 ± 0.000657 |






</div>

Ở phương án A’, Highway vẫn cho thấy ưu thế khi tiếp tục dẫn đầu ở một số chỉ số, khá nhất quán với kết quả của các lần thử trước. Tuy nhiên, sang phương án Fallback, Multiplicative lại cho kết quả tốt hơn, cho thấy hai cơ chế này đều có tiềm năng và có thể được lựa chọn tùy theo cách cấu hình mô hình cũng như mục tiêu tối ưu. Trong khi đó, Adaptive chưa thể hiện được lợi ích rõ ràng khi mức cải thiện khá nhỏ và không ổn định, thậm chí ở một số trường hợp còn làm kết quả giảm xuống. Vì vậy, ở giai đoạn hiện tại, hiệu quả của Adaptive vẫn chưa đủ thuyết phục và khó xem đây là một thành phần mang lại đóng góp ổn định cho mô hình.


Mặc khác ở phần Ablation study và đo metrics ở các baseline được dừng lại ở việc chọn Threshold T* theo validation F1. Do đó ở đợt tuning mô hình và cân bằng so sánh lần này ở phần LSTM-AE có phần cải thiện hơn. Dưới đây là bảng metrics đo được với ngưỡng T* được thay đổi theo F2

<div align="center">

![f2_metrics](images/sv1_comparision_f2.png)

<i>Hình 1.1: Bảng metrics các models theo ngưỡng T* F2</i>

</div>


Ở lần đánh giá theo ngưỡng T* tối ưu F2 với 5 lần split, kết quả cho thấy MSLG-CAE không còn duy trì ưu thế rõ rệt so với LSTM-AE như ở các lần tuning trước. Cụ thể, LSTM-AE đạt Recall, F1, F2, AUROC và AUPRC nhỉnh hơn MSLG-CAE trên cả Validation và Test, trong khi MSLG-CAE chỉ giữ lợi thế nhẹ về Precision. Tuy nhiên, khoảng cách giữa hai mô hình nhìn chung khá nhỏ, vì vậy kết quả này cho thấy MSLG-CAE khó có thể được khẳng định là vượt trội toàn diện so với LSTM-AE trong mọi cấu hình và tiêu chí đánh giá. Dù vậy, MSLG-CAE vẫn thể hiện một đặc điểm đáng chú ý tại ngưỡng tối ưu theo F2: mô hình duy trì Recall rất cao, khoảng 0.991, nhưng Precision vẫn giữ ở mức khoảng 0.938. Điều này cho thấy khi ngưỡng được điều chỉnh theo hướng ưu tiên phát hiện Attack, MSLG-CAE vẫn duy trì được sự cân bằng tương đối tốt giữa khả năng phát hiện tấn công và hạn chế việc gán nhầm lưu lượng Benign thành bất thường. Đây có thể xem là một ưu điểm mang tính thực tiễn của mô hình, thay vì khẳng định MSLG-CAE luôn vượt trội về toàn bộ metrics so với các kiến trúc đối chứng.

Nếu được trong tuần sau có thể thử thêm mô hình cơ bản CNN-AE để so sánh theo ngưỡng T* F2 thay vì F1 để đánh giá xem mô hình tiêu chuẩn có vô tình bị rơi vào trạng thái quá nhạy với Attack quá mức hay không.

<div align="center">





![f2_abaltion](images/sv1_ablation_f2.png)

<i>Hình 1.2: Bảng metrics ablation study theo ngưỡng T* F2</i>

</div>

Ở ngưỡng T* tối ưu theo F2, kết quả ablation cho thấy việc bổ sung Latent Gate đơn thuần ở C2 chưa mang lại cải thiện rõ rệt so với C1 Baseline; Precision và F1 thậm chí giảm nhẹ, trong khi Recall và F2 gần như không thay đổi. Điều này cho thấy nếu không có cơ chế kiểm soát phù hợp, Gate có thể chưa phân biệt tốt giữa đặc trưng nhiễu và đặc trưng hữu ích, dẫn đến nguy cơ loại bỏ cả những thông tin cần thiết cho quá trình phát hiện. Ngược lại, khi bổ sung $L_{con}$ ở C3, hiệu quả của Gate được thể hiện rõ hơn khi Precision tăng từ khoảng 0.865 lên 0.915, F1 đạt 0.949 và F2 đạt 0.972, đồng thời AUROC và AUPRC cũng tăng lên lần lượt khoảng 0.976 và 0.992. Kết quả này cho thấy C3 đã đủ để giúp cơ chế Gate khai thác đặc trưng ổn định hơn và hạn chế ảnh hưởng của nhiễu. Tuy nhiên, khi tiếp tục bổ sung Adaptive ở C4, hầu hết các chỉ số lại suy giảm so với C3, đặc biệt Precision, Recall, F1 và F2 đều giảm. Kết hợp với quan sát ở các thử nghiệm trước khi hệ số $\lambda$ có xu hướng hội tụ sớm và gần như cố định tại một giá trị, có thể thấy cơ chế Adaptive hiện chưa thể hiện được khả năng thích nghi đủ rõ ràng để bù lại độ phức tạp mà nó bổ sung vào mô hình. Vì vậy, trong cấu hình hiện tại, C3 cho thấy sự cân bằng tốt hơn giữa hiệu quả lọc đặc trưng và độ phức tạp của mô hình, trong khi lợi ích bổ sung từ Adaptive vẫn chưa đủ thuyết phục.

<a id="index2"></a>
### 2. Phân loại tấn công và t-SNE
 
Dựa vào dữ liệu 5 seeds metrics phía trên và 10 loại nhãn tấn công có trong tập dữ liệu SR-BH20, dưới đây là 5 loại tấn công mà mô hình có thể phân biệt tốt.

<div align="center">
<i>Bảng 2.1: Bảng TOP 5 loại tấn công theo chỉ số Recall, F1</i>

| Model | Attack | Recall | F1 |
|---|---|---:|---:|
| **MSLG-CAE** | SQL Injection | 0.9907 | **0.9490** |
|  | Fake the Source of Data | 0.9984 | **0.8036** |
|  | HTTP Response Splitting | 1.0000 | **0.6773** |
|  | Path Traversal | 0.9798 | **0.5797** |
|  | Code Injection | 0.9888 | **0.5420** |
| **LSTM-AE** | SQL Injection | 0.9945 | 0.9489 |
|  | Fake the Source of Data | 0.9983 | 0.7962 |
|  | HTTP Response Splitting | 1.0000 | 0.6670 |
|  | Path Traversal | 0.9703 | 0.5642 |
|  | Code Injection | 0.9934 | 0.5320 |
| **Isolation Forest** | SQL Injection | 0.9963 | 0.9293 |
|  | Fake the Source of Data | 0.9980 | 0.7391 |
|  | HTTP Response Splitting | 1.0000 | 0.6010 |
|  | Path Traversal | 0.6794 | 0.3543 |
|  | Code Injection | 0.9938 | 0.4697 |
| **One-Class SVM** | SQL Injection | 0.9664 | 0.9201 |
|  | Fake the Source of Data | 0.9984 | 0.7477 |
|  | HTTP Response Splitting | 0.9665 | 0.5885 |
|  | Path Traversal | 0.9401 | 0.4849 |
|  | Code Injection | 0.9994 | 0.4651 |
| **LOF** | SQL Injection | 0.9634 | 0.9300 |
|  | Fake the Source of Data | 0.9979 | 0.7853 |
|  | HTTP Response Splitting | 0.9073 | 0.6103 |
|  | Path Traversal | 0.9314 | 0.5324 |
|  | Code Injection | 0.9894 | 0.5142 |

</div>

Trong 5 loại tấn công, MSLG-CAE và LSTM-AE cho kết quả ổn định nhất, đặc biệt với SQL Injection và Fake the Source of Data khi Recall và F1 đều cao. OCSVM và LOF vẫn duy trì khả năng phát hiện khá tốt, trong khi Isolation Forest kém ổn định hơn ở một số nhãn. Các nhóm như HTTP Response Splitting, Path Traversal và Code Injection có Recall rất cao nhưng F1 thấp hơn, cho thấy vẫn tồn tại nhiều dự đoán nhầm. Kết quả này cũng chịu ảnh hưởng từ việc chọn ngưỡng T* theo F2, vốn ưu tiên Recall nên mô hình có xu hướng nhạy hơn với Attack và chấp nhận tăng False Positive. Nhìn chung, MSLG-CAE vẫn giữ F1 nhỉnh hơn hoặc tương đương LSTM-AE ở phần lớn các nhãn.
<div align="center">



![t-sne](images/sv1_tsne.png)

<i>Hình 2.1: Bảng metricsBiểu đồ t-SNE phân bố không gian đặc trưng giữa 2 nhãn benign/attack</i>

</div>

Biểu đồ t-SNE cho thấy các mẫu Benign và Attack có xu hướng hình thành một số cụm cục bộ, nhưng mức độ chồng lấn giữa hai nhóm vẫn khá lớn. Một số vùng có mật độ Attack cao hơn, trong khi Benign xuất hiện xen kẽ ở nhiều cụm, đặc biệt tại khu vực trung tâm và phía dưới của không gian biểu diễn. Điều này cho thấy latent space của MSLG-CAE có sự tổ chức nhất định giữa các mẫu, nhưng chưa thể hiện sự phân tách rõ ràng giữa Benign và Attack. Vì t-SNE chủ yếu dùng để trực quan hóa cấu trúc dữ liệu trong không gian thấp chiều, kết quả này nên được xem như một quan sát bổ sung cho các chỉ số định lượng
