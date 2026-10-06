
---
## *Tuần 9*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái


---

## DANH MỤC

### 1. [Điều chỉnh ngưỡng T*](#index1)

### 2. [Tối ưu thời gian huấn luyên mô hình học máy OCSVM](#index2) 

### 3. [Cơ chế adaptive loss giữa SR-BH20 & CISC2010](#index3)



---

<a id="index1"></a>
### 1. Điều chỉnh ngưỡng T*

Điều chỉnh ngưỡng $T^*$ theo $\beta$ = 1 và áp dụng ràng buộc FPR <= 0.1 

<div align="center">

![baselinew9](images/sv1_baseline_w9.png)

<i>Hình 1.1: Bảng metrics  T* chọn trên Validation, β=1,0 và FPR <= 0.1</i>

</div>

Khi áp dụng ràng buộc FPR, $T^*$ được điều chỉnh để ưu tiên ít False Positive,
có thể thấy rõ Precision nằm khoảng 0.96 \~ 0.97, ở ngưỡng này do SV2 đề xuất, cả 2
metrics chính Precision, Recall đều nằm ở khoảng 0.96 \~ 0.97 nhưng sẽ ưu tine Benign trước (thấy rõ ở CNN-AE).

Kết quả huấn luyện 3 mô hình học sâu này đã lưu thành file checkpoint .pth để tái sử dụng [[Link checkpoint](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/tree/main/models/week9/sv1_01)]



<a id="index2"></a>
### 2. Tối ưu thời gian huấn luyên mô hình học máy OCSVM

Sau khi đo thời gian huấn luyện, nhận thấy các lần huấn luyện OCSVM đang chiếm quá nhiều thời gian nhưng metric lại không quá mạnh so với các mô hình còn lại. Do đó đã tìm và điều chỉnh cấu hình các siêu tham số trade off metric ở mức không quá mạnh nhưng đổi lại thời gian huấn luyện đã giảm xuống trung bình còn (30~40 giây/seed)

<div align="center">

![base_ocsvm](images/sv1_ocsvm_time.png)

<i>Hình 2.1: Thời gian, T*, Precision, Recall ban đầu</i>

![opt_ocsvm](images/sv1_ocsvm_time_op.png)

<i>Hình 2.2: Thời gian, T*, Precision, Recall sau khi tối ưu</i>

</div>


<a id="index3"></a>
### 3. Cơ chế adaptive loss giữa SR-BH20 & CISC2010 

#### [[Link code CISC2010](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week9/sv1_week9_notebook_cisc2010.ipynb)] [[Link code SR-BH20](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week8/sv1_week8_04_notebook.ipynb)]


 thử trường hợp đổi sang 1 tập dữ liệu có sẵn khác là CISC2010, mặc dù cùng là log HTTP nhưng có thể xảy ra sai khác do hai kiểu định dạng ảnh hưởng đến tiền xử lý (.txt và .csv), đồng thời trọng số, siêu tham số hiện tại đang cấu hình thiên mạnh về cho SR-BH20 để đạt kết quả cao nhất (Cấu hình 3). Trường hợp sai khác này tại hình 2.5 khi so sánh với cấu hình 3 và 4 (lần lượt là Fixed và Adaptive) thì Adaptive đang khả quan cho tập dữ liệu CISC2010. Mặc khác các phát hiện nhiều tuần trước trên tập SR-BH20 lambda thích nghi bị ghim ngay ngưỡng 1.0 (Không thay đổi trong suốt huấn luyện) cho thấy cơ chế Adaptive không phải không cải thiện mà còn phụ thuộc vào mẫu dữ liệu, tiền xử lý, tối ưu siêu tham số huấn luyện, ngưỡng Threshold, Cách xây dựng cơ chế...v.v. Đối với phạm vi dữ liệu là SR-BH20 và cách huấn luyện hiện tại của đề tài thì Cấu hình 4 đang không cho tín hiệu phát huy hiệu quả như CISC2010 (Do đó có thể xem Adaptive là thí nghiệm bổ sung)

Ngoài ra cũng ở code hiện tại với SR-BH20 sau khi điều chỉnh ngưỡng $T*$ và giảm epochs ở ablation study từ 30 -> 10 cũng đang ghi nhận tương tự như hình 2.5


<div align="center">


![Ablation beta 1](images/sv1_SRBH20.png)

<i>Hình 3.1: Metrics ablation study trên SR-BH20</i>

</div>

<div align="center">

![Ablation beta 2](images/sv1_CISC2010.png)

<i>Hình 3.2: Metrics ablation study trên CISC2010</i>

</div>


