
---
## *Tuần 10*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái


---

## DANH MỤC

### 1. [Cập nhật các case so sánh mô hình](#index1)
### 2. [Cập nhật tình tình ablation study](#index2)
### 3. [Khả năng phân tách lớp normal/attack biêu diễn ẩn](#index3)

---

### *(\*) Tuần chủ yếu thực hiện thêm các case cho các pipeline thí nghiệm*

<a id="index1"></a>
### 1. Cập nhật các case so sánh mô hình

- Kịch bản 1: Tham chiếu kết quả từ các tuần trước [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/tree/main/models/week9/sv1_01)]

- Kịch bản 2: Tinh chỉnh lại phần tiền xử lý vocabulary chỉ được xây từ ký tự xuất hiện trong Train-benign. Ký tự chỉ có ở Validation/Test không làm vocabulary biết thêm, khi mã hóa chúng được chuyển thành <UNK>. Tuning lại các siêu tham số. chỉnh mức ràng buộc FPR ở threshold từ 0.1 sang 0.122. [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/tree/main/models/week9/sv1_01)]

- Kịch bản 3: Giảm số lượng mẫu ở train từ 70% xuống 25%  [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/tree/main/models/week9/sv1_01)]


<div align="center">

![3ver](images/sv1_recall_baseline_3_versions.png)

<i>Hình 1.1: Recall 3 kích bản so sánh baseline</i>

</div>

Các lần đó trước fine-tune tạo lợi thế quá rõ cho MSLG-CAE ảnh hưởng đến kết quả của so sánh, xây dựng thêm các kịch bản như bỏ fine-tune và mọi mô hình đều dùng 30 epochs, kết quả cho thấy MSLG-CAE yêu hơn hẳn LSTM-AE, nếu đặt FPR là 0.1 MSLG-CAE đâu đo ngang bằng ở Isolation Forest Khi giảm số lượng mẫu train ở kịch bản 3, mô hình dễ bị lệch mạnh và yếu hơn cả Isolation Forest

    Mặc khác thì khi tinh chỉnh lại learning rate, và tăng số epoch tối đa train là 60, checkpoint tốt nhất cho MSLG-CAE được chọn ở epoch 46, trong code quan sát được khả năng tìm ra checkpoint của LSTM-AE nhanh hơn MSLG-CAE không cần đạt đến epoch 30 
	


<a id="index2"></a>
### 2. Tối ưu thời gian huấn luyên mô hình học máy OCSVM

<div align="center">

![ablation](images/sv1_test_ablation_4cfg.png)

<i>Hình 2.1:  Ablation Study 4 cấu hình</i>


</div>

Tương tự cấu hình ở kịch bản 2 - FPR threshold 0.122, với MS-CAE (Cấu hình multi-scale), MSLG-CAE (Cấu hình thêm latent gate), C3 (Thêm Loss Sparse và Latent Consistency), C4 (Bật cơ chế thích nghi Loss). Ngoài trong biểu đồ, code còn thêm 3 cấu hình CNN-AE để so sánh. Ở cải thiện chỉ số chủ yếu nằm ở việc bổ sung $L_{con}$ và $L_{sparse}$ và đã được đề cập nhật ở các lần báo cáo tiến độ trước. C1 và C2 chủ yếu tác động đến sự thay đổi metric của C3 như thành phần bổ trợ. Còn về C4 nó vẫn là cấu hình so sánh bổ sung, phần lớn ảnh hưởng bởi khả năng tuning đang khớp  cho cấu hình cố định Fixed Loss, khi đo ở phần 25% train, C4 lại thắng vì lúc này ngưỡng cố định thủ công của C3 không còn thật sự tối ưu nữa 


<a id="index3"></a>
### 3. Khả năng phân tách lớp normal/attack biêu diễn ẩn

<div align="center">

![ablation](images/sv1_tsne.png)

<i>Hình 3.1: Biểu đồ t-SNE</i>


</div>
Tham chiếu trên không gian giảm chiều các biểu diễn ẩn về 2D, ở ba cấu hình C1, C2, C3 ablation study chủ yếu là thay đổi vị trí các mẫu biểu diễn ẩn, vẫn bị lẫn lộn mạnh, cho thấy các cấu hình thêm vào không đủ chứng minh rằng nó sẽ giúp phân tách benign và attack rõ rệt. Mặc khác nếu nhìn ở C1, C2 sẽ xuất hiện các mẫu li ti rời rạc, C3 lại gom lại thành 2 vùng nhưng cả hai vẫn đều chống lấn cả 2 loại.



