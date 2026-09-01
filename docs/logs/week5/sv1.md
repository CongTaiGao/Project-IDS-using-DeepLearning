
---
## *Tuần 5: Tích hợp hàm Latent Consistency loss sau gate, xây dựng Composite loss cố định và hàm thích nghi trọng số (Adaptive Weighting)*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb), [composite_loss.py](../../../src/python/week5/composite_loss.py)

Thực hiện SV1: Cao Thông Thái

---

### Mục tiêu:

Lập trình Latent Consistency Loss trên mô hình MS-1d-CNN-AE

---

## DANH MỤC

### 1. [Latent Consistency loss sau gate](#index1)
### 2. [Ablation study:  4 cấu hình](#index2)


---

<a id="index1"></a>
### 1. Latent Consistency loss sau gate

Trong giai đoạn này, đã tiến hành lập trình hàm Latent Gate Loss gồm ba thành phần chính: Reconstruction Loss, Latent Consistency Loss và Sparsity Loss.

Đầu tiên, dữ liệu đầu vào x được đưa qua Encoder để thu được latent:

$$
z = Enc(x)
$$ 

Gate được áp dụng lên latent để tạo latent sau Gate:

$$
z_g = g(z) * z
$$

Đồng thời, từ mẫu gốc x, một mẫu tăng cường nhẹ x_prime được sinh ra thông qua hàm augmentation. Mẫu này được đưa qua cùng Encoder và Gate:
$$
\begin{aligned}
z_{\text{prime}} &= Enc(x_{\text{prime}}) \\
z_{g_{\text{prime}}} &= g(z_{\text{prime}}) \odot z_{\text{prime}}
\end{aligned}
$$

Latent Consistency Loss được tính trên hai latent sau Gate:

$$

L_{\text{con}} = \left\| z_g - z'_g \right\|_2^2

$$

Tương ứng với:
$$
L_{\text{con}} =
\left\|
g(Enc(x)) \odot Enc(x)
-
g(Enc(x')) \odot Enc(x')
\right\|_2^2
$$

Reconstruction Loss được tính từ đầu ra tái tạo của Decoder:

$$
\begin{aligned}
\hat{x} &= Dec(z_g) \\
L_{\text{rec}} &= \left\| x - \hat{x} \right\|_2^2
\end{aligned}
$$

Sparsity Loss được tính trực tiếp trên giá trị đầu ra của Gate:

$$
L_sparse = ||g(z)||_1
$$

Cuối cùng, các thành phần loss được kết hợp thành hàm loss tổng:

$$
L_{\text{total}}
=
L_{\text{rec}}
+
\lambda_{\text{con}} L_{\text{con}}
+
\lambda_{\text{sparse}} L_{\text{sparse}}
$$

***Mã nguồn***
```bash
def augment_char_ids(input_ids, probability=0.05, pad_index=0, unk_index=1):
    mask = (torch.rand(input_ids.shape, device=input_ids.device) < probability) & input_ids.ne(pad_index)
    return input_ids.masked_fill(mask, unk_index)
```

<div align="center">


<i>Hàm tạo dữ liệu tăng cường</i>

</div>

Sử dụng để tạo mẫu dữ liệu tăng cường từ dữ liệu đầu vào ban đầu. Một tỷ lệ nhỏ token được chọn ngẫu nhiên theo xác suất probability (mặc định đang là 5%) và thay thế bằng token `UNK`, trong khi các vị trí `PAD` được giữ nguyên.


```bash
def fixed_composite_loss(reconstruction, target, z_tilde, z_tilde_prime, gate, lambda_con=0.1, lambda_sparse=1e-3):
    losses = {"L_rec": F.mse_loss(reconstruction, target), "L_con": F.mse_loss(z_tilde, z_tilde_prime), "L_sparse": gate.abs().mean()}
    losses["L_total"] = losses["L_rec"] + lambda_con * losses["L_con"] + lambda_sparse * losses["L_sparse"]
    return losses
```


<div align="center">


<i>Hàm tính Fixed Composite Loss</i>

</div>


Hàm fixed_composite_loss() thực hiện tính ba thành phần loss gồm Reconstruction Loss $L_\text{rec}$, Latent Consistency Loss $L_\text{con}$ và Sparsity Loss $L_\text{sparse}$. Sau đó, các thành phần này được kết hợp theo các hệ số trọng số cố định lambda_con và lambda_sparse để tạo thành loss tổng $L$ tổng phục vụ quá trình huấn luyện mô hình.

**Trong đó:**

* `lambda_con`: kiểm soát mức ảnh hưởng của Latent Consistency Loss. Tăng giá trị giúp latent của mẫu gốc và mẫu tăng cường gần nhau hơn; giảm giá trị làm ràng buộc này yếu đi.
* `lambda_sparse`: kiểm soát mức ảnh hưởng của Sparsity Loss. Tăng giá trị thúc đẩy Gate đóng nhiều hơn; giảm giá trị khiến Gate giữ nhiều đặc trưng hơn.

Các giá trị này được lựa chọn thực nghiệm để cân bằng giữa khả năng tái tạo, tính nhất quán của latent và độ thưa của Gate.


---
<a id="index2"></a>
### 2. Ablation study

So sánh 4 cấu hình cho mô hình CNN-AE bao gồm:
- Cấu hình 1: Bản tiểu chuẩn 1d-CNN-AE, giữ nguyên siêu tham số theo tuần 4
- Cấu hình 2: Thêm cơ chế đa tỷ lệ Multi-scale (MS-1d-CNN-AE), giữ nguyên siêu tham số theo tuần 4
- Cấu hình 3: Thêm gate $g$ lọc, điều tiết các biểu diễn đặc trưng $z$, giữ nguyên siêu tham số
- Cấu hình 4: Hiện tại, thêm fixed composite loss để kiểm soát khả năng thích ứng của gate

Các thông số học như:
- epoch, learning rate, weight_decay, threshold... được giữ nguyên ở các ablation và như các tuần trước
- Các tham số loss mới: 
lambda_con =  0.001, lambda_sparse = 1e-5, augment_probability = 0.05

**Case 1: Thực hiện trên Telsa T4 16GB Colab** [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week5/sv1_week5_01_notebook_colab.ipynb)]


<div align="center">

![Case 1](images/sv1_ablation_gate_loss_colab.png)

<i>Kết quả ablation trên Colab</i>

</div>

**Case 2: Thực hiện trên RTX 4060 8GB local** [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week5/sv1_week5_01_notebook_local.ipynb)]




<div align="center">

![Case 2](images/sv1_ablation_gate_loss_local.png)

<i>Kết quả ablation trên local</i>

</div>

***Nhận xét***: Ở cấu hình 3, Gate có khả năng hỗ trợ chọn lọc một số đặc trưng latent, tuy nhiên hiệu quả của cơ chế này còn phụ thuộc vào đặc điểm dữ liệu và điều kiện huấn luyện, nên trong một số trường hợp có thể không mang lại cải thiện. Ở cấu hình 4, Latent Consistency Loss và Sparsity Loss được bổ sung nhằm cung cấp thêm tín hiệu điều chỉnh cho quá trình học của Gate, giúp cơ chế chọn lọc đặc trưng có định hướng và thích nghi hơn với dữ liệu đang huấn luyện. 

**Tuy vậy, mức độ hiệu quả cuối cùng vẫn phụ thuộc vào phân bố dữ liệu và các hệ số loss được lựa chọn.**

---

### **Preview** [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week7/sv1_week7_p01_notebook_colab.ipynb)]

Để có góc nhìn rõ hơn về đề, một số công việc so sánh, thử nghiệm của các tuần tiếp theo được thực hiện trước cơ bản bao gồm

- Chỉnh động lực phân loại dựa vào ngưỡng T* (Threshold) theo chỉ số F1
- Thử 1 số baseline học máy bao gồm Isolation Forest, OCSVM và với LOF (Thư viện skitlearn) và mô hình đề xuất hiện tại ở cấu hình 4 được đặt tên tạm là MSLG-CAE
- Ma trận phân tích FP và FN



<div align="center">

![baseline_comparision](images/sv1_preview_compare.png)

<i>Kết quả preview các baseline học máy và mô hình đề xuất</i>

</div>




<div align="center">

![preview_matrix_confusion](images/sv1_preview_cmatrix.png)

<i>Ma trận phân tích nhầm lẫn</i>

</div>

Nhìn qua ta thấy mô hình đề xuất có các chỉ số thắng hơn so với các baseline. Tuy nhiên do là preview nên phần Isolation Forest đang cho thấy chưa phát huy khả năng của nó khiến cho mô hình quá nhạy. Nhưng điều này cho thấy mô hình đề xuất có khả năng sẽ không hẳn sẽ mạnh hơn các mô hình học máy thông thường vì còn nghi vấn sẽ còn phù thuộc vào dữ liệu và các điều kiện khác mà nó sẽ học và thực nghiệm (Sẽ có lúc nó mạnh hơn hoặc sẽ yếu hơn các mô hình học mảy tùy theo trường hợp) điển hình ở đây là số lượng mẫu đoán đúng cao nhất vẫn là LOF. Mặc dù như vậy nhưng mô hình đề xuất vẫn cho thấy có kỳ vọng sẽ bắt được 1 số mẫu mà mô hình học máy sẽ bỏ qua.











