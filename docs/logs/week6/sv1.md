
---
## *Tuần 6*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái


---

## DANH MỤC

### 1. [Biểu đồ loss và Gradient weight](#index1)

### 2. [Các phương án lựa chọn](#index2)



### 3. [[Preview] Ablation Study 4 cấu hình](#index3)


---

<a id="index1"></a>
### 1. Biểu đồ loss và Gradient weight 
<div align="center">

![loss](images/sv1_week6_lossgraph.png)

<i>Đồ thị hội tụ trên tập Train và Validation </i>

</div>

Biểu đồ hội tụ dùng để quan sát khả năng giảm loss ở tập train và validation với 30
epochs của mô hình MSLG-CAE. Hiện tại biểu đồ cho thấy train giảm mạnh ở train
với các epochs đầu tiên nhưng rồi khoảng epoch 3, 4 trở đi giảm đều tương tự
Validation. Trong đó độ hội tụ của train luôn giữ 1 khoảng cách đáng kể so với
Validation

<div align="center">

![clipping](images/sv1_week6_gradientclipping.png)

<i>Đồ thị Gradient Norm tổng quát với mức trần</i>

</div>


Ngưỡng hiện tại mặc định đặc là 1, trong thời gian sau sẽ điều chỉnh theo các ngưỡng khác nhau và quan sát

Tuy nhiên khi điều chỉnh động lực cần thay đổi nhiều động lực khác nhau

<div align="center">



![r&c](images/sv1_week6_gradnorm_trich.png)

<i>Đồ thị Gradient Norm trên Encoder </i>

</div>


<a id="index2"></a>
### 2. Các phương án lựa chọn 
Theo kế hoạch đã định gồm 3 phương án:

- Phương án A: Gate theo multiplicative

$$
z_{tilde} = g*z
$$

- Phương án A': Gate theo Highway

$$
z_{tilde} = (1-g)*z + g*h(z)
$$

- Phương án B: Fallback

$$
L = L_{rec} + \lambda * L_{cons}
$$

| Phương án                      |               Precision |              Recall |                  F1 |                      F2 |
| ------------------------------ | ----------------------: | ------------------: | ------------------: | ----------------------: |
| Multiplicative, không Adaptive |     0.948736 ± 0.004108 | 0.970737 ± 0.003243 | 0.959602 ± 0.002098 |     0.966250 ± 0.002379 |
| Highway, không Adaptive        |     0.948331 ± 0.003729 | **0.971894 ± 0.002835** | **0.959961 ± 0.001577** | **0.967084 ± 0.001898** |
| Multiplicative + Adaptive      |     0.947767 ± 0.004021 | 0.958848 ± 0.008987 | 0.953252 ± 0.004487 |     0.956596 ± 0.007033 |
| Highway + Adaptive             | **0.951527 ± 0.004206** | 0.958838 ± 0.003657 | 0.955167 ± 0.003727 |     0.957366 ± 0.003630 |

Trong kết quả này dự tính sẽ lấy theo 5 seeds cố định  (986923, 553058, 217872, 778667, 175094) để đánh giá cân bằng hơn. Nhưng với trường hợp (Highway + Adaptive) do vẫn chưa chạy kịp nên tạm thời lấy 1 kết quả seeds ngẫu nhiên

Ngoài ra còn phương án khác như B vẫn chưa có con số hợp lý nên bảng trên tạm thời tham khảo và có thể đối chiếu với thí nghiệm tiếp tục ở tuần sau.

**Đánh giá**: Sơ bộ về 2 phương án A và A’, Recall có phần dao động mạnh đối với trường hợp mạnh với <Mul + adaptive>, nhưng trường hợp <High + Không adaptive> lại mạnh ở 3 chỉ số Recall, F1, F2 và mức độ dao động std cũng thấp hơn. Đối với cấu hình Adaptive đang cho thấy có lúc cải thiện, có lúc không nhưng điểm chung là có hiệu ứng làm tăng độ lệch std.

<a id="index3"></a>
### 3. [Preview] Ablation Study 4 cấu hình


<div align="center">

![4c_mul](images/sv1_mul_4c.png)

<i>Kết quả preview 4 cấu hình với hướng A </i>

</div>



<div align="center">

![4c_high](images/sv1_high_4c.png)

<i>Kết quả preview 4 cấu hình với hướng A'  </i>

</div>


**Đánh giá**: Cả phương án A và A’ đang bù trừ cho nhau khá nhiều nên chưa đủ để kết luận phương án nào tốt hơn. Tuy nhiên ở trường hợp cấu hình 4 của hướng A’ adaptive đang cho thấy cải thiện đáng kể ở một số metrics, trong khi A lại đi xuống. Đặc biệt adaptive lại giúp tăng rất mạnh chỉ số Precision nhưng lại trade-off các chỉ số khác

Tuy nhiên, ngoài các chỉ số như trong hình. Thí nghiệm đôi lúc  thích nghi ghi nhận đạt ở mức trần 1.0 liên tục - tức nó ko có dao động nhất định vô tình gần bằng với fixed composite loss nên hiện tại có nhiều nghi vấn rằng cơ chế adaptive vẫn chưa thể hiện được chức năng của nó, do đó trong thời gian tới cần thời gian để kiểm chứng thêm bằng 1 số trường hợp khác



