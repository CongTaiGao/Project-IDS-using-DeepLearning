
---
## *Tuần 4: Tích hợp đa tỷ lệ trên mô hình baseline (MS-1d-CNN-AE) và cổng điều tiết đặc trưng*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb)

Thực hiện SV1: Cao Thông Thái

---

### Mục tiêu:

Lập trình các nhánh Tích chập 1D Đa tỷ lệ — 3 nhánh song song với kernel size KHỞI ĐIỂM là 3, 5, 7, tương ứng bắt các mẫu ký tự ngắn, trung bình và dài hơn. Tinh chỉnh dựa trên kết quả thực nghiệm trên tập Validation

---

## DANH MỤC

### 1. [Multi-scale 1d-CNN-AE](#index1)
### 2. [Đánh giá và so sánh với baseline khi huấn luyện sử dụng MSE](#index2)


---

<a id="index1"></a>
### 1. Multi-scale 1d-CNN-AE

Mô hình 1d-CNN-AE được chuyển đổi từ đơn tỷ lệ sang đa tỷ lệ (Multi-scale) để thử nghiệm và quan sát đánh giá giả thuyết rằng việc đồng thời khai thác các đặc trưng ẩn từ những mẫu ký tự có phạm vi khác nhau, từ ngắn đến dài, có thể cải thiện độ chính xác của mô hình

Các thay đổi cụ thể bao gồm:

- Từ 1 khung tỷ lệ duy nhất (VD: `kernel_size=4`) sang nhiều kích thước khác nhau (VD: 3 khung `kernel_size=(3,5,7)`) chạy song song
- Tạo nhánh cho mỗi kernel thực hiện trả về số lượng kênh tương ứng (VD: `branch_channels=(12,12,8)` cho `kernel_size=(3,5,7)`) sau đó được hợp nhất để biểu diễn đa tỷ lệ

***Mã nguồn***
```bash
class MS1DCNNAE(nn.Module):
    def __init__(self, vocab_size, embedding_dim=16, branch_channels=(12, 12, 8), channels=(32, 64), kernels=(3,5,7), pad_index=0):
        super().__init__()
        self.vocab_size, self.kernels, self.branch_channels = vocab_size, tuple(kernels), tuple(branch_channels)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv1d(embedding_dim, width, kernel, 2, kernel // 2), nn.ReLU()) for kernel, width in zip(kernels, branch_channels)])
        self.encoder = nn.Sequential(nn.Conv1d(sum(branch_channels), channels[1], 4, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose1d(channels[1], channels[0], 4, 2, 1), nn.ReLU(), nn.ConvTranspose1d(channels[0], vocab_size, 4, 2, 1))
```
<div align="center">


<i>Code: Mô hình MS-1d-CNN-AE</i>

</div>




---
<a id="index2"></a>
### 2. Đánh giá và so sánh với baseline khi huấn luyện sử dụng MSE

Giữ nguyên các thông số cơ bản của mô hình baseline tuần 3 (1d-CNN-AE)


- Embedding: 16 chiều
- Encode: Có các giá trị tham số đặt như sau
    
- Kênh Input = số chiều biểu diễn ký tự (16)

- Kênh Output lớp 1: 32 kênh

- Kênh Output lớp 2: 64 kênh

- Kích thước kernel: 4

- Hàm kích hoạt được sử dụng: ReLU

- Hàm điều chỉnh mất mát: MSE

Áp dụng cơ chế huấn luyện đã được lập trình ở tuần 3 cho cả hai mô hình

- seed = 523; Learning rate = 0.001 ; Weight decay = 0.0; threshold = 15; epoch = 30 kèm cơ chế early stopping

Multi-scale sẽ được áp dụng trên lớp 1, sử dụng `branch_channels=(12,12,8)` để đưa ra ouput = 32 kênh tương ứng với baseline



So sánh sẽ thử nghiệm trên các tập validation và test với các kích thước kernel khác nhau theo các case dưới đây:

**Case 1:** [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week4/sv1_week4_05_notebook.ipynb)]



- MS: 3 kernel tỷ lệ 2, 4, 6 ở layer 1, kernel tỷ lệ 4 ở layer 2 
- Baseline: kernel tỷ lệ 4 ở 2 layer
<div align="center">

![Case 1](images/sv1_case1.png)

<i>Kết quả đo lường case 1</i>

</div>

***Nhận xét***: Case sử dụng size 4 ở tất cả layer để cho phép so sánh gần công bằng với baseline. Kết quả cho thấy mô hình có cải thiện ở toàn bộ chỉ số đánh giá. Tuy nhiên phần Recall lại thấp hơn baseline ở trên tập test cho thấy sự cải thiện không đồng đều trên tất cả các chỉ số. Mức giảm Recall tương đối nhỏ, trong khi ROC-AUC có mức cải thiện rõ rệt hơn so với các metric còn lại. Kết quả này cho thấy kiến trúc Multi-scale có tiềm năng cải thiện khả năng phân biệt tổng thể giữa mẫu bình thường và bất thường, nhưng chưa thể khẳng định vượt trội hoàn toàn so với baseline chỉ từ cấu hình thử nghiệm này.


**Case 2:** [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week4/sv1_week4_06_notebook.ipynb)]


- MS: 3 kernel tỷ lệ 3, 5, 7 ở layer 1, kernel tỷ lệ 4 ở layer 2 
- Baseline: kernel tỷ lệ 4 ở 2 layer


<div align="center">

![Case 2](images/sv1_case2.png)

<i>Kết quả đo lường case 2</i>

</div>

***Nhận xét***: Khi áp dụng ba kernel tỷ lệ (3,5,7) tại layer đầu tiên và giữ kernel 4 tại layer thứ hai, mô hình Multi-scale cho kết quả cải thiện trên toàn bộ các chỉ số đánh giá của tập test so với baseline sử dụng kernel 4 ở cả hai layer. Trong đó, Recall tăng từ 0.8829 lên 0.8840, F1-score tăng từ 0.8320 lên 0.8326, và ROC-AUC tăng từ 0.7080 lên 0.7120. Mặc dù mức cải thiện của Accuracy, Precision, Recall và F1-score còn nhỏ, sự cải thiện đồng thời trên các chỉ số cho thấy việc khai thác song song ở layer đầu có tiềm năng giúp mô hình thu nhận đặc trưng ký tự ở nhiều phạm vi tốt hơn so với cấu hình đơn tỷ lệ.

**Case 3:** [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week4/sv1_week4_08_notebook.ipynb)]

- MS: 3 kernel tỷ lệ 3, 5, 7 ở layer 1, kernel tỷ lệ 3 ở layer 2 
- Baseline: kernel tỷ lệ 3 ở 2 layer


<div align="center">

![Case 3](images/sv1_case3.png)

<i>Kết quả đo lường case 3</i>

</div>

***Nhận xét***: Với cấu hình Multi-scale sử dụng các kernel (3,5,7) tại layer đầu và chuyển từ 4 sang kernel 3 tại layer thứ hai, mô hình không cho thấy sự cải thiện so với baseline. Trên tập test, toàn bộ các chỉ số Accuracy, Precision, Recall, F1-score và ROC-AUC đều giảm. Kết quả cho thấy việc bổ sung cơ chế Multi-scale không mặc nhiên cải thiện hiệu quả mô hình; hiệu quả còn phụ thuộc vào cấu hình tỷ lệ phù hợp so với tập dữ liệu dùng huấn luyện và cấu hình các layer tiếp theo. Trong trường hợp này, việc sử dụng kernel 3 tại layer thứ hai chưa thật sự hiệu quả để tạo được sự kết hợp phù hợp với các đặc trưng đa tỷ lệ (3,5,7) được trích xuất ở layer đầu.


**Case 4:** [[Link](https://github.com/CongTaiGao/Project-IDS-using-DeepLearning/blob/test/src/snapshots/week4/sv1_week4_09_notebook.ipynb)]

- MS: 3 kernel tỷ lệ 3, 5, 7 ở layer 1, kernel tỷ lệ 4 ở layer 2, channels=(768,69), branch_channals=(256,256,256), embedding_dim=32
- Baseline: kernel tỷ lệ 4, channels=(768,64), embedding_dim=64


<div align="center">

![Case 4](images/sv1_case4_1.png)

<i>Kết quả đo lường case 4</i>

</div>

***Nhận xét***: Ở Case này, các tham số được điều chỉnh nhằm khai thác tối đa khả năng của từng mô hình. Kết quả bước đầu cho thấy cả Baseline và Multi-scale đều đạt các chỉ số tương đối tốt trên tập Validation và Test. Trên tập Test, Baseline đạt Accuracy 86,07%, Precision 86,44%, Recall 96,77%, F1-score 91,32% và ROC-AUC 93,50%. Multi-scale đạt Accuracy 87,33%, Precision 87,23%, Recall 97,53%, F1-score 92,09% và ROC-AUC 94,91%. Quan sát sơ bộ cho thấy Multi-scale có xu hướng nhỉnh hơn Baseline trên các chỉ số đánh giá, trong đó mức chênh lệch thể hiện rõ hơn ở ROC-AUC và F1-score. Bên cạnh đó, kết quả giữa Validation và Test của cả hai mô hình khá gần nhau, cho thấy hiệu năng bước đầu có sự ổn định giữa hai tập dữ liệu.










