> ## GHI CHÚ NỘI BỘ — KHÔNG PHẢI BÁO CÁO TUẦN
>
> **Trạng thái: LƯU TRỮ. Số liệu trong file này đã lỗi thời, đừng trích dẫn.**
>
> Soạn ngày **01/09/2026**, khi đang rà soát lại nền đánh giá sau phản hồi của GVHD cho báo cáo Tuần 4.
> Ban đầu đặt nhầm là "Tuần 6"; theo lịch nhóm thì Tuần 5 kéo dài 24/8 – 6/9/2026 (nghỉ lễ 2/9),
> nên toàn bộ nội dung này thuộc **Tuần 5**. Đã chuyển khỏi `docs/logs/week6/` để không đụng
> đường dẫn của log Tuần 6 thật (7/9 trở đi).
>
> **Vì sao số liệu lỗi thời:** file này đo trên kiến trúc MS-1D-CNN-AE **cũ** (32.964 tham số,
> MSE, ngưỡng percentile-15). Sau đó SV1 đã nâng cấp lên **879.079 tham số**, đổi sang
> Cross-Entropy, kernels (3,9,17), và thay ngưỡng bằng `T*` tối đa F1. Kết quả mới hoàn toàn khác:
>
> | | File này (01/09) | SV1 sau nâng cấp (08/09) |
> | :--- | :---: | :---: |
> | MS-CNN-AE / MSLG-CAE, ROC-AUC | 0,6897 | **0,9756** |
> | Isolation Forest, ROC-AUC | 0,6736 | **0,9741** |
> | One-Class SVM, ROC-AUC | 0,6370 | **0,9536** |
>
> **Phần vẫn còn giá trị** (đã được xử lý hoặc vẫn đúng):
> - Mục 3.1 — vì sao ngưỡng `percentile-15` làm mọi so sánh mất ý nghĩa. **Đã khắc phục:**
>   SV1 chuyển sang `T*` tối đa F1 trên Validation.
> - Mục 3.4 — log Tuần 2 mô tả dataset 14 trường trong khi thực tế đang dùng bản 3 trường
>   (349.925 × 216, vocab 68). **Vẫn chưa sửa**, cần xử lý trước khi viết Chương 1–2.
> - Mục 3.4 — bảng Pilot Check ghi Cấu hình 1 và 2 cùng 26.692 tham số (số đúng: 22.532).
> - Xác nhận **0% rò rỉ Train→Validation** — vẫn đúng, nên nêu trong báo cáo.
>
> **Có một khuyến nghị SAI trong file này:** mục 3.2 khuyên giữ char-index thô và bỏ đặc trưng
> n-gram cho các baseline cổ điển. Thực nghiệm của SV1 đã bác bỏ — n-gram (CountVectorizer 2-3)
> kèm PCA + QuantileTransformer đưa Isolation Forest từ 0,67 lên 0,97. Đã kiểm chứng lại độc lập
> (tái hiện được 0,9665).
>
> Báo cáo Tuần 5 chính thức: [docs/logs/week5/sv2.md](../logs/week5/sv2.md)

---
---
## *Tuần 6: Rà soát phản hồi GVHD và đối chứng nội bộ trước khi đi tiếp*

Mã nguồn: [notebook.ipynb](../../../src/notebook.ipynb), [gate.py](../../../src/python/week4/gate.py), [dataloader.py](../../../src/python/week3/dataloader.py)

Thực hiện SV2: Phạm Thủy Tiên

---

### Mục tiêu:

Tuần này **không** đặt mục tiêu tạo thành phần kỹ thuật mới. Sau phản hồi của GVHD cho báo cáo Tuần 4 và trao đổi với SV1 về hướng đề tài, SV2 tạm dừng việc bổ sung mô-đun mới để rà soát lại **nền đánh giá** đang dùng - vì nếu quy ước ngưỡng phân loại chưa đúng thì toàn bộ bảng so sánh ở Tuần 4/6/7 đều chưa dùng được, và việc thêm baseline hay ablation lên trên chỉ làm bảng dài hơn chứ không làm nó đúng hơn.

Báo cáo này ghi nhận: nội dung phản hồi, nội dung trao đổi với SV1, và **tiến độ kiểm chứng đang thực hiện**. Đây chưa phải kết luận.

---

## DANH MỤC

### 1. [Phản hồi của GVHD sau báo cáo Tuần 4](#gvhd1)
### 2. [Trao đổi với SV1 về hướng đề tài](#sv1nd2)
### 3. [Kết quả đối chứng sơ bộ - ĐANG KIỂM CHỨNG](#doichung3)
### 4. [Danh sách rà soát đang thực hiện](#checklist4)
### 5. [Những gì CHƯA kết luận trong tuần này](#chuaketluan5)

---

<a id="gvhd1"></a>
### 1. Phản hồi của GVHD sau báo cáo Tuần 4

Ở báo cáo Tuần 4, SV2 có đề nghị GVHD xác nhận cách diễn giải công thức LFG (bước "squeeze" thêm vào trước khi tính `g`, và quy ước dùng trung bình thay vì tổng trong `L_sparse`/`L_con`) để đưa vào Chương 3.

GVHD **không xác nhận trực tiếp**, mà đưa lại bộ tiêu chí để nhóm tự xác định *(ghi lại theo nội dung mail)*:

> "Cái này em sẽ xác định bởi: deploy được không, nó có phá vỡ pipeline không, nó chạy ra độ đo nào, có tồn tại cách nào khác không và so sánh các cách..."

**Cách em hiểu:** Chương 3 không được viết theo kiểu "cách diễn giải này đã được GVHD chấp thuận", mà phải tự chứng minh bằng 4 tiêu chí. Đối chiếu hiện trạng:

| Tiêu chí GVHD nêu | Hiện trạng | Trạng thái |
| :--- | :--- | :---: |
| Deploy được không | Gate ghép giữa Encoder/Decoder, chạy được với `train_epoch()`/`validate_epoch()`/`EarlyStopping` thật (smoke test 3 epoch, Tuần 4 mục 3) | Đã có |
| Có phá vỡ pipeline không | `z_tilde` giữ nguyên shape so với `z`; cờ `use_gate` bật/tắt trên cùng một lớp; sanity check gradient chảy tới `W_g` | Đã có |
| Chạy ra độ đo nào | Đã có F1/F2/ROC-AUC, **nhưng đo ở ngưỡng chưa hợp lệ** (xem mục 3) | Phải làm lại |
| Có cách nào khác không, so sánh các cách | **Chưa có** - mới chỉ hiện thực đúng một cách (SE-squeeze) | Còn thiếu |

Hai tiêu chí đầu đã đáp ứng. Hai tiêu chí sau là phần việc còn lại, và tiêu chí thứ ba nghiêm trọng hơn dự kiến ban đầu.

---

<a id="sv1nd2"></a>
### 2. Trao đổi với SV1 về hướng đề tài

SV1 nêu 4 nội dung khi xem trước phần SV2:

| Nội dung SV1 đề xuất | Phản hồi của SV2 | Trạng thái |
| :--- | :--- | :---: |
| Thêm One-Class SVM và LOF làm baseline cho phần so sánh thông số | Đồng ý - RQ1 cần baseline cổ điển. Có kết quả sơ bộ đáng chú ý ở mục 3 | Đang kiểm chứng |
| Đổi tên mô hình đề xuất thành MSLG-CAE, bỏ adaptive loss, giữ latent consistency loss | Đồng ý bỏ adaptive: smoke test Tuần 5 cho thấy `λ_con` cố định = 1 chạy ổn định, cơ chế GradNorm thêm rủi ro mà chưa chứng minh được lợi ích | Đồng thuận |
| Lo ngại đề tài đang thiên về "tái lập CNN-AE + chồng ablation", giống dạng "AI hứa hẹn cải tiến" | **Lo ngại có cơ sở.** Số liệu của chính nhóm đã cho thấy điều đó (xem mục 3.2, 3.3) | Ghi nhận |
| Băn khoăn việc chỉ dùng 3 trường HTTP, lãng phí các header khác | Quyết định giữ 3 trường là **có bằng chứng** (log Tuần 3 SV1: ROC-AUC ≈ 0,59 → ≈ 0,708 khi bỏ header). Nên nâng lên thành mini-ablation trong Chương 3 thay vì để trong ghi chú cuối log | Đang xử lý |

---

<a id="doichung3"></a>
### 3. Kết quả đối chứng sơ bộ - ĐANG KIỂM CHỨNG

> **CẢNH BÁO:** Toàn bộ số trong mục này là kết quả chạy đối chứng ngày 01/09/2026 trên `datasets/processed/char_level_dataset.npz`, **chưa được chạy lại độc lập**, và **chưa được đưa vào bất kỳ chương nào của báo cáo**. Ghi lại ở đây để theo dõi tiến độ rà soát.
>
> *Giới hạn:* mô hình AE train 8 epoch trên CPU, 1 seed, chưa chạy tới hội tụ đầy đủ (ROC-AUC 0,6897 gần nhưng không trùng khít con số 0,6970 ở log Tuần 4); các baseline cổ điển dùng mẫu con 20.000 để fit và 20.000 để đánh giá, không phải toàn tập.

#### 3.1. Ngưỡng percentile-15 đang làm mọi so sánh mất ý nghĩa

Quy ước ngưỡng tạm `np.percentile(val_scores, 15)` được lấy trên tập Validation **trộn cả Benign lẫn Attack**. Vì tập này có ~75,7% là Attack, ngưỡng đó khiến mô hình gắn cờ "bất thường" cho ~85% mọi mẫu.

Đo trên nhãn Validation thật (12.764 Benign / 39.707 Attack):

| Điểm vận hành | Tỷ lệ gắn cờ | Precision | Recall | F1 | **F2** | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| percentile-15 *(nhóm đang dùng)* | 85,0% | 0,7854 | 0,8822 | 0,8310 | **0,8610** | 74,98% |
| μ + 2σ trên Benign | 19,9% | 0,9579 | 0,2516 | 0,3985 | **0,2951** | 3,44% |
| FPR cố định = 1% | 14,9% | 0,9836 | 0,1930 | 0,3227 | **0,2300** | 1,00% |
| **Hằng số "luôn báo Attack"** *(không học gì)* | 100% | 0,7567 | 1,0000 | **0,8615** | **0,9396** | 100% |
| Điểm ngẫu nhiên + percentile-15 | 85,0% | 0,7566 | 0,8499 | 0,8005 | 0,8294 | 85,04% |

**Vấn đề:** một bộ phân loại hằng số không học gì đạt F2 = 0,9396 và F1 = 0,8615 - **cao hơn mọi con số nhóm từng báo cáo** (tốt nhất: F2 = 0,8634, F1 = 0,8334). Đồng thời mô hình đang báo động giả trên gần 75% lưu lượng lành tính.

Đây không phải lỗi riêng của lần chạy đối chứng: suy ngược từ chính số trong log Tuần 4 (P = 0,7878, R = 0,8847) cho tỷ lệ gắn cờ = `R·prev/P` = 0,8498 và FPR ngụ ý = 74,13% - khớp với percentile-15.

**Hệ quả:** các kết luận A / A' / B trong PILOT CHECK Tuần 6 và bảng baseline Tuần 7 đều được rút ra ở chế độ đo này, nên **tạm treo**, chờ đo lại bằng `T* = μ_e + k·σ_e` trên phần Benign (đúng như kế hoạch Tuần 8 đã dự kiến).

#### 3.2. Xếp hạng khi đo bằng độ đo không phụ thuộc ngưỡng

| Hệ thống | ROC-AUC | AUPRC | Recall @ FPR = 1% |
| :--- | :---: | :---: | :---: |
| *Có giám sát: LogReg trên TF-IDF char 3-5gram* **(trần tham chiếu)** | *0,9960* | *0,9986* | *0,9420* |
| LOF (char-index thô) | 0,8011 | 0,9134 | 0,0787 |
| MS-1D-CNN-AE, không Gate | 0,6897 | 0,8836 | 0,1930 |
| MS-1D-CNN-AE + Gate | 0,6883 | 0,8829 | 0,1907 |
| Isolation Forest (char-index thô) | 0,6736 | 0,8728 | 0,1056 |
| *Chỉ dùng độ dài chuỗi làm điểm bất thường* | *0,6583* | - | - |
| One-Class SVM (char-index thô) | 0,6370 | 0,8634 | 0,1607 |

Ba điểm cần kiểm chứng thêm:

- **Bài toán này gần như tách được hoàn toàn.** Một hồi quy logistic *có nhãn* đạt ROC-AUC 0,9960 và bắt 94,2% tấn công ở mức báo động giả 1%; mô hình one-class hiện tại bắt 19,3%. Khoảng cách ~0,30 ROC-AUC **không phải do bài toán khó** - đây mới là chỗ đề tài có thể tạo đóng góp thật.
- **MS-1D-CNN-AE chỉ nhỉnh hơn heuristic "chuỗi dài hơn thì đáng ngờ hơn"** (0,6897 so với 0,6583). Đúng với lo ngại của SV1 ở mục 2.
- **LOF vượt mô hình đề xuất 0,11 ROC-AUC** nhưng lại kém hơn ở Recall@FPR 1%. Nghĩa là mô hình đề xuất không bị áp đảo hoàn toàn; nó mạnh ở vùng ngưỡng chặt - hiện là điểm khả dĩ nhất để bảo vệ.

**Lưu ý ngược với dự đoán ban đầu:** thử thay char-index thô bằng TF-IDF char n-gram (3-5) + SVD100 cho cả 3 baseline cổ điển thì **kết quả tệ đi rõ rệt** (ROC-AUC 0,35-0,49, dưới mức ngẫu nhiên). Nên **giữ nguyên char-index thô** cho các baseline cổ điển. Nếu chạy lại vẫn khớp, đây là một ablation về biểu diễn đáng đưa vào Chương 3.

#### 3.3. Đóng góp của Gate: nằm trong biên độ nhiễu

Chạy lại Cấu hình 1 vs Cấu hình 2, cùng seed 523, 8 epoch, cùng dữ liệu:

| Chỉ số | Chênh lệch (C2 − C1) |
| :--- | :---: |
| ROC-AUC | −0,0014 |
| AUPRC | −0,0007 |
| F2 tại percentile-15 | +0,0005 |
| Recall tại FPR = 1% | −0,0023 |

Dấu đổi tùy điểm vận hành - khớp với quan sát "3/4 lần nghiêng về Gate" ở log Tuần 4, và củng cố việc **chưa chốt Phương án A hay B**.

#### 3.4. Ba sai lệch phát hiện khi rà soát

| Nội dung | Chi tiết | Xử lý |
| :--- | :--- | :--- |
| Log Tuần 2 mô tả dataset khác dataset đang dùng | `.npz` hiện tại là bản **3 trường**: 349.925 mẫu × 216, vocab 68, tỷ lệ 24,32% / 75,68%. Log Tuần 2 và dàn ý Chương 1-2 vẫn ghi số bản 14 trường: 534.460 × 800, vocab 69, 31,88% / 68,12% | Phải cập nhật trước khi nộp |
| Bảng Pilot Check ghi Cấu hình 1 và 2 cùng 26.692 tham số | `use_gate=False` vẫn khởi tạo `gate_module` nên `sum(p.numel())` đếm cả 4.160 tham số không dùng. Số đúng cho Cấu hình 1 là **22.532**. Gate *thực sự* bị tắt trong `forward()` - đây chỉ là lỗi đếm, không phải lỗi thí nghiệm | Sửa bảng |
| Cắt cụt ở MAX_LEN = 216 lệch về phía Attack | Benign dài trung bình 93,8 ký tự (0,04% bị cắt); Attack 119,1 ký tự (**6,13%** bị cắt) | Cần đánh giá ảnh hưởng |

**Một điểm xác nhận tích cực:** giải mã ngược toàn bộ chuỗi và đối chiếu Train-benign với Validation cho **0 / 52.471 (0,00%)** trùng khít - cơ chế chia theo nhóm trong `dataloader.py` hoạt động đúng, không có rò rỉ dữ liệu. Đây là điểm mạnh thật, nên nêu trong báo cáo.

---

<a id="checklist4"></a>
### 4. Danh sách rà soát đang thực hiện

Xếp theo mức ảnh hưởng: P1 làm thay đổi kết luận, P2 làm thay đổi con số trong báo cáo, P3 là bổ sung.

| # | Mức | Nội dung | Trạng thái |
| :---: | :---: | :--- | :---: |
| 1 | P1 | Thay ngưỡng percentile-15 bằng `T* = μ_e + k·σ_e` trên phần Benign của Validation | Đang làm |
| 2 | P1 | Báo cáo lại toàn bộ bằng ROC-AUC, AUPRC và Recall @ FPR = 1% | Đang làm |
| 3 | P1 | Đưa 2 đường tham chiếu vào mọi bảng so sánh: bộ phân loại hằng số và heuristic độ dài chuỗi | Chưa bắt đầu |
| 4 | P1 | Xác định vì sao one-class dừng ở ~0,69 khi có giám sát đạt ~0,996 | Chưa bắt đầu |
| 5 | P2 | Cập nhật log Tuần 2 và dàn ý Chương 1-2 theo dataset 3 trường | Chưa bắt đầu |
| 6 | P2 | Sửa số tham số Cấu hình 1 thành 22.532 | Chưa bắt đầu |
| 7 | P2 | Kiểm tra ảnh hưởng của việc cắt cụt ở MAX_LEN = 216 | Chưa bắt đầu |
| 8 | P2 | Chạy lại PILOT CHECK Gate sau khi sửa ngưỡng, ≥ 5 seed, đo bằng ΔAUC/ΔAUPRC | Chưa bắt đầu |
| 9 | P2 | Chạy lại độc lập kết quả baseline cổ điển (char-index thô vs TF-IDF) để xác nhận | Đang làm |
| 10 | P3 | Nêu kết quả "0% rò rỉ Train→Validation" trong báo cáo | Chưa bắt đầu |
| 11 | P3 | Đưa mini-ablation "3 trường vs 14 trường" vào Chương 3 | Chưa bắt đầu |
| 12 | P3 | Chuẩn bị bảng "so sánh các cách hiện thực cổng" cho tiêu chí thứ 4 của GVHD | Chưa bắt đầu |

**Ghi chú cho mục 12:** đã xác minh được phần chi phí, còn thiếu cột số đo. Latent thật do Encoder trả về là `(64, 54)` với MAX_LEN = 216. Ba cách hiện thực cổng:

| Cách hiện thực | Số tham số | Ghi chú |
| :--- | :---: | :--- |
| Flatten `z` thành vector `C·L = 3.456`, `W_g` cỡ `(C·L)²` *(đúng nguyên văn công thức gốc)* | 11.943.936 | Bùng nổ tham số - loại |
| Cổng theo từng vị trí (Conv1d 1×1, `C → C`) | 4.160 | **Chưa chạy** - cần bổ sung |
| SE-squeeze: GAP theo `L` → Linear → sigmoid → broadcast *(đang dùng)* | 4.160 | Đã có số đo |

---

<a id="chuaketluan5"></a>
### 5. Những gì CHƯA kết luận trong tuần này

Để tránh hiểu nhầm khi đọc lại về sau, ghi rõ những điều **chưa** được chốt:

- **Chưa** chốt Phương án A hay B cho Latent Feature Gate. Kết luận "giữ Phương án A" ở log Tuần 4 dựa trên 4 lần đo tại ngưỡng percentile-15, nay tạm treo chờ đo lại.
- **Chưa** kết luận kiến trúc Multi-scale hay Gate có đóng góp thật hay không. Số hiện có nằm trong biên độ nhiễu.
- **Chưa** kết luận RQ1 (mô hình đề xuất vượt baseline). Kết quả sơ bộ cho thấy LOF đang cao hơn về ROC-AUC - cần chạy lại độc lập trước khi ghi nhận.
- **Chưa** thay đổi tên mô hình, phạm vi đề tài hay câu hỏi nghiên cứu. Việc này chờ sau khi sửa xong nền đánh giá (mục 1-4 trong danh sách rà soát).
- **Chưa** đưa bất kỳ số nào ở mục 3 vào Chương 1/2/3.

**Định hướng tuần sau:** hoàn tất các mục P1, sau đó chạy lại PILOT CHECK và bảng baseline trên nền đánh giá mới. Chỉ khi đó mới quay lại câu hỏi "thêm thành phần nào" mà SV1 đã nêu.
