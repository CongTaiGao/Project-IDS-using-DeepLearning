# Đề xuất bổ sung phần Nghiên cứu liên quan (Chương 2)

*SV2 soạn ngày 17/10/2026, theo mail của GVHD ngày 15/10: "mỗi đề tài chọn 3 mục cho Related work, mỗi mục ít nhất 5–7 bài báo liên quan".*

BibTeX của mọi bài bên dưới: [tai_lieu_bo_sung.bib](tai_lieu_bo_sung.bib), dán nối vào `tailieuthamkhao.bib`.

## Hiện trạng

Bản LaTeX (04/10) đã có đúng 3 mục nghiên cứu liên quan trong Chương 2, nhưng số bài còn thiếu so với yêu cầu:

| Mục trong Chương 2 | Đang có | Đề xuất thêm | Sau khi thêm |
|---|---|---|---|
| Phát hiện bất thường trên truy vấn Web | 3 | 10 | 13 |
| Biểu diễn đa tỉ lệ và điều tiết không gian ẩn | 4 | 5 | 9 |
| Tính nhất quán và cân bằng hàm mất mát | 2 | 8 | 10 |

Mục 3 là mục quan trọng nhất với tên đề tài chính thức (*Latent-Consistent Autoencoder*), nhưng hiện mỏng nhất.

**Cách xác minh:** mọi bài đều được đối chiếu tên và tác giả với một nguồn thư mục: Crossref (có DOI), arXiv, trang ICML, hoặc trang đầu bản PDF trong thư mục `PaperResearch`. Bài nào nơi đăng chưa đối chiếu được thì có trường `note` trong file `.bib`. Phần tóm tắt dưới đây chỉ nêu ý chính đủ để đặt bài vào mạch viết; **trước khi viết câu khẳng định cụ thể về một bài thì phải đọc bài đó**.

---

## Mục 1. Phát hiện bất thường trên truy vấn Web

*Đang có:* Kruegel & Vigna 2003, Bu & Cho 2021, Yamada & Kawahara 2024.

### Hướng không giám sát / học trên traffic bình thường (cùng hướng với đề tài)

| Khoá | Bài | Ý chính | Liên hệ với đề tài | Xác minh |
|---|---|---|---|---|
| `Mac2018AutoencoderWeb` | Mac và cộng sự, SoICT 2018 | Autoencoder trên dữ liệu HTTP thô, không cần trích đặc trưng thủ công; biến thể Regularized Deep Autoencoder đạt F1 0,9463 trên CSIC 2010 (theo phần tóm tắt) | Cùng ý tưởng học tái tạo traffic bình thường; là **mốc so sánh đã công bố** trên CSIC 2010 | Crossref |
| `Truong2019StackedDenoisingAE` | Truong và cộng sự, SoICT 2019 | Ghép nhiều Stacked Denoising Autoencoder bằng Sum Rule và XGBoost; đánh giá trên DVWA và dữ liệu thu thực tế | Liên quan trực tiếp tới denoising mà đề tài dùng | Crossref + PDF |
| `Vartouni2018StackedAE` | Vartouni, Kashi, Teshnehlab, CFIS 2018 | Stacked autoencoder phát hiện tấn công Web | Hướng autoencoder sớm cho truy vấn Web | Crossref |
| `Liang2017WebAttackDL` | Liang, Zhao, Ye, ICNCC 2017 | Hướng học sâu cho phát hiện tấn công Web dựa trên bất thường | Mốc sớm của hướng học sâu | Crossref (tiêu đề cần kiểm phụ đề) |
| `Babaey2025ZeroDayEnsemble` | Babaey & Faragardi, *Computers* 2025 | Kết hợp LSTM, GRU và stacked autoencoder để phát hiện tấn công zero-day | Bài mới nhất; cũng dùng autoencoder và mô hình tuần tự, gần với cặp MSLG-CAE / LSTM-AE của đề tài | PDF (DOI đầy đủ) |
| `Gniewkowski2021HTTP2vec` | Gniewkowski và cộng sự, arXiv 2021 | Nhúng request HTTP bằng RoBERTa, chỉ học từ traffic hợp lệ, đánh giá trên CSIC 2010 và CSE-CIC-IDS2018 | Hướng không giám sát dùng mô hình ngôn ngữ, đối lập với tích chập ký tự | arXiv |

### Biểu diễn ký tự cho URL / chuỗi bảo mật

| Khoá | Bài | Ý chính | Liên hệ | Xác minh |
|---|---|---|---|---|
| `Saxe2017eXpose` | Saxe & Berlin, arXiv 2017 | CNN mức ký tự có embedding cho URL, đường dẫn file, khoá registry độc hại | Căn cứ cho việc mã hoá truy vấn ở mức ký tự | arXiv |

### Các nghiên cứu cùng dùng SR-BH 2020 (học có giám sát)

| Khoá | Bài | Ý chính | Liên hệ | Xác minh |
|---|---|---|---|---|
| `Zhou2025EWebGuard` | Zhou và cộng sự, *Computers & Security* 2025 | Char-SVM, Char-LSTM, CNN-SVM, CNN-Bi-LSTM trên CSIC 2010 và SR-BH 2020 (SR-BH dạng 13 lớp) | Nghiên cứu gần nhất về bộ dữ liệu; khác bài toán (có giám sát, nhiều lớp) | Crossref |
| `Osama2025WAMM` | Osama và cộng sự, arXiv 2025 | Làm sạch SR-BH 2020: khử trùng lặp quy mô lớn, **gán nhãn lại với hỗ trợ của LLM**, tăng cường dữ liệu tấn công | **Độc lập ghi nhận vấn đề chất lượng dữ liệu của SR-BH**, hỗ trợ phát hiện của nhóm về nhãn Normal | arXiv |
| `Zhou2024UncertaintyWeb` | Zhou và cộng sự, TechRxiv 2024 | Mô hình ensemble deep kernel learning có ước lượng bất định; dùng tập con 7 nhãn của SR-BH | Thêm một hướng giám sát trên SR-BH | Crossref (preprint) |

Bộ dữ liệu: bài gốc `Riera2022SRBH` đã có trong báo cáo.

---

## Mục 2. Biểu diễn đa tỉ lệ và điều tiết không gian ẩn

*Đang có:* Srivastava và cộng sự 2015 (Highway), Hu và cộng sự 2020 (SENet), Gong và cộng sự 2019 (MemAE), Liu và cộng sự 2024 (MCA-VAE).

| Khoá | Bài | Ý chính | Liên hệ với đề tài | Xác minh |
|---|---|---|---|---|
| `Szegedy2015Inception` | Szegedy và cộng sự, CVPR 2015 | Khối Inception: các nhánh tích chập nhiều kích thước kernel chạy song song rồi ghép lại | Gốc của thiết kế nhánh đa tỉ lệ (kernel 3, 9, 17) trong MSLG-CAE | Crossref |
| `Kim2014TextCNN` | Kim, EMNLP 2014 | CNN cho văn bản với nhiều độ rộng bộ lọc song song | Đa tỉ lệ trên chuỗi một chiều, gần với dữ liệu truy vấn | Crossref |
| `Zhang2015CharCNN` | Zhang, Zhao, LeCun, NeurIPS 2015 | CNN mức ký tự cho phân loại văn bản, không cần từ vựng | Căn cứ cho mã hoá ký tự + tích chập một chiều | arXiv |
| `Dauphin2017GatedCNN` | Dauphin và cộng sự, ICML 2017 | Gated Linear Unit: nhân đặc trưng với một cổng sigmoid học được | Cùng dạng "đặc trưng × cổng" như Latent Feature Gate | arXiv |
| `Park2020MNAD` | Park, Noh, Ham, CVPR 2020 | Bộ nhớ lưu mẫu chuẩn trong không gian ẩn để phát hiện bất thường | Cùng mục tiêu với MemAE: hạn chế autoencoder tái tạo tốt cả mẫu bất thường | Crossref |

---

## Mục 3. Tính nhất quán và cân bằng hàm mất mát

*Đang có:* Chen và cộng sự 2018 (GradNorm), Sohn và cộng sự 2020 (FixMatch).

### Ràng buộc biểu diễn ẩn ổn định dưới nhiễu

| Khoá | Bài | Ý chính | Liên hệ với đề tài | Xác minh |
|---|---|---|---|---|
| `Rifai2011ContractiveAE` | Rifai và cộng sự, ICML 2011 | Contractive autoencoder: phạt chuẩn Frobenius của Jacobian bộ mã hoá theo đầu vào, để biểu diễn ẩn ít nhạy với nhiễu nhỏ | **Tiền thân gần nhất của Latent Consistency Loss.** L_con là phiên bản rời rạc: thay vì phạt đạo hàm, so trực tiếp biểu diễn của mẫu gốc và mẫu tăng cường | Trang ICML 2011 |
| `Vincent2008DenoisingAE` | Vincent và cộng sự, ICML 2008 | Denoising autoencoder: học tái tạo đầu vào sạch từ đầu vào bị làm nhiễu | Căn cứ cho bước che 5% ký tự khi huấn luyện | Crossref |

### Consistency regularization

| Khoá | Bài | Ý chính | Liên hệ | Xác minh |
|---|---|---|---|---|
| `Sajjadi2016StochasticTransformations` | Sajjadi và cộng sự, NeurIPS 2016 | Phạt độ khác biệt giữa các dự đoán của cùng một mẫu dưới các phép biến đổi ngẫu nhiên | Dạng sớm nhất của ràng buộc nhất quán | arXiv |
| `Laine2017TemporalEnsembling` | Laine & Aila, ICLR 2017 | Π-model và temporal ensembling: buộc đầu ra nhất quán giữa các lần nhiễu | Cùng họ ràng buộc nhất quán | arXiv |
| `Tarvainen2017MeanTeacher` | Tarvainen & Valpola, NeurIPS 2017 | Mean Teacher: mục tiêu nhất quán lấy từ mô hình trung bình trọng số | Cùng họ | arXiv |
| `Xie2020UDA` | Xie và cộng sự, NeurIPS 2020 | Nhất quán dưới các phép tăng cường dữ liệu mạnh | Chỗ khác của đề tài: tăng cường "nhẹ" cho truy vấn ký tự | arXiv |
| `Chen2020SimCLR` | Chen và cộng sự, ICML 2020 | Học biểu diễn bất biến với tăng cường qua học tương phản | Nhất quán ở **không gian biểu diễn** (như L_con) thay vì ở đầu ra | arXiv |

### Cân bằng nhiều thành phần hàm mất mát

| Khoá | Bài | Ý chính | Liên hệ | Xác minh |
|---|---|---|---|---|
| `Kendall2018UncertaintyWeighting` | Kendall, Gal, Cipolla, CVPR 2018 | Tự học trọng số các loss theo độ bất định của từng nhiệm vụ | Phương án khác của Adaptive Gradient Weighting; đặt cạnh GradNorm | Crossref |

**Gợi ý mạch viết cho mục 3:** đi từ ràng buộc biểu diễn ổn định trong autoencoder (Vincent 2008 → Rifai 2011), sang họ consistency regularization trong học bán giám sát (Sajjadi 2016 → Laine & Aila 2017 → Tarvainen 2017 → Xie 2020 → Sohn 2020), và học biểu diễn bất biến (Chen 2020). Từ đó chỉ ra khoảng trống mà đề tài lấp: áp ràng buộc nhất quán **ở không gian ẩn của một autoencoder phát hiện bất thường trên truy vấn Web**, nơi chỉ có dữ liệu bình thường để học. Cuối mục là bài toán cân bằng các thành phần loss (Chen 2018, Kendall 2018), dẫn tới thí nghiệm Adaptive Gradient Weighting.

---

## Về yêu cầu "so sánh với SOTA"

- Các nghiên cứu đã công bố trên **SR-BH 2020** đều là **học có giám sát, phân loại nhiều lớp** (E-WebGuard, WAMM, Zhou 2024; bài gốc của bộ dữ liệu). Đề tài học **chỉ từ truy vấn bình thường**, nên không đặt các con số đó vào cùng một bảng xếp hạng được. Có thể trình bày thành một bảng riêng "các kết quả đã công bố", ghi rõ cột thiết lập (có/không giám sát, số lớp, chỉ số) để người đọc thấy khác biệt.
- Trên **CSIC 2010** có kết quả không giám sát để so trực tiếp hơn (ví dụ Mac 2018: F1 0,9463 theo phần tóm tắt). Đây là lý do các thí nghiệm CSIC 2010 của SV1 có thể hữu ích, nhưng CSIC nằm ngoài phạm vi trong mô tả chính thức, nên cần thầy đồng ý trước.
- Bài WAMM là căn cứ tốt để viết phần giới hạn về chất lượng nhãn của SR-BH: một nhóm nghiên cứu độc lập cũng phải khử trùng lặp và gán nhãn lại bộ dữ liệu này.
