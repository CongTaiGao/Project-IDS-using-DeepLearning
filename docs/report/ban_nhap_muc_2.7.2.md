# Bản nháp viết lại mục 2.7.2 và 2.7.3 (SV2, 10/11/2026)

*Bản nháp để duyệt, chưa chép vào `Baocao.docx`.*

**Căn cứ:**
- Mail GVHD ngày 15/10: Related work chia 3 mục, mỗi mục ít nhất 5–7 bài.
- Nguyên tắc của nhóm: chỉ trích bài đã phản biện.
- Mục 2.7.2 hiện có 4 bài ([4], [5], [20], [23]) và viết kiểu tóm tắt từng bài. Bản này nhóm các bài theo **3 hướng**. Mỗi hướng nêu điểm chung, điểm khác và phần còn bỏ ngỏ. Mục 2.7.3 nối các phần bỏ ngỏ đó với câu hỏi nghiên cứu.

**Số trích dẫn:** 14 bài mới được đánh số tạm **[26]–[39]**, theo thứ tự xuất hiện trong mục này. Các số cũ giữ nguyên.

---

## 2.7.2 Các nghiên cứu gần với đề tài

**a) Phát hiện bất thường trên yêu cầu web.** Kruegel và Vigna xây dựng hệ thống phát hiện bất thường cho máy chủ web. Hệ thống tự học hồ sơ tham số của từng chương trình phía máy chủ, chẳng hạn độ dài và cấu trúc tham số, rồi kết hợp nhiều kỹ thuật phát hiện bất thường để bổ sung cho hệ thống dựa trên chữ ký [26]. Các đặc trưng ở hướng này do con người thiết kế.

Các nghiên cứu học sâu sau đó học trực tiếp từ dữ liệu yêu cầu:
- Mac và cộng sự dùng bộ tự mã hóa trên yêu cầu HTTP thô, không cần trích đặc trưng thủ công. Biến thể bộ tự mã hóa sâu có điều chuẩn đạt F1 0,9463 trên CSIC 2010 [27].
- Vartouni và cộng sự dùng bộ tự mã hóa xếp chồng để học đặc trưng, rồi dùng Isolation Forest để phân loại [28].
- Truong và cộng sự kết hợp đầu ra của nhiều bộ tự mã hóa khử nhiễu xếp chồng bằng quy tắc cộng và XGBoost [29].
- Với dữ liệu dạng chuỗi, bộ tự mã hóa tích chập được dùng cho HTTP [4] và cho địa chỉ web lừa đảo ở cấp ký tự [5]. Yamada và Kawahara thay chỉ số ký tự bằng biểu diễn fastText trước bộ tự mã hóa tích chập [20].
- Babaey và Faragardi ghép và nén biểu diễn ẩn của LSTM, GRU và bộ tự mã hóa xếp chồng, kèm cách tách token theo ký tự, để phát hiện tấn công chưa biết trên CSIC 2012 [30].

Điểm chung của nhóm này là học từ mẫu thường và dùng sai số hoặc điểm bất thường để cảnh báo. Khác biệt nằm ở cách biểu diễn đầu vào, cách kết hợp mô hình và dữ liệu đánh giá (CSIC 2010, CSIC 2012, DVWA, dữ liệu thu riêng). Do dữ liệu và quy trình đánh giá khác nhau, các con số công bố không thể đặt trực tiếp cạnh nhau. Phần lớn công trình cũng đánh giá mô hình hoàn chỉnh, ít tách riêng đóng góp của từng thành phần trong không gian ẩn. Về dữ liệu của đề tài, bài công bố SR-BH 2020 dùng bộ dữ liệu cho bài toán phân loại đa nhãn theo CAPEC bằng học máy có giám sát [2], khác với thiết lập học một lớp ở đây.

**b) Trích đặc trưng đa tỉ lệ và điều tiết thông tin.** Trên dữ liệu chuỗi một chiều:
- Kim dùng mạng tích chập với nhiều độ rộng bộ lọc trên vector từ để phân loại câu [31].
- Zhang và cộng sự cho thấy mạng tích chập ở cấp ký tự đạt kết quả cạnh tranh với các mô hình dựa trên túi từ, n-gram và mạng theo từ [32].
- Ý tưởng chạy song song nhiều nhánh có kích thước nhân khác nhau rồi ghép lại có nguồn gốc từ khối Inception [7].

Về điều tiết, các cơ chế cổng đã có ở ba dạng:
- Highway Networks dùng cổng khả vi để điều tiết luồng thông tin qua các lớp [8].
- SENet học trọng số theo kênh [9].
- Dauphin và cộng sự dùng cổng nhân trong mạng tích chập cho mô hình ngôn ngữ [33].

Trong phát hiện bất thường, hạn chế việc bộ tự mã hóa tái tạo tốt cả mẫu bất thường được giải quyết chủ yếu bằng bộ nhớ:
- MemAE thay biểu diễn ẩn bằng tổ hợp các phần tử nhớ [6].
- Park và cộng sự cập nhật bộ nhớ theo mẫu chuẩn và thêm mất mát về độ chặt, độ tách của đặc trưng cho video [34].
- Ở chuỗi thời gian đa biến, MCA-VAE kết hợp tích chập đa tỉ lệ với cơ chế chú ý trong bộ tự mã hóa biến phân [23].

Các công trình này cho thấy trích đặc trưng đa tỉ lệ và điều tiết đặc trưng là những thành phần đã được kiểm chứng ở từng bối cảnh riêng. Tuy nhiên, cơ chế cổng chủ yếu được nghiên cứu trong học có giám sát hoặc mô hình ngôn ngữ. Còn ở phát hiện bất thường, việc kiểm soát không gian ẩn chủ yếu dùng bộ nhớ, trên ảnh, video hoặc dữ liệu cảm biến. Trong các công trình đã khảo sát, chưa có công trình đặt cổng tại không gian ẩn của bộ tự mã hóa tích chập cho chuỗi ký tự HTTP và chỉ học từ mẫu thường. Tác dụng của cổng ở bối cảnh này vì vậy cần được kiểm tra bằng đối chứng.

**c) Tính nhất quán của biểu diễn và cân bằng hàm mất mát.** Bộ tự mã hóa khử nhiễu buộc mô hình tái tạo đầu vào sạch từ đầu vào bị làm nhiễu, nhờ đó học được đặc trưng bền với nhiễu [10].

Học bán giám sát phát triển ý tưởng này thành ràng buộc nhất quán:
- Sajjadi và cộng sự giảm khác biệt giữa các dự đoán khi cùng một mẫu đi qua mạng nhiều lần với biến đổi ngẫu nhiên [35].
- Temporal ensembling lấy trung bình dự đoán theo thời gian làm mục tiêu [11].
- Mean Teacher lấy trung bình trọng số mô hình thay cho trung bình dự đoán [36].
- FixMatch tạo nhãn giả từ phiên bản tăng cường nhẹ và huấn luyện mô hình dự đoán nhãn đó trên phiên bản tăng cường mạnh [37].

Ở mức biểu diễn, SimCLR học biểu diễn nhất quán giữa các phiên bản tăng cường bằng học tương phản, và cho thấy cách phối hợp các phép tăng cường đóng vai trò quyết định [38].

Khi thêm mất mát phụ thì phát sinh bài toán cân bằng trọng số. GradNorm chuẩn hóa độ lớn đạo hàm giữa các nhiệm vụ [12], còn Kendall và cộng sự học trọng số theo độ bất định của từng nhiệm vụ [39].

Điểm chung của các công trình là ràng buộc mô hình cho kết quả ổn định khi đầu vào thay đổi nhỏ. Tuy nhiên, phần lớn áp ràng buộc lên đầu ra dự đoán, dùng thêm dữ liệu có nhãn và được đánh giá trên ảnh. SimCLR đặt ràng buộc ở không gian biểu diễn nhưng cần mẫu đối và lô lớn. Các phương pháp cân bằng trọng số được thiết kế cho học đa nhiệm có giám sát. Việc đặt ràng buộc nhất quán trực tiếp trong không gian ẩn của bộ tự mã hóa chỉ học từ mẫu thường, với phép tăng cường phù hợp chuỗi ký tự, và hiệu quả của cơ chế trọng số thích nghi cho mất mát phụ trong bối cảnh này, chưa được làm rõ trong các công trình đã khảo sát.

## 2.7.3 Vị trí của nghiên cứu (đề xuất viết lại)

Từ ba hướng trên, đề tài xác định ba khoảng trống và gắn mỗi khoảng trống với một câu hỏi nghiên cứu:
- **Phát hiện bất thường trên yêu cầu web:** các mô hình học từ mẫu thường thường được đánh giá ở dạng hoàn chỉnh, trên dữ liệu và quy trình khác nhau. Đề tài đánh giá MSLG-CAE cùng các mô hình đối sánh trên cùng các lần chia của SR-BH 2020, với cùng quy tắc chọn ngưỡng (RQ1).
- **Đa tỉ lệ và điều tiết:** cổng điều tiết đã có trong học có giám sát, nhưng tác dụng tại không gian ẩn của bộ tự mã hóa cho chuỗi ký tự chưa rõ.
- **Nhất quán và cân bằng mất mát:** ràng buộc nhất quán và cơ chế trọng số thích nghi chủ yếu được nghiên cứu ngoài phát hiện bất thường.

Vì vậy, đề tài kiểm tra từng thành phần bằng thí nghiệm loại bỏ thành phần (RQ2), thay vì giả định các thành phần này có lợi. Cuối cùng, vì sai số tái tạo không cho biết mô hình phân tách hai lớp ra sao, đề tài quan sát thêm biểu diễn ẩn và phân bố điểm bất thường (RQ3).

---

## Tài liệu tham khảo bổ sung (định dạng APA như danh mục hiện có)

*Tên hội nghị hoặc tạp chí và số tập in nghiêng khi chép vào Word. Bài NeurIPS không ghi trang, giống [8].*

- [26] Kruegel, C., và Vigna, G. (2003). Anomaly detection of web-based attacks. *Proceedings of the 10th ACM Conference on Computer and Communications Security*, 251–261. https://doi.org/10.1145/948109.948144
- [27] Mac, H., Truong, D., Nguyen, L., Nguyen, H., Tran, H. A., và Tran, D. (2018). Detecting attacks on web applications using autoencoder. *Proceedings of the Ninth International Symposium on Information and Communication Technology*, 416–421. https://doi.org/10.1145/3287921.3287946
- [28] Vartouni, A. M., Kashi, S. S., và Teshnehlab, M. (2018). An anomaly detection method to detect web attacks using stacked auto-encoder. *2018 6th Iranian Joint Congress on Fuzzy and Intelligent Systems*, 131–134. https://doi.org/10.1109/CFIS.2018.8336654
- [29] Truong, D., Tran, D., Nguyen, L., Mac, H., Tran, H. A., và Bui, T. (2019). Detecting web attacks using stacked denoising autoencoder and ensemble learning methods. *Proceedings of the Tenth International Symposium on Information and Communication Technology*, 267–272. https://doi.org/10.1145/3368926.3369715
- [30] Babaey, V., và Faragardi, H. R. (2025). Detecting zero-day web attacks with an ensemble of LSTM, GRU, and stacked autoencoders. *Computers*, *14*(6), 205. https://doi.org/10.3390/computers14060205
- [31] Kim, Y. (2014). Convolutional neural networks for sentence classification. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing*, 1746–1751. https://doi.org/10.3115/v1/D14-1181
- [32] Zhang, X., Zhao, J., và LeCun, Y. (2015). Character-level convolutional networks for text classification. *Advances in Neural Information Processing Systems*, *28*. https://proceedings.neurips.cc/paper_files/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html
- [33] Dauphin, Y. N., Fan, A., Auli, M., và Grangier, D. (2017). Language modeling with gated convolutional networks. *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 933–941. https://proceedings.mlr.press/v70/dauphin17a.html
- [34] Park, H., Noh, J., và Ham, B. (2020). Learning memory-guided normality for anomaly detection. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 14360–14369. https://doi.org/10.1109/CVPR42600.2020.01438
- [35] Sajjadi, M., Javanmardi, M., và Tasdizen, T. (2016). Regularization with stochastic transformations and perturbations for deep semi-supervised learning. *Advances in Neural Information Processing Systems*, *29*. https://proceedings.neurips.cc/paper_files/paper/2016/hash/30ef30b64204a3088a26bc2e6ecf7602-Abstract.html
- [36] Tarvainen, A., và Valpola, H. (2017). Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results. *Advances in Neural Information Processing Systems*, *30*. https://proceedings.neurips.cc/paper_files/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html
- [37] Sohn, K., Berthelot, D., Carlini, N., Zhang, Z., Zhang, H., Raffel, C. A., Cubuk, E. D., Kurakin, A., và Li, C.-L. (2020). FixMatch: Simplifying semi-supervised learning with consistency and confidence. *Advances in Neural Information Processing Systems*, *33*. https://proceedings.neurips.cc/paper_files/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html
- [38] Chen, T., Kornblith, S., Norouzi, M., và Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119, 1597–1607. https://proceedings.mlr.press/v119/chen20j.html
- [39] Kendall, A., Gal, Y., và Cipolla, R. (2018). Multi-task learning using uncertainty to weigh losses for scene geometry and semantics. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 7482–7491. https://doi.org/10.1109/CVPR.2018.00781

---

## Ghi chú kiểm chứng (không đưa vào báo cáo)

| Số | Nơi đăng đã đối chiếu | Nội dung viết dựa trên |
| :--- | :--- | :--- |
| [26], [27], [28], [29], [30], [31], [34], [39] | Crossref theo DOI (tên, tác giả, nơi đăng, trang) | tóm tắt trên OpenAlex; [29], [30] có thêm bản PDF trong `PaperResearch` |
| [32], [35], [36], [37] | trang danh sách bài của proceedings.neurips.cc theo năm | tóm tắt trên OpenAlex |
| [33], [38] | trang bài trên proceedings.mlr.press (PMLR 70:933–941, PMLR 119:1597–1607) | tóm tắt trên trang PMLR/OpenAlex |

**Bài đã cân nhắc nhưng bỏ:**
- *Preprint:* Saxe & Berlin 2017 (eXpose), HTTP2vec 2021, WAMM 2025, Zhou 2024 (TechRxiv), X-WAD 2026.
- *Không kiểm chứng được nơi đăng chính thức:* Rifai 2011 (Contractive AE, ICML 2011). Trang icml.cc báo lỗi kết nối.
- *Không đọc được tóm tắt:* E-WebGuard (Zhou và cộng sự, *Computers & Security* 2025), bản trả phí.

**Cần làm trước khi chép vào Word:**
1. Đọc lại ý của [31] Kim 2014 về "nhiều độ rộng bộ lọc". Ý này không có trong tóm tắt, mà lấy từ phần phương pháp của bài (cửa sổ 3, 4, 5).
2. Thống nhất với SV1: đánh số [26]–[39] theo thứ tự xuất hiện, hay đánh số lại toàn bộ danh mục.
3. Kiểm tra trùng ý giữa mục b), c) với 2.2, 2.3, 2.4 (cơ sở lý thuyết), để 2.7.2 chỉ nói về nghiên cứu liên quan, không lặp định nghĩa.
