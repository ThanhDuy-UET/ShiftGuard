# ShiftGuard · Kết quả thực nghiệm giai đoạn 2

**Kết quả chính.** Khi tăng tần suất các mẫu có biên phân loại thấp, ước lượng tỉ số mật độ giúp độ phủ tiến gần mục tiêu 90% trên cả hai bộ dữ liệu. Cắt trọng số ở mức 2 làm giảm kích thước tập dự đoán. Trong nhánh vùng hiếm, mức cắt này làm mất phần lớn trọng số cần dành cho vùng khó và gây thiếu phủ.

Thực hiện 2880 cấu hình theo lần chia, trong đó 2880 dòng hợp lệ. Mỗi trung bình có trọng số bằng nhau giữa 10 lần chia. Ký hiệu ± chỉ độ lệch chuẩn mẫu giữa các lần chia, không phải khoảng tin cậy. Các seed độc lập về luồng số ngẫu nhiên nhưng có thể sử dụng lại cùng quan sát. Xem [giao thức v2](EXPERIMENT_PROTOCOL.md), [cấu hình](results/configuration.json) và [bảng tổng hợp đầy đủ](results/tables/summary.csv).

## 1. Tăng tần suất trường hợp khó

Bộ phân loại logistic xác định vùng khó bằng phân vị 25% của biên trên mẫu thiết kế. Giữ toàn bộ quan sát vùng khó và giữ phần còn lại với xác suất 1/b. Bảng trình bày độ phủ của mô hình logistic tại mục tiêu 90%. Cột cuối là số mẫu kiểm tra trung bình sau lọc.

| Dữ liệu | b | Split CP | Oracle WCP | Estimated WCP | ShiftGuard | n kiểm tra |
|---|---:|---:|---:|---:|---:|---:|
| Digits | 1 | 90,65% | 90,65% | 91,57% | 91,54% | 337,0 |
| Digits | 2 | 85,41% | 91,07% | 90,84% | 90,55% | 214,4 |
| Digits | 4 | 79,83% | 91,26% | 90,40% | 90,04% | 154,1 |
| Digits | 8 | 74,43% | 91,08% | 89,90% | 89,02% | 121,5 |
| Breast Cancer | 1 | 92,02% | 92,02% | 89,72% | 89,72% | 109,0 |
| Breast Cancer | 2 | 87,72% | 90,71% | 88,23% | 88,23% | 70,9 |
| Breast Cancer | 4 | 83,74% | 94,02% | 90,46% | 89,15% | 53,5 |
| Breast Cancer | 8 | 79,45% | 93,11% | 90,53% | 89,54% | 43,2 |

Trên Digits, ở b = 1, Split CP phủ 64,66% trong vùng khó và 99,81% ngoài vùng này. Khi b = 8, độ phủ chung giảm 16,22 điểm phần trăm.

Trên Breast Cancer, ở b = 1, Split CP phủ 73,02% trong vùng khó và 99,86% ngoài vùng này. Khi b = 8, độ phủ chung giảm 12,57 điểm phần trăm.

Ở b = 1, mặt nạ dự đoán của Oracle và Split trùng nhau trên mọi seed, mô hình và mục tiêu. Phương pháp ước lượng vẫn có thể học được chênh lệch ngẫu nhiên giữa hai mẫu độc lập.

![Độ phủ theo mức dịch chuyển](results/figures/coverage_logistic.png)

## 2. Đối chứng chính và chi phí tăng độ phủ

Tại b = 8, logistic, mục tiêu 90%, tính hiệu **Estimated trừ Split** trong từng lần chia rồi mới lấy trung bình. Sai lệch tuyệt đối là trị tuyệt đối của độ phủ trừ mục tiêu trên từng seed. Đơn vị của hai cột đầu sau tên bộ dữ liệu là điểm phần trăm.

| Dữ liệu | Δ độ phủ | Δ sai lệch tuyệt đối | Δ số nhãn | Lần gần mục tiêu hơn |
|---|---:|---:|---:|---:|
| Digits | 15,47 | -12,00 ± 6,94 | 0,326 | 9/10 |
| Breast Cancer | 11,09 | -6,36 ± 9,77 | 0,164 | 6/10 |

[Đối chiếu từng seed](results/figures/paired_deviation.pdf) · [Hiệu ghép cặp](results/tables/paired.csv) · [Dữ liệu từng cặp](results/tables/paired_by_seed.csv)

| Dữ liệu | Phương pháp | Phủ (%) | Số nhãn | Tập rỗng | Lớp thấp nhất | ESS | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Digits | Split CP | 74,43 ± 5,65 | 0,776 | 22,37% | 54,73% | 300,0 | 0,083 |
| Digits | Oracle WCP | 91,08 ± 3,90 | 1,087 | 1,31% | 77,32% | 137,2 | 0,287 |
| Digits | Estimated WCP | 89,90 ± 5,33 | 1,102 | 2,80% | 74,86% | 138,8 | 3,192 |
| Digits | ShiftGuard | 89,02 ± 4,90 | 1,034 | 3,44% | 73,47% | 170,4 | 3,159 |
| Breast Cancer | Split CP | 79,45 ± 10,77 | 0,817 | 18,33% | 70,22% | 95,0 | 0,072 |
| Breast Cancer | Oracle WCP | 93,11 ± 5,78 | 1,010 | 2,41% | 89,35% | 45,0 | 0,159 |
| Breast Cancer | Estimated WCP | 90,53 ± 6,42 | 0,981 | 4,99% | 85,61% | 53,3 | 2,566 |
| Breast Cancer | ShiftGuard | 89,54 ± 6,12 | 0,961 | 4,98% | 83,71% | 61,6 | 2,551 |

Tập dự đoán có thể rỗng. Vì vậy số nhãn trung bình có thể nhỏ hơn một. Thời gian ở bảng trên đo phần tính tỉ số nếu có và tạo tập dự đoán cho cả lô, không gồm thời gian huấn luyện bộ phân loại dùng chung. ESS cao chỉ nói rằng trọng số ít tập trung, không đo độ đúng của tỉ số.

## 3. Mô hình thứ hai, mục tiêu 95% và các lớp

Cùng ID kiểm tra tại b = 8 cho hai mô hình. Độ chính xác lấy nhãn có xác suất cao nhất. Các cột phương pháp ghi độ phủ và số nhãn trung bình, ngăn cách bằng dấu gạch chéo.

| Dữ liệu | Mô hình | Mục tiêu | Chính xác | Split CP | Oracle WCP | Estimated WCP | ShiftGuard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Digits | Logistic | 90% | 89,07% | 74,43% / 0,78 | 91,08% / 1,09 | 89,90% / 1,10 | 89,02% / 1,03 |
| Digits | Logistic | 95% | 89,07% | 87,10% / 0,98 | 96,53% / 1,59 | 96,30% / 1,54 | 95,83% / 1,44 |
| Digits | Rừng ngẫu nhiên | 90% | 87,82% | 74,52% / 0,79 | 90,44% / 1,13 | 89,97% / 1,16 | 89,19% / 1,08 |
| Digits | Rừng ngẫu nhiên | 95% | 87,82% | 87,56% / 1,02 | 97,44% / 1,64 | 96,42% / 1,55 | 96,04% / 1,48 |
| Breast Cancer | Logistic | 90% | 92,57% | 79,45% / 0,82 | 93,11% / 1,01 | 90,53% / 0,98 | 89,54% / 0,96 |
| Breast Cancer | Logistic | 95% | 92,57% | 92,54% / 1,00 | 97,09% / 1,25 | 95,78% / 1,28 | 95,78% / 1,21 |
| Breast Cancer | Rừng ngẫu nhiên | 90% | 86,23% | 78,90% / 0,87 | 94,55% / 1,16 | 92,40% / 1,12 | 91,69% / 1,10 |
| Breast Cancer | Rừng ngẫu nhiên | 95% | 86,23% | 93,74% / 1,14 | 97,55% / 1,34 | 97,32% / 1,33 | 97,12% / 1,31 |

Độ phủ lớp thấp nhất được tính trong từng lần chia rồi lấy trung bình. Với lớp vắng mặt, ghi NA. Giá trị này khác với cực tiểu của các trung bình theo lớp. Bảng sau ghi độ phủ trung bình từng lớp của Estimated WCP ở b = 8, logistic, mục tiêu 90%.

| Dữ liệu | Mã lớp | Số mẫu trung bình | Số lần có mặt | Độ phủ |
|---|---:|---:|---:|---:|
| Digits | 0 | 6,6 | 10 | 97,22% |
| Digits | 1 | 15,3 | 10 | 89,76% |
| Digits | 2 | 10,6 | 10 | 94,75% |
| Digits | 3 | 12,3 | 10 | 85,47% |
| Digits | 4 | 10,6 | 10 | 92,33% |
| Digits | 5 | 12,5 | 10 | 93,70% |
| Digits | 6 | 6,5 | 10 | 89,13% |
| Digits | 7 | 10,4 | 10 | 94,99% |
| Digits | 8 | 21,5 | 10 | 86,02% |
| Digits | 9 | 15,2 | 10 | 85,49% |
| Breast Cancer | 0 | 14,5 | 10 | 87,62% |
| Breast Cancer | 1 | 28,7 | 10 | 92,72% |

[Theo lớp, mọi điều kiện](results/tables/per_class.csv) · [Độ phủ lớp thấp nhất](results/figures/worst_class_logistic.pdf) · [Đánh đổi độ phủ và kích thước](results/figures/tradeoff.pdf)

## 4. Khi giảm dữ liệu thích nghi

Giữ nguyên mô hình, tập kiểm tra và hiệu chỉnh ở b = 8, logistic, mục tiêu 90%. Chỉ thay số mẫu đích không nhãn dùng cho Estimated WCP. TV và RMSE so sánh trọng số trên mẫu hiệu chỉnh sau khi loại bỏ hằng số tỉ lệ. MAE khối lượng đo sai số tuyệt đối trung bình của khối lượng điểm mới tại vô cực.

| Dữ liệu | Tỉ lệ | n thích nghi | TV | RMSE | MAE khối lượng | Phủ | Sai lệch tuyệt đối |
|---|---:|---:|---:|---:|---:|---:|---:|
| Digits | 100% | 100,5 | 0,094 | 0,313 | 0,00119 | 89,90% | 3,57% |
| Digits | 25% | 24,8 | 0,132 | 0,427 | 0,00173 | 87,66% | 4,72% |
| Breast Cancer | 100% | 27,3 | 0,167 | 0,504 | 0,00611 | 90,53% | 4,90% |
| Breast Cancer | 25% | 6,5 | 0,267 | 0,771 | 0,00913 | 85,00% | 8,16% |

Với 25% mẫu thích nghi, sai số trọng số và sai lệch tuyệt đối của độ phủ đều tăng trên cả hai bộ. Giảm cỡ mẫu cũng làm thay đổi độ biến động của mô hình miền. Không thể quy toàn bộ chênh lệch độ phủ cho một chỉ số sai số duy nhất.

## 5. Hai kịch bản bổ sung

Xác suất chọn tăng khi cường độ trung bình của ảnh Digits giảm hoặc bán kính trung bình của mẫu Breast Cancer tăng. Nhánh hiếm tăng tần suất vùng biên thấp nhất theo ngưỡng 5% với b = 64. Bảng ghi độ phủ ở mục tiêu 90%, hồi quy logistic và khoảng cỡ mẫu kiểm tra qua các seed.

| Dữ liệu | Kịch bản | n kiểm tra | Split CP | Oracle WCP | Estimated WCP | ShiftGuard |
|---|---:|---:|---:|---:|---:|---:|
| Digits | Chọn lọc | 71–103 | 90,89% | 91,02% | 92,14% | 91,73% |
| Digits | Hiếm | 18–31 | 25,35% | 96,95% | 93,80% | 77,50% |
| Breast Cancer | Chọn lọc | 19–50 | 92,92% | 92,29% | 86,62% | 90,54% |
| Breast Cancer | Hiếm | 3–21 | 37,73% | 94,85% | 84,40% | 63,24% |

Trong kịch bản chọn lọc, độ phủ của Split CP đã gần hoặc vượt 90%. Ước lượng trọng số có thể làm kết quả xấu đi, đặc biệt khi hàm logit tuyến tính theo z không biểu diễn chính xác log của xác suất giữ có sàn dương. Đây là mô phỏng trên đặc trưng thực, không xác nhận khả năng tổng quát hoá sang một cơ sở thu thập mới.

### Độ nhạy với ngưỡng cắt

Mỗi ô ghi độ phủ / số nhãn trung bình ở mục tiêu 90% với hồi quy logistic. Các mức cắt được so sánh trên cùng trọng số ước lượng trước khi cắt. Ngưỡng 2 được ấn định từ đầu.

| Ngưỡng | Digits b = 8 | Digits hiếm | Breast Cancer b = 8 | Breast Cancer hiếm |
|---|---:|---:|---:|---:|
| 1 | 86,78% / 0,97 | 57,85% / 0,81 | 84,90% / 0,90 | 49,35% / 0,59 |
| 1,5 | 88,56% / 1,01 | 70,72% / 1,09 | 88,63% / 0,95 | 63,24% / 0,77 |
| 2 | 89,02% / 1,03 | 77,50% / 1,28 | 89,54% / 0,96 | 63,24% / 0,81 |
| 3 | 89,72% / 1,06 | 84,57% / 1,54 | 90,53% / 0,98 | 77,07% / 1,05 |
| 5 | 89,90% / 1,09 | 90,40% / 1,81 | 90,53% / 0,98 | 84,40% / 1,26 |
| 10 | 89,90% / 1,10 | 93,80% / 1,98 | 90,53% / 0,98 | 84,40% / 1,26 |
| Không cắt | 89,90% / 1,10 | 93,80% / 2,03 | 90,53% / 0,98 | 84,40% / 1,26 |

Trong nhánh hiếm trên Digits, khi cắt ở 2, ESS trung bình tăng từ 43,7 lên 171,7 nhưng độ phủ giảm 16,31 điểm phần trăm. TV thực nghiệm đổi từ 0,164 thành 0,526.

Trong nhánh hiếm trên Breast Cancer, khi cắt ở 2, ESS trung bình tăng từ 46,6 lên 65,3 nhưng độ phủ giảm 21,17 điểm phần trăm. TV thực nghiệm đổi từ 0,408 thành 0,527.

Ở nhánh hiếm trên Breast Cancer, Oracle có ngưỡng vô hạn trên trung bình 38,47% số mẫu và trả đủ hai nhãn trên 59,96%. Điều này xảy ra khi khối lượng của điểm mới vượt mức sai phủ cho phép. Một ngưỡng hữu hạn cũng có thể trả đủ nhãn.

![Độ nhạy theo ngưỡng cắt](results/figures/clipping.png)

### Ví dụ thất bại

Các ví dụ sau được chọn hậu nghiệm theo độ phủ ShiftGuard thấp nhất ở nhánh hiếm với logistic và mục tiêu 90%. Chúng minh hoạ cơ chế thất bại, không ước lượng tần suất thất bại.

- **Digits, seed 37.** Có 8/300 mẫu hiệu chỉnh và 22/24 mẫu kiểm tra trong vùng hiếm. Estimated chứa nhãn đúng ở 23/24 trường hợp, ShiftGuard ở 11/24. Tỉ lệ tập rỗng của ShiftGuard là 29,17%.

- **Breast Cancer, seed 151.** Có 8/95 mẫu hiệu chỉnh và 4/4 mẫu kiểm tra trong vùng hiếm. Estimated chứa nhãn đúng ở 3/4 trường hợp, ShiftGuard ở 1/4. Tỉ lệ tập rỗng của ShiftGuard là 50,00%.

[Ví dụ thất bại](results/figures/failures.pdf) · [Phân phối trọng số](results/figures/weights.pdf) · [ESS](results/figures/ess.pdf) · [Sai số tỉ số](results/figures/ratio_error.pdf) · [Chọn lọc trơn](results/figures/selection.pdf)

## 6. Phạm vi kết luận và tái lập

Thiết kế ưu tiên các quan sát khó theo logistic và cung cấp cho bộ ước lượng các khoảng chứa đúng ranh giới dịch chuyển chính. Điều này có lợi cho việc ước lượng. Dữ liệu ít, đặc biệt trong nhánh hiếm, khiến chỉ số từng lớp kém ổn định. Bảo đảm hữu hạn mẫu của Oracle là bảo đảm biên theo giả định dịch chuyển hiệp biến, không đòi hỏi mỗi lần chia phải đạt mức mục tiêu. Estimated và ShiftGuard là hai đối chứng thực nghiệm. Không có chứng nhận độ phủ mới cho quy tắc cắt cố định.

Python 3.12.0. Thời gian chạy thí nghiệm chính 8,111 giây, gồm ghi dữ liệu thô, không gồm kiểm thử, tái chạy, lập bảng và vẽ hình. 28 kiểm thử đạt. Hai lần thực thi khớp hoàn toàn các ID, trọng số, mã băm tập dự đoán và chỉ số ngoài thời gian. Xem [nhật ký kiểm thử](results/tests.txt), [xác minh](results/validation.txt), [môi trường](results/environment.json) và [lệnh tái lập](README.md#reproduction).

Từ thư mục ShiftGuard trên máy đã cài các phụ thuộc, chạy lệnh sau.

~~~powershell
py -3.12 scripts/reproduce.py
~~~

[Kết quả từng lần chia](results/raw/runs.csv) · [Số đếm theo lớp](results/raw/per_class.csv) · [Trọng số](results/raw/weights.csv) · [ID và ngưỡng thiết kế](results/raw/manifest.json) · [Tất cả hình PNG và PDF](results/figures/)
