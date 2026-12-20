# Giao thức thực nghiệm

## Phiên bản 2 áp dụng cho thí nghiệm thực thi

Theo yêu cầu giai đoạn 2, [cấu hình v2](configs/phase2.json) mở rộng v1 trước khi xem kết quả. Phần v1 bên dưới được giữ để đối chiếu. V2 thay thế cách ước lượng tỉ số, số mức phủ, mô hình, nhánh bổ sung và khoá kết quả. Giữ nguyên sáu vai trò, cỡ mẫu, luồng ngẫu nhiên và mười seed. Không có bước chọn siêu tham số theo kết quả kiểm tra.

1. Mức phủ 90% và 95%. Hồi quy logistic chuẩn hoá là mô hình chính. Random forest gồm 160 cây, ít nhất hai quan sát mỗi lá, số biến xét ở mỗi nút bằng căn bậc hai số đặc trưng. Dùng biên của **cùng mô hình logistic** cho thiết kế ở cả hai mô hình. Mỗi mô hình tự tính điểm không phù hợp và bộ dự đoán riêng.
2. Bộ phân loại miền là hồi quy logistic L2, C=1, hệ số chặn tự do, không cân bằng lớp. Đầu vào gồm bốn biến chỉ báo khoảng biên và một đặc trưng liên tục z. Tham chiếu nguồn có nhãn miền 0, tập thích nghi có nhãn miền 1. Tỉ số bằng odds nhân số lượng nguồn chia số lượng đích thực tế của nhánh. Không dùng bảng tần suất làm trơn của v1. Ngưỡng cắt 2 cố định ở cả hiệu chỉnh và dự đoán. Các ngưỡng khác chỉ để phân tích độ nhạy.
3. Nhánh chính và nhánh hiếm theo v1. Thêm nhánh **selection** mô phỏng xu hướng thu nhận nhiều ảnh chữ số có cường độ trung bình thấp hoặc ưu tiên mẫu có bán kính trung bình lớn. Đặt $g=-\mathrm{mean}(X)$ trên Digits, $g=X_0$ trên Breast Cancer và $z=(g-\mathrm{median}_{design}(g))/\mathrm{IQR}_{design}(g)$, dùng mẫu thiết kế riêng. Nếu IQR bằng 0, mẫu số bằng 1. Giữ mỗi ứng viên độc lập với xác suất $a(x)=0.08+0.92\,\mathrm{expit}(2(z-1))$. Oracle dùng $a(x)$ vì $dQ_X/dP_X=a(x)/E_P[a(X)]$. Đây là kịch bản mô phỏng có chồng lấp, không phải dữ liệu chuyển viện hay thay đổi thiết bị thực. Biến z có sẵn cho bộ ước lượng ở mọi nhánh nhưng không truyền hàm chấp nhận. Đặc trưng dùng để chọn mẫu không dùng nhãn. Mã tilt=0 dành riêng cho selection, nhóm quan tâm là $z\ge1$.
4. Tại b=8 và nhánh hiếm b=64, bổ sung năm mức cắt 1, 1.5, 3, 5, 10. Dùng lại dòng ShiftGuard cho 2 và Estimated cho không cắt. Nhánh quarter giữ 25% mẫu thích nghi như v1. Không tối ưu mức cắt. Khoá gồm dataset, classifier, seed, branch, tilt, target, method, cap. Mã cap=0 nghĩa là không cắt. Có $2\times2\times10\times2\times(16+4+4+2+10)=2880$ dòng dự kiến.
5. Bổ sung độ chính xác nhãn có xác suất lớn nhất, độ phủ từng lớp kèm cỡ mẫu, mức phủ lớp thấp nhất **trong các lớp có quan sát** của từng seed. Lớp vắng mặt nhận NA. Không diễn giải mức thấp nhất khi ít quan sát như bảo đảm công bằng. Sai số tỉ số gồm TV thực nghiệm trên hiệu chỉnh, RMSE sau khi chia từng vector cho trung bình riêng, và sai số tuyệt đối trung bình của khối lượng điểm kiểm tra. Không chuẩn hoá riêng trước khi tính phân vị.
6. Thời gian đo bằng đồng hồ đơn điệu theo mili giây. model_ms gồm huấn luyện, dự báo các tập và điểm hiệu chỉnh. ratio_ms gồm khớp và dự báo bộ phân loại miền. predict_ms gồm tạo trọng số, tính ngưỡng và mặt nạ. runtime_ms = ratio_ms + predict_ms, biểu diễn chi phí bổ sung cho một phương pháp nếu chạy riêng. Các bước dùng chung được tái sử dụng nên không cộng các dòng thành thời gian chạy toàn bộ.
7. So sánh chính theo v1 trên logistic ở 90%. Báo cáo cả chênh lệch ghép cặp theo seed, độ lệch chuẩn mẫu và số seed khả dụng. Với trường hợp thất bại, minh hoạ seed có độ phủ ShiftGuard thấp nhất của từng bộ trong nhánh hiếm, logistic, 90%, phá hoà theo seed tăng dần. Gắn nhãn đây là ví dụ chọn hậu nghiệm, không dùng để chỉnh tham số.

## Bản lưu v1

Đóng băng [cấu hình](configs/protocol.json) trước khi chạy. Mục tiêu phủ biên là 90%. Công thức và điều kiện bảo đảm ở [METHODOLOGY.md](METHODOLOGY.md). Mọi kích thước dưới đây là số dòng trước khi tạo miền đích.

## 1. Dữ liệu và phân tách

Đã kiểm tra bằng scikit-learn 1.7.2 trên máy. Cả hai bộ đều có toàn bộ giá trị hữu hạn và không có hai vector đặc trưng trùng khớp hoàn toàn.

| Bộ dữ liệu | Số dòng | Số đặc trưng | Số dòng theo mã lớp tăng dần |
|---|---:|---:|---|
| load_digits | 1.797 | 64 | 178, 182, 177, 183, 181, 182, 181, 179, 174, 180 |
| load_breast_cancer | 569 | 30 | 212, 357 |

| Vai trò theo thứ tự cắt | Digits | Breast Cancer | Dữ liệu được phép dùng |
|---|---:|---:|---|
| Huấn luyện | 540 | 170 | X, Y để khớp mô hình |
| Thiết kế | 150 | 50 | X để xác định phân vị biên |
| Tham chiếu nguồn | 200 | 65 | X để ước lượng tỉ số |
| Hiệu chỉnh | 300 | 95 | X, Y cho điểm và phân vị |
| Ứng viên thích nghi | 270 | 80 | X qua lấy mẫu đích rồi ước lượng tỉ số |
| Ứng viên kiểm tra | 337 | 109 | X qua lấy mẫu đích và dự đoán, Y chỉ khi đánh giá |

1. Dùng thứ tự gốc của loader. Với từng seed trong 11, 23, 37, 53, 71, 89, 107, 131, 151, 173 và mã bộ dữ liệu 0 cho Digits hoặc 1 cho Breast Cancer, dùng NumPy SeedSequence([seed, mã]).spawn(4) và default_rng riêng cho hoán vị, lọc thích nghi, lọc kiểm tra, lấy mẫu phụ thích nghi. Không phân tầng theo nhãn. Cắt một hoán vị theo bảng. Kiểm tra giao rỗng theo cặp và hợp đủ tất cả ID. Không lấy mẫu hoàn lại.
2. Tách nhãn kiểm tra khỏi giao diện học. Không truyền nhãn của các tập chỉ dùng X vào bất kỳ hàm học hay tạo dịch chuyển nào. Khớp StandardScaler và LogisticRegression chỉ trên huấn luyện với L2, C=1, lbfgs, max_iter=3000, tol=0.0001, không cân bằng lớp, random_state bằng seed. Đặt một luồng BLAS. Kiểm tra thứ tự classes_ và đủ lớp. Lưu cảnh báo hội tụ, đánh dấu lỗi thiếu lớp thay vì đổi seed.
3. Tính biên giữa hai xác suất lớn nhất. Dùng numpy.quantile với method="inverted_cdf" trên mẫu thiết kế để chốt ba ngưỡng 5%, 25%, 50%. Các khoảng đóng bên phải. Lưu ngưỡng từng seed. Chỉ khớp mô hình và các ngưỡng một lần cho mỗi bộ và seed.
4. Lọc từng tập ứng viên bằng các số đều độc lập theo [công thức lấy mẫu](METHODOLOGY.md). Dùng lại cùng vector số đều giữa các mức để so sánh theo cặp. Không đổi vai trò của dòng bị loại. Với giả định các dòng gốc i.i.d., sau khi cố định thiết kế và số lượng được giữ, các mẫu đích được giữ có luật $Q_b$ và hai nhóm độc lập. Trên bảng dữ liệu cố định, phân tách không giao nhau chỉ mô phỏng giả định này. Các lần chia lại có thể trùng dòng.
5. Tính trọng số ước lượng bằng bảng tần suất bốn khoảng trên tham chiếu nguồn và thích nghi đã lọc, cộng 0,5 mỗi ô. Bộ ước lượng chỉ nhận biên và ngưỡng. Không khớp lại trên X kiểm tra hay hiệu chỉnh. Mọi phương pháp dùng cùng mô hình, điểm, tập hiệu chỉnh và ID đích cho từng điều kiện.
6. Cố định tất cả mặt nạ dự đoán trước khi mở nhãn kiểm tra tương ứng. Tách hàm đánh giá khỏi hàm dự đoán. Không thay đổi cấu hình dựa vào kết quả của bất kỳ seed nào. Không chuyển tham số giữa các lần chia.

## 2. Ma trận thử nghiệm

| Nhánh | Vùng khó H | Hệ số b | Phương pháp | Số dòng kết quả dự kiến |
|---|---|---|---|---:|
| Chính | biên ≤ phân vị 25% | 1, 2, 4, 8 | Split, Oracle, Estimated, ShiftGuard | 320 |
| Thử sức chịu đựng | biên ≤ phân vị 5% | 64 | cả bốn | 80 |
| Giảm dữ liệu thích nghi | như nhánh chính | 8 | Estimated, ShiftGuard | 40 |

Mỗi dòng tương ứng một bộ, seed, nhánh, b và phương pháp. Với $b=1$ giữ toàn bộ. Khi $b>1$ giữ mọi điểm trong H và mỗi điểm ngoài H với xác suất $1/b$. Nếu $h=0.25$ thì tại $b=8$ tỉ lệ giữ kỳ vọng là 34,375%. Nếu $h=0.05$ thì tại $b=64$ chỉ còn khoảng 6,48%, tương đương khoảng 7 điểm kiểm tra trên Breast Cancer. Đây là minh hoạ theo giả định, chưa phải kết quả. Báo cáo riêng nhánh hiếm.

Nhánh giảm dữ liệu dùng ngẫu nhiên $\max(1,\lfloor n_A/4\rfloor)$ dòng thích nghi đã giữ nếu $n_A>0$. Cùng mẫu con cho hai phương pháp, so với dòng tương ứng dùng đủ dữ liệu tại $b=8$. Giữ nguyên tham chiếu, hiệu chỉnh, kiểm tra và mô hình. Không dò ngưỡng cắt. Nếu không có điểm đích kiểm tra thì ghi NA cho chỉ số kiểm tra. Nếu không có mẫu thích nghi thì ghi NA cho phương pháp cần ước lượng, vẫn chạy Split và Oracle khi có thể. Luôn lưu dòng, số lượng và lý do, không vẽ lại mẫu.

## 3. Chỉ số và phân tích

Với $m$ điểm kiểm tra được giữ, tính trên từng seed, không gán thêm trọng số cho mẫu đích.

- Độ phủ $\hat c=m^{-1}\sum_j\mathbf 1\{Y_j\in C(X_j)\}$, chênh lệch có dấu $\hat c-0.9$, thiếu phủ $\max(0,0.9-\hat c)$ và sai lệch tuyệt đối $|\hat c-0.9|$. Báo cáo chênh lệch theo điểm phần trăm.
- Kích thước trung bình $m^{-1}\sum_j|C(X_j)|$, tỉ lệ tập rỗng, một nhãn, đủ K nhãn và ngưỡng vô hạn. Tập đủ nhãn cũng có thể xuất hiện ở ngưỡng hữu hạn. Không loại tập rỗng khỏi mẫu số.
- Lưu số mẫu mỗi miền trước và sau lọc, số dòng H trong hiệu chỉnh và kiểm tra, độ phủ trong và ngoài H, số đếm từng ô miền, ESS, ESS/n, trọng số lớn nhất, tỉ lệ trọng số ước lượng vượt 2 trong hiệu chỉnh, $D_{\rm cal}$ và sai số khối lượng điểm mới. Nhóm rỗng nhận NA.
- Tổng hợp riêng từng bộ, nhánh, hệ số và phương pháp bằng trung bình không trọng số theo seed hợp lệ, độ lệch chuẩn mẫu (ddof=1), số seed hợp lệ trên 10 và khoảng số điểm kiểm tra. Độ lệch chuẩn cần ít nhất hai seed. Tính hiệu trên các cặp seed cùng hợp lệ trước khi tổng hợp. Báo cáo cả hiệu độ phủ và hiệu kích thước. Không suy luận độc lập giữa các seed, không dùng kiểm định trên các dòng kiểm tra gộp.
- So sánh kích thước kèm độ phủ đạt được. Không gọi tập nhỏ hơn là tốt hơn nếu phải đánh đổi bằng thiếu phủ. Đồ thị gồm độ phủ theo b với đường 90%, kích thước theo độ phủ, sai số trọng số theo thiếu phủ và bảng riêng cho nhánh hiếm.

## 4. Hợp đồng đầu ra và kiểm thử

Ghi results/raw/runs.csv với khoá duy nhất (dataset, seed, branch, tilt, method), status và các chỉ số trên. Lưu cấu hình, phiên bản phần mềm, mã băm dữ liệu và ID phân tách trong manifest. Xuất bảng tổng hợp và hiệu ghép cặp ở results/tables/, hình ở results/figures/. Không lưu nhãn từng bệnh nhân trong đầu ra.

Trước chạy chính, kiểm thử phân vị bằng tay, hoà điểm, $k>n$, khối lượng điểm mới bằng và vượt $\alpha$, bất biến nhân hằng số, cắt cả hai phía, ESS với trọng số đều và Split trùng Oracle khi $b=1$. Thử hoán vị nhãn kiểm tra và xác nhận mặt nạ dự đoán không đổi. Chạy lại cùng seed phải tái tạo ID và chỉ số trong dung sai số học. Đối chiếu đủ 440 khoá kể cả NA.
