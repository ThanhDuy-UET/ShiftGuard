# Cơ sở toán học của ShiftGuard

Ký hiệu $P$ là phân phối nguồn, $Q$ là phân phối đích, $Z=(X,Y)$ và $\mathcal Y=\{0,\ldots,K-1\}$. Mức sai phủ đặt trước là $\alpha=0.10$. Đại lượng cần đánh giá là xác suất **nhãn đúng thuộc tập dự đoán** trên một quan sát đích mới. Mọi phát biểu lý thuyết dưới đây đều có thể điều kiện hoá trên mô hình và quy tắc tạo dịch chuyển đã được học bằng các mẫu độc lập với tập hiệu chỉnh và điểm đích.

## 1. Tính hoán đổi được và Split Conformal

Dãy $Z_1,\dots,Z_{n+1}$ có tính hoán đổi được nếu với mọi hoán vị $\pi$,

$$
(Z_1,\ldots,Z_{n+1})\overset{d}{=}(Z_{\pi(1)},\ldots,Z_{\pi(n+1)}).
$$

Các mẫu độc lập cùng phân phối thoả điều kiện này. Sau khi khớp mô hình trên tập huấn luyện riêng, cố định xác suất dự báo $\hat p_y(x)$. Dùng điểm không phù hợp $s(x,y)=1-\hat p_y(x)$ cho mọi phương pháp. Điểm lớn tương ứng với nhãn ít được mô hình ủng hộ. Bảo đảm hạng không đòi hỏi xác suất dự báo đã được hiệu chỉnh hoàn hảo, nhưng chất lượng mô hình ảnh hưởng đến kích thước tập.

Đặt $S_i=s(X_i,Y_i)$ trên $n$ mẫu hiệu chỉnh. Sắp tăng dần thành $S_{(1)},\dots,S_{(n)}$. Với $k=\lceil(n+1)(1-\alpha)\rceil$, chọn $q=S_{(k)}$ nếu $k\le n$, ngược lại chọn $+\infty$. Trả về

$$
C(x)=\{y\in\mathcal Y:s(x,y)\le q\}.
$$

Nếu điểm hiệu chỉnh và điểm thật tại mẫu mới hoán đổi được, hạng của điểm mới sau khi phá hoà ngẫu nhiên là đều trên $1,\ldots,n+1$. Quy tắc lấy cả các điểm bằng ngưỡng chỉ có thể tăng độ phủ. Do đó

$$
\Pr\{Y_{n+1}\in C(X_{n+1})\}\ge k/(n+1)\ge 1-\alpha.
$$

Khi không có điểm bằng nhau, độ phủ bằng $k/(n+1)$. Đây là bảo đảm biên trên cả mẫu hiệu chỉnh và điểm mới, không buộc từng lớp, từng $x$, từng tập hiệu chỉnh đã cố định hoặc từng lần chạy đạt 90%. Xem [Shafer và Vovk](https://jmlr.org/papers/v9/shafer08a.html) và [Lei và cộng sự](https://doi.org/10.1080/01621459.2017.1307116).

## 2. Dịch chuyển hiệp biến có kiểm soát

Giả thiết $Q_X\ll P_X$ và $Q(Y\mid X)=P(Y\mid X)$ gần khắp nơi theo $Q_X$. Khi đó $dQ/dP=w(X)$ với $w=dQ_X/dP_X$ và $\mathbb E_P w=1$. Vì xác suất phủ cục bộ có thể phụ thuộc vào $X$, việc thay đổi tần suất các vùng khó có thể làm giảm hoặc tăng độ phủ của Split CP.

Cố định $m(x)=\hat p_{(1)}(x)-\hat p_{(2)}(x)$, trong đó chỉ số ở đây sắp xác suất **giảm dần**. Dùng phân vị $\tau$ của biên $m$ trên mẫu thiết kế độc lập, xác định $H=\{x:m(x)\le\tau\}$. Với hệ số $b\ge1$, giữ mỗi ứng viên đích độc lập khi $U\le a_b(X)$, $U\sim\mathrm{Uniform}(0,1)$, trong đó

$$
r_b(x)=1+(b-1)\mathbf 1_H(x),\qquad a_b(x)=r_b(x)/b.
$$

Theo công thức Bayes, đặt $h=P_X(H)$ thì

$$
Q_b(dx,dy)=\frac{a_b(x)}{\mathbb E_P a_b(X)}P(dx,dy),\qquad
w_b(x)=\frac{r_b(x)}{1+(b-1)h},\qquad
Q_b(H)=\frac{bh}{1+(b-1)h}.
$$

Quy tắc chỉ dùng $X$, nên phân phối có điều kiện của nhãn được giữ nguyên. Mọi điểm có xác suất được giữ dương. Trên một phân phối nguồn thực nghiệm đều gồm $M$ dòng, tỉ số chuẩn hoá của luật nghiêng tương ứng là $M r_b(x)/\sum_{j=1}^M r_b(x_j)$. Trong mô hình tổng thể, $h$ chưa biết và có thể khác mức phân vị thiết kế. **Oracle dùng trực tiếp $r_b$ đã biết chính xác**, vì hằng số chung triệt tiêu trong tất cả các khối lượng. Không ước lượng $h$ từ tập kiểm tra. Không coi một tập được giữ hữu hạn là bản sao chính xác của luật đích.

Để giải thích hiệu ứng, cố định bộ dự đoán Split và gọi $c_H,c_L$ là độ phủ trong và ngoài $H$ khi hai vùng có xác suất dương. Hiệu độ phủ giữa đích và nguồn bằng $(Q_b(H)-h)(c_H-c_L)$. Chỉ khi vùng biên thấp thực sự có độ phủ kém hơn thì hướng dịch chuyển này mới gây giảm độ phủ trong kỳ vọng. Báo cáo cả hai vùng.

## 3. Phân vị conformal có trọng số

Cho $v_i=v(X_i)$ và $v_*=v(x)$, $W=\sum_i v_i$. Khối lượng hiệu chỉnh là $p_i=v_i/(W+v_*)$, khối lượng tại điểm mới là $p_*=v_* /(W+v_*)$. Đặt

$$
\mu_x=\sum_{i=1}^n p_i\delta_{S_i}+p_*\delta_{+\infty},\quad
q_v(x)=\inf\{t\in\overline{\mathbb R}:\mu_x((-\infty,t])\ge1-\alpha\},
\qquad C_v(x)=\{y:s(x,y)\le q_v(x)\}.
$$

Sắp điểm một lần và cộng dồn trọng số theo cùng thứ tự. Lấy vị trí đầu tiên có tổng tích luỹ ít nhất $(1-\alpha)(W+v_*)$. Nếu vượt $W$ thì trả $+\infty$, tức toàn bộ $K$ nhãn. Với trọng số dương, điều này tương đương $p_*>\alpha$. Khi bằng đúng $\alpha$, ngưỡng vẫn hữu hạn. Không nội suy phân vị, không bỏ khối lượng của điểm mới, không tự động thêm nhãn dự báo cao nhất khi tập rỗng. Xem mức phủ cấu hình là một phân số thập phân. Quy đổi các trọng số float64 đã lưu sang cùng đơn vị nguyên bằng mẫu số chung là luỹ thừa của hai. So sánh tích chéo bằng số nguyên để phân biệt trường hợp bằng ngưỡng và vượt ngưỡng sát nhau. Phép so sánh này không loại bỏ sai số ước lượng trọng số.

**Bảo đảm hữu hạn mẫu.** Với $Z_i$ hiệu chỉnh độc lập cùng luật $P$, $Z_*$ độc lập theo $Q$, điểm số đã cố định và $v=cw$ với $c>0$, ta có $\Pr_{P^n\times Q}\{Y_*\in C_v(X_*)\}\ge 1-\alpha$. Khi biết đa tập gộp, khả năng một phần tử là điểm đích tỉ lệ với $w(X)$ của nó. Phân vị của điểm thật theo các xác suất này phủ ít nhất $1-\alpha$ khối lượng. Thay điểm thật của ứng viên đích bằng $+\infty$ chỉ có thể nâng ngưỡng. Đây là trường hợp split của [Tibshirani và cộng sự, 2019, Corollary 1 và Theorem 2](https://proceedings.neurips.cc/paper/2019/file/8fb21ee7a2207526da55a679f0332de2-Paper.pdf). Với $v\equiv1$ thu lại Split CP.

### Kiểm tra chéo bằng xác suất đuôi

Với một nhãn ứng viên $y$, điều kiện $s(x,y)\le q_v(x)$ tương đương với việc tổng khối lượng có điểm **nhỏ hơn hẳn** $s(x,y)$ chưa đạt $1-\alpha$. Lấy phần bù cho quy tắc tương đương

$$
y\in C_v(x)\quad\Longleftrightarrow\quad
\frac{v_*+\sum_i v_i\mathbf 1\{S_i\ge s(x,y)\}}{W+v_*}>\alpha.
$$

Dấu lớn hơn ở vế phải là nghiêm ngặt. [Chương trình xác minh](scripts/validate.py) dùng phép tính này trên tất cả nhãn ứng viên, không gọi hàm phân vị và không đọc nhãn kiểm tra. Chương trình so sánh mã băm của toàn bộ ma trận dự đoán và kiểm tra riêng tần suất ngưỡng vô hạn bằng $v_*>\alpha(W+v_*)$. [Nhật ký](results/validation.txt) ghi kết quả.

## 4. Ước lượng tỉ số và giới hạn của việc cắt trọng số

**Cập nhật cho lần chạy v2.** Dùng cả $\alpha=0.10$ và $0.05$. Theo [giao thức v2](EXPERIMENT_PROTOCOL.md), ước lượng logistic thay cho tỉ số bảng đếm v1. Đặc trưng $\phi(x)$ gồm bốn chỉ báo khoảng biên và biến z chuẩn hoá bằng mẫu thiết kế. Với $n_R$ quan sát nguồn, $n_A$ quan sát đích, mô hình miền có logit $f(x)=\beta_0+\beta^\top\phi(x)$. Đặt

$$
\widehat w(x)=\exp\left(\operatorname{clip}\left(f(x)+\log(n_R/n_A),-30,30\right)\right).
$$

Giới hạn log dùng chung chỉ để ổn định số. Với Estimated, dùng trực tiếp $\widehat w$. Với ShiftGuard, lấy $\min(\widehat w,2)$ trên cả hai phía. Một hàm logit tuyến tính theo z có thể không khớp quy tắc lấy mẫu trơn có sàn dương. Các giả thiết của chứng minh oracle giữ nguyên cho quy tắc lấy mẫu này bằng cách thay $r_b$ bởi xác suất giữ $a(x)$.

Nếu $D$ là chỉ báo miền đích trong mẫu trộn và $\eta(x)=\Pr(D=1\mid X=x)$ thì $w(x)=[\eta(x)/(1-\eta(x))]\Pr(D=0)/\Pr(D=1)$. Phải hiệu chỉnh tỉ lệ lấy mẫu hai miền. [Menon và Ong](https://proceedings.mlr.press/v48/menon16.html) phân tích mối liên hệ giữa ước lượng xác suất lớp và tỉ số mật độ.

**Phương án v1 lưu để đối chiếu, không thực thi.** Dùng bốn khoảng biên phân chia tại các phân vị 5%, 25%, 50% của tập thiết kế. Với số mẫu nguồn tham chiếu $n_R$, số mẫu thích nghi đích $n_A$ và số đếm tương ứng trong khoảng $j$, đặt

$$
\hat w_j=\frac{(N_{A,j}+1/2)/(n_A+4/2)}{(N_{R,j}+1/2)/(n_R+4/2)}.
$$

Đây là ước lượng trực tiếp tỉ số xác suất từng khoảng, tương ứng với mô hình miền rời rạc có làm trơn. Ranh giới trùng thì giữ đủ bốn chỉ số, gán điểm bằng ngưỡng vào khoảng bên trái. Phân hoạch chứa biên của vùng dịch chuyển nên tỉ số thật không đổi trong từng khoảng có xác suất dương. Đây là điều kiện thuận lợi có chủ ý để nghiên cứu sai số do ít mẫu. Không cung cấp $b$ hoặc trọng số thật cho bộ ước lượng.

**Quy tắc dùng chung.** Ký hiệu $\hat w_{j(x)}$ dưới đây được thay bởi $\widehat w(x)$ trong v2.

- Estimated WCP dùng $v(x)=\hat w_{j(x)}$.
- ShiftGuard dùng $v(x)=\min(\hat w_{j(x)},2)$ cho **cả** hiệu chỉnh và điểm mới. Cắt trên thang tỉ số xác suất đã chuẩn hoá ở công thức trên, trước khi chuẩn hoá khối lượng conformal. Ngưỡng 2 là lựa chọn thực nghiệm cố định. Việc chỉ nhân toàn bộ trọng số với một hằng số sẽ không thay đổi phân vị.

Với hàm $v$ dương được học độc lập, điều kiện hoá trên dữ liệu phụ, đặt $\bar v=v/\mathbb E_P v$ và $dQ_v=\bar v\,dP$. Áp dụng bảo đảm oracle cho $Q_v$ rồi chuyển xác suất của cùng biến cố sang $Q$ bằng khoảng cách biến phân toàn phần cho ta

$$
\Pr_{P^n\times Q}\{Y_*\in C_v(X_*)\}
\ge 1-\alpha-\mathrm{TV}(Q,Q_v)
=1-\alpha-\tfrac12\mathbb E_{P_X}|w(X)-\bar v(X)|.
$$

Lập luận dùng cùng luật hiệu chỉnh $P^n$ ở hai vế. Sai số tổng thể chưa biết nên bất đẳng thức này không chứng nhận độ phủ 90% cho hai biến thể ước lượng. Cắt có thể giảm độ biến động nhưng làm giảm trọng số ở vùng khó ngay cả khi tỉ số được ước lượng tốt. Không áp dụng kết quả riêng của CLISF cho ShiftGuard.

## 5. Chẩn đoán

Cỡ mẫu hiệu dụng trên **tập hiệu chỉnh** là $\mathrm{ESS}=(\sum_i v_i)^2/\sum_i v_i^2$, thuộc $[1,n]$ với trọng số dương. Báo cáo cả $\mathrm{ESS}/n$. Trọng số gần đều cho ESS cao dù có thể sai hướng. Nếu vùng hiếm không xuất hiện trong hiệu chỉnh, ESS thậm chí có thể bằng $n$. Vì vậy cần xem thêm số mẫu trong vùng khó, khối lượng điểm mới và tần suất ngưỡng vô hạn.

Với $u_i(v)=v_i/\sum_j v_j$ trên cùng tập hiệu chỉnh, ghi $D_{\rm cal}(v)=\tfrac12\sum_i|u_i(v)-u_i(r_b)|$. Đại lượng này bất biến theo thang đo và chỉ đo sai biệt trên các điểm đã quan sát. Không thay nó vào bất đẳng thức tổng thể. Ghi thêm trung bình $|p_*(v)-p_*(r_b)|$ trên điểm đích để phát hiện sai lệch ở vùng vắng mặt trong hiệu chỉnh. Chỉ tính các chẩn đoán oracle sau khi cố định tập dự đoán.
