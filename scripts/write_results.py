"""Build the Vietnamese Phase 2 results note from validated tables only."""
from pathlib import Path
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shiftguard.paths import RESULTS, ROOT, read_config

NAMES = {"digits": "Digits", "breast_cancer": "Breast Cancer"}
MODELS = {"logistic": "Logistic", "forest": "Rừng ngẫu nhiên"}
METHODS = {"split": "Split CP", "oracle": "Oracle WCP", "estimated": "Estimated WCP",
           "shiftguard": "ShiftGuard"}


def num(value, precision=2):
    return f"{value:.{precision}f}".replace(".", ",")


def pct(value):
    return num(value*100) + "%"


def main():
    cfg = read_config(RESULTS / "configuration.json")
    env = read_config(RESULTS / "environment.json")
    checks = (RESULTS / "validation.txt").read_text(encoding="utf-8")
    tests = (RESULTS / "tests.txt").read_text(encoding="utf-8")
    passed = re.search(r"(\d+) passed", tests)
    if not passed or "PASS independent repeat" not in checks or cfg["version"] != 2:
        raise RuntimeError("Run tests and validate the v2 results against an independent repeat first")

    def table(name):
        return pd.read_csv(RESULTS / "tables" / f"{name}.csv")

    totals, pairs, deltas = table("summary"), table("paired"), table("paired_by_seed")
    failures, classes = table("failures"), table("per_class")
    index = ["dataset", "classifier", "target", "branch", "tilt", "method"]
    summary = totals[totals.method != "clip"].set_index(index, verify_integrity=True)

    def cell(dataset, method, tilt=8, target=.9, model="logistic", branch="main"):
        return summary.loc[(dataset, model, target, branch, tilt, method)]

    lines = []

    def paragraph(text):
        lines.extend([text, ""])

    def grid(header, rows):
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] + ["---:"]*(len(header)-1)) + "|")
        for row in rows:
            if len(row) != len(header):
                raise ValueError("Table shape")
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    paragraph("# ShiftGuard · Kết quả thực nghiệm giai đoạn 2")
    paragraph("**Kết quả chính.** Khi tăng tần suất các mẫu có biên phân loại thấp, "
              "ước lượng tỉ số mật độ giúp độ phủ tiến gần mục tiêu 90% trên cả hai bộ dữ liệu. "
              "Cắt trọng số ở mức 2 làm giảm kích thước tập dự đoán. Trong nhánh vùng hiếm, "
              "mức cắt này làm mất phần lớn trọng số cần dành cho vùng khó và gây thiếu phủ.")
    paragraph(f"Thực hiện {env['rows']} cấu hình theo lần chia, trong đó {env['statuses']['ok']} "
              f"dòng hợp lệ. Mỗi trung bình có trọng số bằng nhau giữa {len(cfg['seeds'])} lần chia. "
              "Ký hiệu ± chỉ độ lệch chuẩn mẫu giữa các lần chia, không phải khoảng tin cậy. "
              "Các seed độc lập về luồng số ngẫu nhiên nhưng có thể sử dụng lại cùng quan sát. "
              "Xem [giao thức v2](EXPERIMENT_PROTOCOL.md), [cấu hình](results/configuration.json) "
              "và [bảng tổng hợp đầy đủ](results/tables/summary.csv).")

    paragraph("## 1. Tăng tần suất trường hợp khó")
    paragraph("Bộ phân loại logistic xác định vùng khó bằng phân vị 25% của biên trên mẫu thiết kế. "
              "Giữ toàn bộ quan sát vùng khó và giữ phần còn lại với xác suất 1/b. "
              "Bảng trình bày độ phủ của mô hình logistic tại mục tiêu 90%. "
              "Cột cuối là số mẫu kiểm tra trung bình sau lọc.")
    rows = []
    for ds, name in NAMES.items():
        for b in cfg["main"]["tilts"]:
            rows.append([name, b, *[pct(cell(ds,m,b).coverage_mean) for m in METHODS],
                         num(cell(ds,"split",b).n_test_mean,1)])
    grid(["Dữ liệu", "b", *METHODS.values(), "n kiểm tra"], rows)
    for ds, name in NAMES.items():
        r = cell(ds, "split", 1)
        paragraph(f"Trên {name}, ở b = 1, Split CP phủ {pct(r.hard_coverage_mean)} trong vùng khó "
                  f"và {pct(r.easy_coverage_mean)} ngoài vùng này. Khi b = 8, độ phủ chung "
                  f"giảm {num(100*(r.coverage_mean-cell(ds,'split').coverage_mean))} điểm phần trăm.")
    paragraph("Ở b = 1, mặt nạ dự đoán của Oracle và Split trùng nhau trên mọi seed, mô hình và mục tiêu. "
              "Phương pháp ước lượng vẫn có thể học được chênh lệch ngẫu nhiên giữa hai mẫu độc lập.")
    paragraph("![Độ phủ theo mức dịch chuyển](results/figures/coverage_logistic.png)")

    paragraph("## 2. Đối chứng chính và chi phí tăng độ phủ")
    paragraph("Tại b = 8, logistic, mục tiêu 90%, tính hiệu **Estimated trừ Split** trong từng lần chia "
              "rồi mới lấy trung bình. Sai lệch tuyệt đối là trị tuyệt đối của độ phủ trừ mục tiêu "
              "trên từng seed. Đơn vị của hai cột đầu sau tên bộ dữ liệu là điểm phần trăm.")
    rows = []
    for ds, name in NAMES.items():
        def primary(df):
            return df[(df.dataset == ds) & (df.classifier == "logistic") & (df.target == .9) &
                      (df.branch == "main") & (df.tilt == 8) & (df.method == "estimated") &
                      (df.comparison == "minus_split")]
        p = primary(pairs).iloc[0]
        a = primary(deltas).abs_deviation
        rows.append([name, num(100*p.coverage_mean),
                     f"{num(100*p.abs_deviation_mean)} ± {num(100*p.abs_deviation_std)}",
                     num(p.set_size_mean,3), f"{(a < -1e-10).sum()}/{len(a)}"])
    grid(["Dữ liệu", "Δ độ phủ", "Δ sai lệch tuyệt đối", "Δ số nhãn", "Lần gần mục tiêu hơn"], rows)
    paragraph("[Đối chiếu từng seed](results/figures/paired_deviation.pdf) · "
              "[Hiệu ghép cặp](results/tables/paired.csv) · [Dữ liệu từng cặp](results/tables/paired_by_seed.csv)")
    rows = []
    for ds, name in NAMES.items():
        for m, method_name in METHODS.items():
            a = cell(ds,m)
            rows.append([name, method_name, f"{num(100*a.coverage_mean)} ± {num(100*a.coverage_std)}",
                         num(a.set_size_mean,3), pct(a.empty_rate_mean), pct(a.worst_coverage_mean),
                         num(a.ess_mean,1), num(a.runtime_ms_mean,3)])
    grid(["Dữ liệu","Phương pháp","Phủ (%)","Số nhãn","Tập rỗng","Lớp thấp nhất","ESS","ms"],rows)
    paragraph("Tập dự đoán có thể rỗng. Vì vậy số nhãn trung bình có thể nhỏ hơn một. "
              "Thời gian ở bảng trên đo phần tính tỉ số nếu có và tạo tập dự đoán cho cả lô, "
              "không gồm thời gian huấn luyện bộ phân loại dùng chung. "
              "ESS cao chỉ nói rằng trọng số ít tập trung, không đo độ đúng của tỉ số.")

    paragraph("## 3. Mô hình thứ hai, mục tiêu 95% và các lớp")
    paragraph("Cùng ID kiểm tra tại b = 8 cho hai mô hình. Độ chính xác lấy nhãn có xác suất cao nhất. "
              "Các cột phương pháp ghi độ phủ và số nhãn trung bình, ngăn cách bằng dấu gạch chéo.")
    rows = []
    for ds, name in NAMES.items():
        for model, label in MODELS.items():
            for t in cfg["targets"]:
                vals = [cell(ds, m, target=t, model=model) for m in METHODS]
                rows.append([name, label, f"{t:.0%}", pct(vals[0].accuracy_mean),
                             *[f"{pct(a.coverage_mean)} / {num(a.set_size_mean)}" for a in vals]])
    grid(["Dữ liệu","Mô hình","Mục tiêu","Chính xác",*METHODS.values()], rows)
    paragraph("Độ phủ lớp thấp nhất được tính trong từng lần chia rồi lấy trung bình. "
              "Với lớp vắng mặt, ghi NA. Giá trị này khác với cực tiểu của các trung bình theo lớp. "
              "Bảng sau ghi độ phủ trung bình từng lớp của Estimated WCP ở b = 8, logistic, mục tiêu 90%.")
    rows = []
    for ds, name in NAMES.items():
        part = classes[(classes.dataset == ds) & (classes.classifier == "logistic") &
                       (classes.branch == "main") & (classes.tilt == 8) & (classes.target == .9) &
                       (classes.method == "estimated")].sort_values("label")
        for a in part.itertuples():
            rows.append([name, a.label, num(a.support_mean,1), a.represented_seeds, pct(a.class_coverage_mean)])
    grid(["Dữ liệu","Mã lớp","Số mẫu trung bình","Số lần có mặt","Độ phủ"], rows)
    paragraph("[Theo lớp, mọi điều kiện](results/tables/per_class.csv) · "
              "[Độ phủ lớp thấp nhất](results/figures/worst_class_logistic.pdf) · "
              "[Đánh đổi độ phủ và kích thước](results/figures/tradeoff.pdf)")

    paragraph("## 4. Khi giảm dữ liệu thích nghi")
    paragraph("Giữ nguyên mô hình, tập kiểm tra và hiệu chỉnh ở b = 8, logistic, mục tiêu 90%. "
              "Chỉ thay số mẫu đích không nhãn dùng cho Estimated WCP. "
              "TV và RMSE so sánh trọng số trên mẫu hiệu chỉnh sau khi loại bỏ hằng số tỉ lệ. "
              "MAE khối lượng đo sai số tuyệt đối trung bình của khối lượng điểm mới tại vô cực.")
    rows = []
    for ds, name in NAMES.items():
        for branch in ["main","quarter"]:
            a = cell(ds,"estimated",branch=branch)
            rows.append([name, "100%" if branch == "main" else "25%", num(a.n_adapt_mean,1),
                         num(a.ratio_tv_mean,3), num(a.ratio_rmse_mean,3), num(a.test_mass_mae_mean,5),
                         pct(a.coverage_mean), pct(a.abs_deviation_mean)])
    grid(["Dữ liệu","Tỉ lệ","n thích nghi","TV","RMSE","MAE khối lượng","Phủ","Sai lệch tuyệt đối"],rows)
    paragraph("Với 25% mẫu thích nghi, sai số trọng số và sai lệch tuyệt đối của độ phủ đều tăng "
              "trên cả hai bộ. Giảm cỡ mẫu cũng làm thay đổi độ biến động của mô hình miền. "
              "Không thể quy toàn bộ chênh lệch độ phủ cho một chỉ số sai số duy nhất.")

    paragraph("## 5. Hai kịch bản bổ sung")
    paragraph("Xác suất chọn tăng khi cường độ trung bình của ảnh Digits giảm hoặc bán kính trung bình của mẫu Breast Cancer tăng. "
              "Nhánh hiếm tăng tần suất vùng biên thấp nhất theo ngưỡng 5% với b = 64. "
              "Bảng ghi độ phủ ở mục tiêu 90%, hồi quy logistic và khoảng cỡ mẫu kiểm tra qua các seed.")
    rows = []
    for ds, name in NAMES.items():
        for br, b, label in [("selection",0,"Chọn lọc"), ("stress",64,"Hiếm")]:
            vals = [cell(ds,m,tilt=b,branch=br) for m in METHODS]
            rows.append([name, label, f"{int(vals[0].test_min)}–{int(vals[0].test_max)}",
                         *[pct(a.coverage_mean) for a in vals]])
    grid(["Dữ liệu","Kịch bản","n kiểm tra",*METHODS.values()],rows)
    paragraph("Trong kịch bản chọn lọc, độ phủ của Split CP đã gần hoặc vượt 90%. "
              "Ước lượng trọng số có thể làm kết quả xấu đi, đặc biệt khi hàm logit tuyến tính theo z "
              "không biểu diễn chính xác log của xác suất giữ có sàn dương. Đây là mô phỏng "
              "trên đặc trưng thực, không xác nhận khả năng tổng quát hoá sang một cơ sở thu thập mới.")
    paragraph("### Độ nhạy với ngưỡng cắt")
    paragraph("Mỗi ô ghi độ phủ / số nhãn trung bình ở mục tiêu 90% với hồi quy logistic. "
              "Các mức cắt được so sánh trên cùng trọng số ước lượng trước khi cắt. Ngưỡng 2 được ấn định từ đầu.")
    clip = table("clipping")
    clip = clip[(clip.classifier == "logistic") & (clip.target == .90)]
    rows = []
    for cap in [1,1.5,2,3,5,10,0]:
        row = ["Không cắt" if cap == 0 else str(cap).replace(".",",")]
        for ds in NAMES:
            for branch in ("main", "stress"):
                a = clip[(clip.cap == cap) & (clip.branch == branch) & (clip.dataset == ds)].iloc[0]
                row.append(f"{pct(a.coverage_mean)} / {num(a.set_size_mean)}")
        rows.append(row)
    grid(["Ngưỡng","Digits b = 8","Digits hiếm","Breast Cancer b = 8","Breast Cancer hiếm"],rows)
    for ds, name in NAMES.items():
        est, sg = [cell(ds,m,64,branch="stress") for m in ("estimated","shiftguard")]
        paragraph(f"Trong nhánh hiếm trên {name}, khi cắt ở 2, ESS trung bình tăng từ "
                  f"{num(est.ess_mean,1)} lên {num(sg.ess_mean,1)} nhưng độ phủ giảm "
                  f"{num(100*(est.coverage_mean-sg.coverage_mean))} điểm phần trăm. "
                  f"TV thực nghiệm đổi từ {num(est.ratio_tv_mean,3)} thành {num(sg.ratio_tv_mean,3)}.")
    a = cell("breast_cancer", "oracle", 64, branch="stress")
    paragraph(f"Ở nhánh hiếm trên Breast Cancer, Oracle có ngưỡng vô hạn trên trung bình "
              f"{pct(a.infinity_rate_mean)} số mẫu và trả đủ hai nhãn trên {pct(a.full_rate_mean)}. "
              "Điều này xảy ra khi khối lượng của điểm mới vượt mức sai phủ cho phép. "
              "Một ngưỡng hữu hạn cũng có thể trả đủ nhãn.")
    paragraph("![Độ nhạy theo ngưỡng cắt](results/figures/clipping.png)")

    paragraph("### Ví dụ thất bại")
    paragraph("Các ví dụ sau được chọn hậu nghiệm theo độ phủ ShiftGuard thấp nhất ở nhánh hiếm "
              "với logistic và mục tiêu 90%. Chúng minh hoạ cơ chế thất bại, không ước lượng tần suất thất bại.")
    for ds, name in NAMES.items():
        d = failures[failures.dataset == ds].set_index("method")
        a, e = d.loc["shiftguard"], d.loc["estimated"]
        paragraph(f"- **{name}, seed {int(a.seed)}.** Có {int(a.n_cal_hard)}/{int(a.n_cal)} mẫu hiệu chỉnh "
                  f"và {int(a.n_test_hard)}/{int(a.n_test)} mẫu kiểm tra trong vùng hiếm. "
                  f"Estimated chứa nhãn đúng ở {int(e.n_covered)}/{int(e.n_test)} trường hợp, "
                  f"ShiftGuard ở {int(a.n_covered)}/{int(a.n_test)}. "
                  f"Tỉ lệ tập rỗng của ShiftGuard là {pct(a.empty_rate)}.")
    paragraph("[Ví dụ thất bại](results/figures/failures.pdf) · [Phân phối trọng số](results/figures/weights.pdf) · "
              "[ESS](results/figures/ess.pdf) · [Sai số tỉ số](results/figures/ratio_error.pdf) · "
              "[Chọn lọc trơn](results/figures/selection.pdf)")
    paragraph("## 6. Phạm vi kết luận và tái lập")
    paragraph("Thiết kế ưu tiên các quan sát khó theo logistic và cung cấp cho bộ ước lượng các "
              "khoảng chứa đúng ranh giới dịch chuyển chính. Điều này có lợi cho việc ước lượng. "
              "Dữ liệu ít, đặc biệt trong nhánh hiếm, khiến chỉ số từng lớp kém ổn định. "
              "Bảo đảm hữu hạn mẫu của Oracle là bảo đảm biên theo giả định dịch chuyển hiệp biến, "
              "không đòi hỏi mỗi lần chia phải đạt mức mục tiêu. Estimated và ShiftGuard là hai "
              "đối chứng thực nghiệm. Không có chứng nhận độ phủ mới cho quy tắc cắt cố định.")
    paragraph(f"Python {env['python']}. Thời gian chạy thí nghiệm chính {num(env['run_seconds'],3)} giây, "
              "gồm ghi dữ liệu thô, không gồm kiểm thử, tái chạy, lập bảng và vẽ hình. "
              f"{passed.group(1)} kiểm thử đạt. Hai lần thực thi khớp hoàn toàn các ID, trọng số, "
              "mã băm tập dự đoán và chỉ số ngoài thời gian. "
              "Xem [nhật ký kiểm thử](results/tests.txt), [xác minh](results/validation.txt), "
              "[môi trường](results/environment.json) và [lệnh tái lập](README.md#reproduction).")
    paragraph("Từ thư mục ShiftGuard trên máy đã cài các phụ thuộc, chạy lệnh sau.")
    paragraph("~~~powershell\npy -3.12 scripts/reproduce.py\n~~~")
    paragraph("[Kết quả từng lần chia](results/raw/runs.csv) · [Số đếm theo lớp](results/raw/per_class.csv) · "
              "[Trọng số](results/raw/weights.csv) · [ID và ngưỡng thiết kế](results/raw/manifest.json) · "
              "[Tất cả hình PNG và PDF](results/figures/)")
    (ROOT / "EXPERIMENT_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote EXPERIMENT_RESULTS.md")


if __name__ == "__main__":
    main()
