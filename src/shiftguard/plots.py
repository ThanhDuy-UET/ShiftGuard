"""Vietnamese, print-ready illustrations generated from the saved run tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

DATASETS = {"digits": "Digits", "breast_cancer": "Breast Cancer"}
MODELS = {"logistic": "Hồi quy logistic", "forest": "Rừng ngẫu nhiên"}
METHODS = {
    "split": ("Split CP", "#57637B", "s", (0, (3, 1.8))),
    "oracle": ("Oracle WCP", "#275DAA", "^", (0, (6, 1.8))),
    "estimated": ("Estimated WCP", "#00806B", "o", "-"),
    "shiftguard": ("ShiftGuard", "#C45116", "D", (0, (4, 1.5, 1, 1.5))),
}
TEXT, MUTED, GRID = "#172D44", "#496076", "#DBE3EB"
TARGETS = (.90, .95)
MAIN_X = np.arange(4)
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": TEXT,
    "axes.labelcolor": TEXT, "axes.labelsize": 10, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#BFCBD6", "axes.linewidth": .8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
    "ytick.major.size": 0, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.frameon": False, "legend.fontsize": 10, "legend.handlelength": 2.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 9,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def _grid(title, subtitle, rows=2, cols=2, height=None):
    h = height or (7.35 if rows == 2 else 4.65)
    fig, axes = plt.subplots(rows, cols, figsize=(10.0, h), squeeze=False)
    fig.subplots_adjust(left=.093, right=.969, top=1-1.27/h, bottom=.92/h,
                        hspace=.48, wspace=.27)
    fig.text(.042, 1-.14/h, title, fontsize=16, fontweight="bold", va="top")
    fig.text(.043, 1-.52/h, subtitle, fontsize=10.2, color=MUTED, va="top")
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, linewidth=.75)
        ax.tick_params(pad=5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return fig, axes


def _legend(fig, handles=None):
    if handles is None:
        handles = [Line2D([], [], color=c, marker=m, ls=ls, lw=1.8, ms=6,
                          label=label) for label, c, m, ls in METHODS.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .007),
               ncol=len(handles), columnspacing=2.0)


def _finish(fig, folder, stem):
    for ext in ("pdf", "png"):
        extra = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        fig.savefig(folder / f"{stem}.{ext}", dpi=300, **extra)
    plt.close(fig)


def _ref(ax, target):
    ax.axhline(target, color="#243B53", lw=1.1, ls=(0, (1.6, 2.2)), alpha=.8)


def _line(ax, x, y, name, **opts):
    _, color, marker, ls = METHODS[name]
    ax.plot(x, y, color=color, linestyle=ls, marker=marker, lw=1.9, ms=6.2,
            markeredgewidth=.65, markeredgecolor="white", **opts)


def _trends(summary, folder, model, metric):
    title, ylabel, stem = {
        "coverage": ("Độ phủ theo mức dịch chuyển", "Độ phủ", "coverage"),
        "set_size": ("Kích thước tập dự đoán theo mức dịch chuyển", "Số nhãn trung bình", "set_size"),
        "worst_coverage": ("Độ phủ thấp nhất giữa các lớp", "Độ phủ lớp thấp nhất", "worst_class"),
    }[metric]
    detail = {"coverage": "Đường chấm chỉ mức phủ mục tiêu.",
              "set_size": "Tính cả tập rỗng và tập đủ nhãn.",
              "worst_coverage": "Chỉ xét lớp có mặt trong từng mẫu kiểm tra."}[metric]
    fig, axes = _grid(title, f"{MODELS[model]}  ·  Trung bình 10 lần chia  ·  {detail}")
    data = summary[(summary.classifier == model) & (summary.branch == "main") &
                   (summary.method != "clip")]
    col = metric + "_mean"
    lo, hi = data[col].min(), data[col].max()
    limits = ((np.floor(20*lo-0.55)/20, 1.005) if metric != "set_size" else
              (np.floor(10*lo-.5)/10, np.ceil(10*hi+.5)/10))
    for i, target in enumerate(TARGETS):
        for j, (dataset, label) in enumerate(DATASETS.items()):
            ax = axes[i, j]
            ax.set_title(f"{label}   /   Mục tiêu {target:.0%}", pad=8)
            part = data[(data.dataset == dataset) & (data.target == target)]
            if metric == "coverage":
                _ref(ax, target)
            for method in METHODS:
                y = part[part.method == method].sort_values("tilt")[col]
                _line(ax, MAIN_X, y, method)
            ax.set(xlim=(-.11, 3.11), ylim=limits)
            ax.set_xticks(MAIN_X, ["1", "2", "4", "8"])
            if metric == "coverage":
                ax.set_yticks([.7, .8, .9, .95, 1])
            if metric == "worst_coverage":
                ax.set_yticks([.5, .6, .7, .8, .9, 1])
            if metric != "set_size":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Hệ số dịch chuyển b")
    _legend(fig)
    _finish(fig, folder, stem + "_" + model)


def _tradeoff(summary, folder):
    fig, axes = _grid("Độ phủ và kích thước tập dự đoán",
                      "Dịch chuyển b = 8  ·  Ký hiệu rỗng và đặc lần lượt chỉ mục tiêu 90% và 95% của cùng phương pháp.")
    data = summary[(summary.branch == "main") & (summary.tilt == 8)]
    for i, (model, model_name) in enumerate(MODELS.items()):
        for j, (dataset, label) in enumerate(DATASETS.items()):
            ax = axes[i, j]
            ax.set_title(f"{label}   /   {model_name}", pad=8)
            part = data[(data.dataset == dataset) & (data.classifier == model)]
            for t in TARGETS:
                _ref(ax, t)
            for method, (_, color, marker, ls) in METHODS.items():
                a = part[part.method == method].sort_values("target")
                x, y = a.set_size_mean.to_numpy(), a.coverage_mean.to_numpy()
                ax.plot(x, y, ls=ls, color=color, lw=1.7)
                for k in (0, 1):
                    ax.scatter(x[k], y[k], marker=marker, s=46, edgecolors=color,
                               facecolors=color if k else "white", lw=1.4, zorder=4)
            ax.set_ylim(.70, 1.001)
            ax.set_yticks([.7, .8, .9, .95, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.margins(x=.12)
            if j == 0:
                ax.set_ylabel("Độ phủ")
            if i:
                ax.set_xlabel("Số nhãn trung bình")
    _legend(fig)
    _finish(fig, folder, "tradeoff")


def _weights(weights, folder):
    fig, axes = _grid("Phân phối trọng số hiệu chỉnh",
                      "Hàm phân phối thực nghiệm  ·  Chia trọng số cho trung bình từng lần chia  ·  Trục ngang logarit.")
    for i, (branch, title) in enumerate([("main", "b = 8"), ("stress", "Vùng hiếm, b = 64")]):
        for j, (dataset, label) in enumerate(DATASETS.items()):
            ax = axes[i, j]
            d = weights[(weights.dataset == dataset) & (weights.branch == branch) &
                        (weights.tilt.isin([8, 64]))]
            ax.set_title(f"{label}   /   {title}", pad=8)
            ax.set_xscale("log")
            for method, (_, color, _, ls) in METHODS.items():
                v = (np.ones(len(d)) if method == "split" else
                     (d[method] / d.groupby("seed")[method].transform("mean")).dropna().to_numpy())
                x = np.sort(v)
                ax.step(np.r_[.03, x, 50.], np.r_[np.arange(len(x)+1)/len(x), 1.], where="post",
                        color=color, lw=1.9, ls=ls)
            ax.set_ylim(-.025, 1.025)
            ax.set_yticks([0,.25,.5,.75,1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(axis="x", which="minor", length=0)
            ax.set_xlim(.03, 50)
            ax.set_xticks([.05, .1, 1, 10, 40], ["0,05", "0,1", "1", "10", "40"])
            if not j:
                ax.set_ylabel("Tỉ lệ tích luỹ")
            if i:
                ax.set_xlabel("Trọng số tương đối")
    _legend(fig)
    _finish(fig, folder, "weights")


def _ess(summary, folder):
    fig, axes = _grid("Cỡ mẫu hiệu dụng của tập hiệu chỉnh",
                      "Điểm biểu diễn trung bình của ESS / n. Đoạn thẳng biểu diễn ±1 độ lệch chuẩn giữa 10 lần chia.",
                      rows=1, height=4.9)
    for ax, (dataset, label) in zip(axes[0], DATASETS.items()):
        part = summary[(summary.classifier == "logistic") & (summary.dataset == dataset)
                       & (summary.target == .90) & (summary.branch != "quarter")]
        ax.set_title(f"{label}   /   n = {300 if dataset == 'digits' else 95}", pad=8)
        for i, (method, (_, color, marker, _)) in enumerate(METHODS.items()):
            d = part[part.method == method].set_index("tilt").loc[[1,2,4,8,0,64]]
            ax.errorbar(np.arange(6)+(i-1.5)*.16, d.ess_fraction_mean, yerr=d.ess_fraction_std,
                        ls="none", color=color, marker=marker, ms=5.5, lw=1.25, capsize=2)
        ax.axvline(3.5, color=GRID, ls="--")
        ax.set_xticks(range(6), ["1","2","4","8","Chọn lọc","Hiếm"])
        ax.set_ylim(0,1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Hệ số b và hai kịch bản bổ sung")
    axes[0, 0].set_ylabel("ESS / n")
    _legend(fig)
    _finish(fig, folder, "ess")


def _clipping(summary, folder):
    fig, axes = _grid("Tác động của ngưỡng cắt trọng số",
                      "Hồi quy logistic  ·  Mục tiêu 90%  ·  Dải màu đánh dấu ngưỡng 2 của ShiftGuard.")
    caps = [1, 1.5, 2, 3, 5, 10, 0]
    x = np.arange(len(caps))
    styles = [("main","Dịch chuyển b = 8","#275DAA","o","-"),
              ("stress","Vùng hiếm b = 64","#B54817","D","--")]
    for j, (dataset, label) in enumerate(DATASETS.items()):
        for i, metric in enumerate(("coverage_mean", "set_size_mean")):
            ax = axes[i, j]
            ax.set_title(f"{label}   /   " + ("Độ phủ" if not i else "Kích thước tập"), pad=8)
            ax.axvspan(1.76, 2.24, color="#FBEAD9", zorder=-1)
            for branch, _, color, marker, ls in styles:
                a = summary[(summary.classifier == "logistic") & (summary.target == .9) &
                            (summary.dataset == dataset) & (summary.branch == branch)]
                y = a.set_index("cap").loc[caps, metric]
                ax.plot(x, y, ls=ls, color=color, marker=marker, ms=6, lw=1.9)
            ax.set_xlim(-.22, 6.56)
            ax.set_xticks(x, ["1", "1,5", "2", "3", "5", "10", "Không cắt"])
            if not i:
                _ref(ax, .9)
                ax.set_ylim(.4, 1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                ax.set_ylim(.4, 2.2)
                ax.set_xlabel("Ngưỡng cắt")
            if not j:
                ax.set_ylabel("Số nhãn trung bình" if i else "Độ phủ")
    _legend(fig, [Line2D([], [], label=name, color=c, ls=ls, marker=m, lw=2)
                  for _, name, c, m, ls in styles])
    _finish(fig, folder, "clipping")


def _failures(cases, folder):
    fig, axes = _grid("Hai trường hợp thiếu phủ trong vùng hiếm",
                      "Hồi quy logistic  ·  b = 64  ·  Chọn lần chia có độ phủ ShiftGuard thấp nhất ở mục tiêu 90%.",
                      height=6.65)
    fig.subplots_adjust(left=.165, right=.965, bottom=.115, hspace=.52, wspace=.21)
    y = np.arange(4)
    colors = [v[1] for v in METHODS.values()]
    for i, (dataset, label) in enumerate(DATASETS.items()):
        data = cases[cases.dataset == dataset].set_index("method").loc[list(METHODS)]
        n, seed = int(data.n_test.iloc[0]), int(data.seed.iloc[0])
        for j, col in enumerate(("coverage", "set_size")):
            ax = axes[i, j]
            ax.grid(False)
            ax.grid(axis="x", color=GRID, lw=.75)
            ax.set_ylim(3.6, -.65)
            ax.set_yticks(y, [v[0] for v in METHODS.values()] if not j else [""]*4)
            bars = ax.barh(y, data[col], height=.55, color=colors)
            if not j:
                ax.set_title(f"{label}   /   seed {seed}, n = {n}", pad=8)
                ax.set_xlim(0, 1.24)
                ax.set_xticks([0,.25,.5,.75,1])
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.axvline(.90, color=TEXT, lw=1, ls=":", zorder=0)
                tags = [f"{int(v)}/{n}" for v in data.n_covered]
            else:
                ax.set_title(f"{label}   /   Số nhãn trung bình", pad=8)
                ax.set_xlim(0, data.set_size.max() * 1.22)
                ax.xaxis.set_major_locator(MaxNLocator(5))
                tags = [f"{v:.2f}".replace(".", ",") for v in data.set_size]
            ax.bar_label(bars, labels=tags, padding=4, color=TEXT, fontsize=9.6)
    fig.text(.042, .039, "Cột trái ghi số dự đoán chứa nhãn đúng trên tổng số mẫu. Hai ví dụ được chọn sau khi đánh giá.",
             color=MUTED, fontsize=9.5)
    _finish(fig, folder, "failures")


def _errors(runs, folder):
    fig, axes = _grid("Sai số trọng số và mức thiếu phủ",
                      "Hồi quy logistic  ·  Mục tiêu 90%  ·  Mỗi điểm là một lần chia ở một điều kiện dịch chuyển.")
    palette = {"main": ("Nhánh chính", "#3066AF", "o"),
               "quarter": ("Ít mẫu thích nghi", "#1D8A78", "s"),
               "selection": ("Chọn lọc", "#91559B", "^"),
               "stress": ("Vùng hiếm", "#CB571E", "D")}
    for i, method in enumerate(("estimated", "shiftguard")):
        for j, (dataset, label) in enumerate(DATASETS.items()):
            ax = axes[i, j]
            ax.set_title(f"{label}   /   {METHODS[method][0]}", pad=8)
            for branch, (_, c, m) in palette.items():
                a = runs[(runs.method == method) & (runs.target == .9) &
                         (runs.dataset == dataset) & (runs.classifier == "logistic") &
                         (runs.branch == branch)]
                ax.scatter(a.ratio_tv, a.shortfall, color=c, marker=m, s=30,
                           alpha=.75, edgecolors="white", linewidths=.4)
            ax.set(xlim=(-.02,.82), ylim=(-.035,.8))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if i:
                ax.set_xlabel("Khoảng cách TV trên tập hiệu chỉnh")
            if not j:
                ax.set_ylabel("Mức thiếu phủ")
    _legend(fig, [Line2D([], [], color=c, marker=m, ls="", label=label)
                  for label, c, m in palette.values()])
    _finish(fig, folder, "ratio_error")


def _selection(runs, folder):
    fig, axes = _grid("Độ phủ dưới cơ chế chọn mẫu trơn",
                      "Mục tiêu 90%  ·  Điểm nhỏ biểu diễn 10 lần chia, thanh ngang biểu diễn giá trị trung bình.")
    for i, (model, name) in enumerate(MODELS.items()):
        for j, (dataset, label) in enumerate(DATASETS.items()):
            ax = axes[i, j]
            ax.set_title(f"{label}   /   {name}", pad=8)
            d = runs[(runs.dataset == dataset) & (runs.classifier == model) &
                     (runs.target == .9) & (runs.branch == "selection")]
            _ref(ax, .9)
            for k, (method, (_, color, marker, _)) in enumerate(METHODS.items()):
                y = d[d.method == method].sort_values("seed").coverage
                ax.scatter(k+np.linspace(-.19,.19,len(y)), y, marker=marker,
                           color=color, s=25, alpha=.55, linewidths=0)
                ax.hlines(y.mean(), k-.28, k+.28, color=color, lw=3)
            ax.set_xticks(range(4), ["Split", "Oracle", "Estimated", "ShiftGuard"])
            ax.set_xlim(-.48,3.48)
            ax.set_ylim(min(.55, runs.loc[runs.branch == "selection", "coverage"].min()-.03),1.025)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if j == 0:
                ax.set_ylabel("Độ phủ")
    fig.text(.043, .04, "Ưu tiên ảnh Digits có cường độ trung bình thấp hoặc mẫu Breast Cancer có bán kính trung bình lớn.",
             color=MUTED, fontsize=9.5)
    _finish(fig, folder, "selection")


def _paired(deltas, folder):
    fig, axes = _grid("Thay đổi sai lệch tuyệt đối khi dùng trọng số",
                      "Hồi quy logistic  ·  Mục tiêu 90%  ·  b = 8  ·  Giá trị âm nghĩa là gần mục tiêu hơn.",
                      rows=1, height=5.2)
    sub = deltas[(deltas.branch == "main") & (deltas.tilt == 8) &
                 (deltas.comparison == "minus_split") & (deltas.classifier == "logistic") &
                 (deltas.target == .9) & (deltas.method != "clip")]
    extent = 100*sub.abs_deviation
    methods = ("oracle", "estimated", "shiftguard")
    for ax, (dataset, label) in zip(axes[0], DATASETS.items()):
        ax.set_title(label, pad=9)
        wide = (sub[sub.dataset == dataset].pivot(index="seed", columns="method",
                                                  values="abs_deviation")[list(methods)] * 100)
        ax.axhline(0, color=TEXT, lw=1.1, ls="--")
        for row in wide.to_numpy():
            ax.plot(range(3), row, lw=1, color="#BDCAD6", alpha=.85, zorder=1)
        for i, method in enumerate(methods):
            _, color, marker, _ = METHODS[method]
            ax.scatter(np.full(len(wide), i), wide[method], marker=marker,
                       s=24, color=color, zorder=3, alpha=.70)
            mean = wide[method].mean()
            ax.hlines(mean, i-.26, i+.26, lw=2.6, color=color, zorder=4)
            ax.text(i+.08, mean+1, f"{mean:+.1f}".replace(".", ","), color=color,
                    fontweight="bold", fontsize=10, zorder=5,
                    bbox={"facecolor":"white", "edgecolor":"none", "pad":.7, "alpha":.9})
        ax.set_xlim(-.38, 2.52)
        ax.set_ylim(extent.min()-1.8, extent.max()+2.5)
        ax.set_xticks(range(3), [METHODS[m][0] for m in methods])
    axes[0, 0].set_ylabel("Chênh lệch (điểm phần trăm)")
    fig.text(.043,.056, "Mỗi đường mảnh nối ba chênh lệch trên cùng một lần chia. Thanh màu biểu diễn trung bình của 10 lần chia.",
             color=MUTED, fontsize=9.4)
    _finish(fig, folder, "paired_deviation")


def render(runs, weights, tables, folder):
    folder.mkdir(parents=True, exist_ok=True)
    summary = tables["summary"]
    with plt.rc_context(STYLE):
        for model in MODELS:
            for metric in ("coverage", "set_size", "worst_coverage"):
                _trends(summary, folder, model, metric)
        _tradeoff(summary, folder)
        _weights(weights, folder)
        _ess(summary, folder)
        _clipping(tables["clipping"], folder)
        _failures(tables["failures"], folder)
        _errors(runs, folder)
        _selection(runs, folder)
        _paired(tables["paired_by_seed"], folder)
    print("Wrote 14 figure pairs to", folder.name)
