"""从归档结果生成论文插图，不修改原始实验记录。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import MaxNLocator
import numpy as np

from verify import ROOT, child, digest, require

OUTPUT = ROOT / "reproduced/reduced-plots"
DATA = ROOT / "legacy/reduced_transport/coursework2"

PATHS = {
    "A": "预训练",
    "B": "预训练 + 逐点微调",
    "C": "预训练 + 逐点微调 + 多步训练",
    "single": "预训练 + 逐点微调 + 单步训练",
    "analytic_discrete": "解析闭合",
    "A_to_C": "预训练 + 多步训练",
    "C_random": "随机初始化 + 多步训练",
    "S_random": "随机初始化 + 单步训练",
}
COLORS = dict(zip(PATHS, ("#3d4b5a", "#326ca8", "#007767", "#a55400",
                         "#9a9a9a", "#6553a3", "#864271", "#a84932")))
QUANTITIES = (
    ("离子温度", "keV"),
    ("电子温度", "keV"),
    ("电子密度", r"$10^{19}\,\mathrm{m}^{-3}$"),
)
MAIN = ("A", "B", "C", "single")


def read(relative_path):
    return json.loads((DATA / relative_path).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUTPUT / name, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def grid(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dfe5eb", linewidth=0.6)
    axis.spines[["right", "top"]].set_visible(False)


def bar_figure(metrics, paths, name, log=False):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65))
    fig.subplots_adjust(wspace=0.34, bottom=0.24)
    y_minima = (0.009, 0.012, 0.00035)
    for index, (axis, (label, unit), log_minimum) in enumerate(zip(axes, QUANTITIES, y_minima)):
        values = np.array([metrics[key][index] for key in paths])
        base = log_minimum if log else 0
        positions = np.arange(len(paths))
        if log:
            axis.set_yscale("log")
        bars = axis.bar(positions, values - base, bottom=base, width=0.67,
                        color=[COLORS[key] for key in paths])
        for x, value in zip(positions, values):
            axis.annotate(f"{value:.6g}", (x, value), xytext=(0, 4),
                          textcoords="offset points", ha="center", va="bottom",
                          fontsize=9, rotation=90)
        upper = base * (values.max() / base) ** (1 / 0.64) if log else values.max() * 1.65
        axis.set(ylim=(base, upper), xticks=[], title=label, ylabel=f"RMSE ({unit})")
        if not log:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        grid(axis)
    fig.legend(bars, [PATHS[key] for key in paths], loc="lower center",
               bbox_to_anchor=(0.5, -0.07), ncol=2, columnspacing=2.2, frameon=False)
    save(fig, name)


PROFILE_STYLES = {
    "reference": ("-", "x"),
    "A": ((0, (7, 3)), "o"),
    "B": ("-.", "s"),
    "C": ((0, (4, 2)), "^"),
    "single": (":", "D"),
}


def marked_curve(axis, x, y, *, color, style, points, label):
    linestyle, marker = style
    axis.plot(x, y, color=color, linestyle=linestyle, marker=marker,
              markerfacecolor="none", markeredgewidth=1.15, markersize=4.5,
              markevery=points, linewidth=1.4, label=label)


def profiles_figure():
    with np.load(DATA / "teacher_21MW.npz") as archive:
        rho = archive["rho"]
    predictions = {}
    for key in MAIN:
        with np.load(DATA / f"validated/{key}_21MW.npz") as archive:
            predictions[key] = archive["profiles"]
            reference = archive["reference"]
            times = archive["t_s"]
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 8.25), sharex=True)
    fig.subplots_adjust(hspace=0.48, wspace=0.42, bottom=0.19)
    snapshots = (20, 80)
    time_indices = [np.flatnonzero(times == time).item() for time in snapshots]
    for column, (label, unit) in enumerate(QUANTITIES):
        for row, (time, time_index) in enumerate(zip(snapshots, time_indices)):
            axis = axes[row, column]
            marked_curve(axis, rho, reference[time_index, :, column], color="#242424",
                         style=PROFILE_STYLES["reference"], points=(0, 5), label="参考轨迹")
            for offset, key in enumerate(MAIN, start=1):
                marked_curve(axis, rho, predictions[key][time_index, :, column],
                             color=COLORS[key], style=PROFILE_STYLES[key],
                             points=(offset, 5), label=PATHS[key])
            axis.set(title=f"{time} s · {label}", ylabel=unit)
            grid(axis)

        axis = axes[2, column]
        for row, (time, time_index) in enumerate(zip(snapshots, time_indices)):
            difference = predictions["C"][time_index, :, column] - predictions["single"][time_index, :, column]
            marked_curve(axis, rho, difference, color=("#285b8b", "#8e4715")[row],
                         style=(("-", "o"), ("--", "s"))[row],
                         points=(row, 4), label=f"{time} s 的差值")
        axis.axhline(0, color="#777777", linewidth=0.7, zorder=0)
        axis.ticklabel_format(style="sci", axis="y", scilimits=(-2, 2), useMathText=True)
        axis.set(title=f"{label} · 多步减单步", xlabel="归一化半径 ρ", ylabel=unit)
        grid(axis)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    diff_handles, diff_labels = axes[2, 0].get_legend_handles_labels()
    fig.legend(handles + diff_handles, labels + diff_labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.005), ncol=2, columnspacing=2.2,
               handlelength=3.3, frameon=False)
    save(fig, "profiles_21MW_paths.pdf")


def validation_figure():
    random = read("random_continued/training_summary.json")["histories"]
    histories = {
        "A_to_C": read("A_direct_trajectory/C_from_A_history.json")["validation"],
        "C": read("validated/C_history.json")["validation"],
        "single": read("validated/single_history.json")["validation"],
        **{key: random[key]["validation"] for key in ("C_random", "S_random")},
    }
    series = {key: np.asarray(history).T for key, history in histories.items()}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 5.75), sharex="col",
                             gridspec_kw={"height_ratios": (2, 1)})
    fig.subplots_adjust(wspace=0.35, hspace=0.15, bottom=0.24)
    for column, (title, keys) in enumerate(zip(
        ("(a) 预训练或逐点微调起点", "(b) 随机初始化"),
        (("A_to_C", "C", "single"), ("C_random", "S_random")),
    )):
        axis = axes[0, column]
        styles = [("-", "o"), ("--", "^"), (":", "s")] if column == 0 else [("--", "^"), (":", "s")]
        for offset, (key, style) in enumerate(zip(keys, styles)):
            updates, losses = series[key]
            stride = max(2, len(updates) // 16)
            marked_curve(axis, updates, losses, color=COLORS[key], style=style,
                         points=(offset * (stride // 2), stride), label=PATHS[key])
        axis.set(title=title, ylabel="19 MW 验证损失", yscale="log")
        grid(axis)

        multi_updates, multi_losses = series[keys[-2]]
        single_updates, single_losses = series[keys[-1]]
        np.testing.assert_array_equal(multi_updates, single_updates)
        relative_difference = 100 * (multi_losses - single_losses) / single_losses
        axis = axes[1, column]
        axis.axhline(0, color="#777777", linewidth=0.7, zorder=0)
        marked_curve(axis, multi_updates, relative_difference, color="#333333", style=("-", "o"),
                     points=(0, max(1, len(multi_updates) // 16)), label="相对差值")
        axis.set(xlabel="轨迹训练更新次数", ylabel="相对差值 (%)")
        axis.yaxis.set_major_locator(MaxNLocator(4))
        grid(axis)
    for axis in axes[:, 1]:
        axis.axvline(120, color="#888888", linestyle="-.", linewidth=0.9)
    handles, labels = zip(*(axis.get_legend_handles_labels() for axis in axes[0]))
    fig.legend(sum(handles, []), sum(labels, []), loc="lower center",
               bbox_to_anchor=(0.5, -0.015), ncol=2, columnspacing=2.2,
               handlelength=3.3, frameon=False)
    save(fig, "validation_paths.pdf")


def main():
    global OUTPUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--font", type=Path, help="CJK font file, e.g. wqy-zenhei.ttc or simhei.ttf")
    options = p.parse_args()
    fonts = [Path("C:/Windows/Fonts/simhei.ttf"), Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")]
    font_path = options.font or next((f for f in fonts if f.is_file()), None)
    require(font_path and font_path.is_file(), "Provide a Chinese font file with --font")
    files = json.loads((DATA.parent / "manifest.json").read_bytes())["files"]
    require(len(files) == 112, "Missing reduced-model records")
    for name, record in files.items():
        require(digest(child(DATA.parent, name)) == record["sha256"], f"Changed file: {name}")
    OUTPUT = options.output.resolve()
    require(not OUTPUT.exists() and not OUTPUT.is_relative_to(DATA.parent), "Choose a new output directory")
    OUTPUT.mkdir(parents=True)
    fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": ["DejaVu Sans", FontProperties(fname=font_path).get_name()],
                         "font.size": 12, "pdf.fonttype": 42, "axes.unicode_minus": False})
    metrics = read("validated/metrics.json")["mean_rmse"]
    bar_figure(metrics, (*MAIN, "analytic_discrete"), "mean_rmse_paths.pdf")
    profiles_figure()
    validation_figure()
    extra = {
        "A_to_C": read("A_direct_trajectory/audit.json")["mean_rmse"]["A_to_C"],
        **read("random_continued/audit.json")["mean_rmse"],
    }
    bar_figure({**metrics, **extra}, ("A", "A_to_C", "C", "C_random", "S_random"),
               "initialization_rmse_paths.pdf", log=True)
    print("OK  Four reduced-model figures at", OUTPUT)


if __name__ == "__main__":
    main()
