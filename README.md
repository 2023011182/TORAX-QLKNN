# TORAX-QLKNN

[中文复现指南](REPRODUCING.zh-CN.md) · [English guide](REPRODUCING.md) · [实验数据](coursework/qlk_reference/deliverables) · [结果表格](results/paper)

本仓库提供论文《托卡马克等离子体输运模拟中基于可微物理求解器的神经网络多步训练研究》的代码、数据和模型权重。

在 ITER 电流爬升模拟中，**QLKNN** 预测湍流通量，**TORAX** 据此推进离子温度、电子温度和电子密度。我们将预测误差通过求解器反向传播到网络，比较单步和多步训练对 80 秒连续预测的影响。参考轨迹由 TORAX 与 QuaLiKiz 耦合生成。

<a id="quickstart"></a>

## 快速开始

使用 Python 3.13 和 NumPy 即可在 CPU 上复算论文的 6 张表。仓库已包含所需数据和权重，无需 GPU、Git LFS 或完整的外部数据库。

```bash
git clone --depth 1 https://github.com/2023011182/TORAX-QLKNN.git
cd TORAX-QLKNN
```

**Linux / macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python tools/verify.py --release
python -m pip install -r requirements.txt
python tools/reproduce.py
```

<details>
<summary>Windows PowerShell</summary>

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe tools\verify.py --release
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\reproduce.py
```

</details>

`tools/reproduce.py` 会用归档权重重新计算逐点预测，并从已保存的输运剖面计算误差。这一步无需重新训练或运行 TORAX。

在 `reproduced/numbers/` 中查看 `summary.json`、`tables/` 下的 6 张表和误差图 `feedback.svg`。重复运行时用 `--output reproduced/run2` 指定新目录。

## 复现实验

重新运行 TORAX 或训练网络需要 Linux 或 WSL2。请先按[环境配置](REPRODUCING.zh-CN.md#environment)安装依赖。以下命令均在仓库根目录执行。

| 目标 | 命令 |
| --- | --- |
| 用论文权重重新预测 3 个测试工况 | `python tools/pipeline.py frozen ../frozen --strict` |
| 从新预测生成表格和误差图 | `python tools/report_run.py ../frozen --strict` |
| 重新训练、验证、测试并分析误差 | `python tools/pipeline.py retrain ../fit --diagnostics` |

如需[重新生成参考轨迹](REPRODUCING.md#reference)，可以回放归档输运系数，也可以[编译并调用 QuaLiKiz](REPRODUCING.md#build)。论文插图可按[图表指南](REPRODUCING.md#figures)单独生成。

## 主要结果

训练窗口长 4 秒。两组都在第 2 秒和第 4 秒计算损失。单步组从第 2 秒的参考状态继续，**多步组从自己预测的状态继续**。每对实验共享初始权重、训练样本顺序和更新次数。

训练集包含 18、20、22 MW，验证集为 19 MW，测试集包含 17、21、23 MW。下表给出[固定权重复测](results/paper/test_128_mean.csv)中三个测试工况的平均综合误差，数值越小越好。求解器在每个 2 秒区间内最多推进 128 步。

| 初始模型 | 未做轨迹训练 | + 单步训练 | + 多步训练 |
| --- | ---: | ---: | ---: |
| 预训练 | 0.219134 | 0.177962 | 0.177023 |
| 预训练 + 逐点微调 | 0.074877 | 0.056725 | **0.056008** |
| 随机初始化 | 未评估 | 2.679104 | 2.391576 |

逐点微调后，多步训练的平均误差比单步训练低 **1.26%**。改善集中在前 20 秒，后 60 秒的平均误差略高。这个结果仅适用于本组算例和训练预算。详见[分时段结果](results/paper/feedback_20s.csv)和[复现范围](REPRODUCING.zh-CN.md#limits)。

![逐点微调后，17、21、23 MW 三个工况的单步误差减去多步误差，按预测时刻绘制。](results/paper/feedback.svg)

图中正值表示多步训练误差更低。左右两图的纵轴刻度不同。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [tools/](tools) · [examples/](examples) | 复现脚本与 20 MW 入门算例 |
| [inputs/](inputs) · [coursework/data/](coursework/data) | ITER 几何、预训练子网和逐点数据集 |
| [coursework/qlk_reference/](coursework/qlk_reference) | 参考求解器、7 条轨迹和收敛记录 |
| [coursework/qlk_experiments/](coursework/qlk_experiments) | [训练代码](coursework/qlk_experiments/src)、[实验配置](coursework/qlk_experiments/configs)、[检查点](coursework/qlk_experiments/runs)和[模型选择记录](coursework/qlk_experiments/checks/locked_models.json) |
| [results/paper/](results/paper) · [figures/](figures) | 论文表格与中英文插图源文件 |
| [provenance/](provenance) · [tests/](tests) | 校验清单、复现记录与测试 |
| [legacy/](legacy) | 早期简化模型与求解器开发记录 |

## 数据与许可

逐点数据选自 [QLKNN10D training set](https://doi.org/10.5281/zenodo.3497066)（CC BY 4.0）。仓库提供筛选后的 13,900 个样本。仅在[从原始数据库核对标签](REPRODUCING.md#points)时需要另行下载约 12.58 GB 的数据。各第三方组件沿用[原始许可](REPRODUCING.zh-CN.md#sources)。

## 贡献

欢迎通过 Issue 报告问题，或从 Fork 提交 Pull Request。涉及数值结果时，请附上运行环境、复现命令和误差对比。
