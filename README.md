# TORAX + QLKNN

**托卡马克等离子体输运模拟中基于可微物理求解器的神经网络多步训练研究**

*Multi-Step Training of Neural Networks with a Differentiable Physics Solver for Tokamak Plasma Transport Simulations*

在 ITER 电流爬升模拟中，QLKNN 预测湍流通量，TORAX 据此推进等离子体状态。我们想知道，训练时让模型接着自己的预测往下算，能否减小 80 秒连续预测的误差。

单步和多步训练用同一个 4 秒窗口，都在第 2 秒和第 4 秒计算损失。单步训练从第 2 秒的参考状态重新出发，多步训练把第 2 秒的预测传入下一个区间。每个 2 秒区间包含多个内部求解步。在先做逐点微调的对照中，加入这一次反馈使平均误差下降 **1.26%**，改善集中在前 20 秒。

![逐点微调后两种训练的逐帧评分差。正值表示多步训练误差更低。右图放大了纵轴。](results/paper/feedback.svg)

图中每个点表示同一时刻单步训练与多步训练的评分之差，正值表示多步训练误差更低。右图放大了纵轴，便于看清后 60 秒内的变化。

## 从零开始复算论文数字


**Quick start** · Python 3.13 + NumPy. [English guide](REPRODUCING.md) · [Verification record](provenance/reproduction.json). The commands below verify the archive, run all eight networks on the held-out point set and reconstruct six tables from the numerical records. For live TORAX evaluation, training and reference generation, see the [reproduction guide](REPRODUCING.md).

从空目录开始。以下命令使用 Linux 或 macOS 的终端。已经下载仓库时，可从创建环境这一步开始。

```bash
git clone --depth 1 https://github.com/2023011182/TORAX-QLKNN.git
cd TORAX-QLKNN
python3.13 -m venv .venv
source .venv/bin/activate
python tools/verify.py --release
python -m pip install -r requirements.txt
python tools/reproduce.py
```

Windows PowerShell 中，进入仓库后可以直接使用虚拟环境内的解释器，无需修改执行策略。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe tools\verify.py --release
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\reproduce.py
```

看到 `OK  Results written to` 后，打开 `reproduced/numbers/summary.json`。预期有 **1,187** 个归档文件、**55** 行论文表格、**256,000** 个逐点输出。`tables/` 下是重新计算的 6 张表，`per_frame.csv` 有 960 行逐帧评分，`pointwise.csv` 有 64 行通道误差，`feedback.svg` 是从评分重新绘制的上图。`supplement.json` 汇总中英文插图数据、两轮 CPU 复算、步长与通量、早期逐点训练和独立一维实验 30 条轨迹的核验结果。重复运行请换新目录，例如 `python tools/reproduce.py --output reproduced/check2`。

这条路径在安装依赖后可以离线执行。它从权重重新计算逐点预测，从归档剖面计算连续预测误差，无需 GPU、云账号、外部数据下载或加载 Pickle。要重新求解剖面，请用下面的 Linux 路径。

## 选择复现范围

| 目标 | 入口 | 会实际重算的内容 |
| --- | --- | --- |
| 只查文件有无缺漏 | `python tools/verify.py --release` | 仅用标准库核验整份原始发布包，包括数据、权重、源码、图稿和复现工具。请在改动文件前运行 |
| [从原权重运行 TORAX](REPRODUCING.md#evaluate) | `python tools/pipeline.py frozen ../frozen --strict` | 8 条路径在 3 个功率下的原盲测、放宽内部步数上限的复测、重选权重复测 |
| [从初始权重重训](REPRODUCING.md#train) | `python tools/pipeline.py retrain ../fit --diagnostics` | 逐点微调、梯度核验、三对单步与多步训练、验证选模、测试及事后分析 |
| 用自己跑出的预测生成论文表格 | `python tools/report_run.py ../fit` | 在 `../fit/paper-tables/` 中生成 6 张表、逐帧数据、反馈图和逐项差异。固定权重时把 `../fit` 换成 `../frozen` |
| [重做逐点样本](REPRODUCING.md#points) | `python tools/rebuild_points.py` | 近邻选择、分组、质量筛选与标签匹配，可另用原始公开数据库 |
| [重新积分参考轨迹](REPRODUCING.md#reference) | `python tools/replay_reference.py ../ref --recorded-transport --full` | 默认 20 MW 粗网格，从初始条件和归档输运系数推进到 80 秒。也可改用通量或实时调用 QuaLiKiz |
| [独立核查物理通量](REPRODUCING.md#flux) | `python tools/recheck_fluxes.py ../scans` | 从 287 帧完整物理状态重建局部输入。编译求解器后加 `--run --build ../qlk-build` 重算通量 |
| [实时耦合与断点续算](REPRODUCING.md#resume) | `python tools/live_segments.py ../live20 --build ../qlk-build --steps 7` | 编译后逐步执行 TORAX 和 QuaLiKiz，用 `--resume` 续算。这里的 7 步指求解器内部步数 |
| [重新出图](REPRODUCING.md#figures) | `python tools/render_figures.py` 和 [figures](figures) | 11 张原始分析图和中英文各 14 张论文图 |
| [复现早期一维实验](legacy/reduced_transport/README.md) | `python tools/reduced_study.py ../reduced` | 独立简化模型的参考轨迹、训练与对照 |
| [早期求解器与逐点训练](legacy/solver_development/README.md) | `python tools/check_development.py`，重跑用 `python tools/replay_development.py ../development` | 首轮逐点拟合、验证分组、求解器校准和 [233 条迭代记录](legacy/solver_development/iterations/residuals.csv) |

**运行上表的物理求解和训练命令前，先完成[环境安装](REPRODUCING.md#environment)。** 建议先用 `python examples/iter_rampup.py --output ../example20 --check` 运行 20 MW 示例。它会回读新生成的 NetCDF，逐个核对 41 帧中的 5,494 个场值。各项复算都写入新目录，保留原始数据。可对照[复现记录](provenance/reproduction.json)判断差异发生在哪一步。

## 数据和程序在哪里

| 内容 | 路径与用途 |
| --- | --- |
| 参考轨迹 | [qlk_reference/deliverables](coursework/qlk_reference/deliverables) 下的 17 至 23 MW 子目录分别保存原始 TORAX 状态、物理通量、粗细步长结果、每 2 秒导出的剖面和收敛记录。可先看 [20 MW 的 CSV](coursework/qlk_reference/deliverables/20MW/profiles_2s.csv) |
| 求解和复核 | [qlk_reference/src](coursework/qlk_reference/src) 汇集中卫和山东的求解与复核程序。[17 MW 局部检查](coursework/qlk_gridcheck17)及[最终计算](coursework/qlk_gridfinal17)单独保留，便于按原目录追溯 |
| 逐点数据 | [data](coursework/data) 保留了 [18,978 个候选点](coursework/data/public)的编号、标签与质量筛选量。筛选后包含 6,653 个训练样本、3,247 个验证样本和 4,000 个测试样本，以及筛选索引和匹配记录。[prepare_points.py](coursework/src/prepare_points.py) 记录近邻选择与分组流程 |
| 原始训练程序 | [qlk_experiments/src](coursework/qlk_experiments/src) 中的 [train_offline.py](coursework/qlk_experiments/src/train_offline.py) 逐点微调，[paired_training.py](coursework/qlk_experiments/src/paired_training.py) 执行三对训练，[heldout.py](coursework/qlk_experiments/src/heldout.py) 做原始盲测 |
| 模型与检查点 | [weights](coursework/qlk_experiments/weights) 保存预训练子网、逐点权重和三种初值。[runs](coursework/qlk_experiments/runs) 保存六条训练路径的 42 个检查点、历史记录和恢复状态。各路径实际选用的文件见 [locked_models.json](coursework/qlk_experiments/checks/locked_models.json) |
| 预测与图表 | [metrics](coursework/qlk_experiments/metrics) 保存逐帧预测和误差，[validation](coursework/qlk_experiments/validation) 保存验证及重选结果，[figures_print](coursework/qlk_experiments/figures_print) 保存早期分析图。[figures](figures) 保存正式中英文论文的 TikZ 图源 |
| 版本与接口 | [环境清单](coursework/configs/requirements.final.lock.txt)、[实验协议](coursework/qlk_experiments/configs/comparison_protocol.json)、[原始接口和补丁](coursework/vendor)、[磁几何及许可](inputs/geometry) |

`coursework/` 保留云端运行时的相对目录，便于按原始程序逐项校验。正式的八组对照以 `coursework/qlk_experiments/` 为准。[examples](examples) 中的 20 MW 算例只用于检查预训练网络和 TORAX 的连接。

## 结果与适用范围

18、20、22 MW 用于训练，19 MW 用于选择权重，17、21、23 MW 用于测试。每条参考轨迹从 0 到 80 秒共 41 帧，初始帧只用于初始化。三条训练轨迹产生 117 个重叠窗口。每一对训练共享初值、批次顺序和 120 次更新，8 个子网的全部层均参与优化。

下表为[内部步上限调至 128 后的复测](results/paper/test_128_mean.csv)，三个测试功率等权平均，综合评分越低越好。

| 初始化或微调路径 | 不再进行轨迹训练 | 加单步训练 | 加多步训练 |
| --- | ---: | ---: | ---: |
| 预训练 | 0.219134 | 0.177962 | 0.177023 |
| 预训练 + 逐点微调 | 0.074877 | 0.056725 | 0.056008 |
| 随机初始化 | 未评估 | 2.679104 | 2.391576 |

逐点微调后，多步训练比单步训练的综合评分低 **1.26%**。改善集中在前 20 秒，后 60 秒的平均误差略高。120 个测试帧中，多步训练在 50 帧的评分更低。详见[分段差值](results/paper/feedback_20s.csv)，其中差值定义为单步减多步，用 10⁻³ 作单位。结论限于这一组模拟工况和训练预算。

- [原盲测](results/paper/test_16_by_power.csv)每个 2 秒区间最多走 16 个内部步，24 次预测中 4 次中断。归档保留中断点、[固定权重复测](results/paper/random_128_retest.csv)和[重新选择权重后的复测](coursework/qlk_experiments/validation/reselect128_ADYL01/retest/summary.json)，三者可以分别追溯。
- [步长核验](results/paper/reference_grid_checks.csv)采用 25 个单元的体积加权差异低于 1% 的判据。只看实际评分的 16 个单元，20、21、22 MW 的导出帧差异峰值为 1.094%、1.057% 和 1.130%。[22 MW 局部加密](coursework/qlk_reference/deliverables/diagnostics/local_grid_22)和[独立通量复核](coursework/qlk_reference/deliverables/diagnostics/independent_flux_reviews)保留了相关限制。参考数据来自 TORAX 与 QuaLiKiz 的耦合模拟，未用实验诊断数据验证。

## 实际复现到哪一步

| 实际执行的核验 | 结果 |
| --- | --- |
| 重新选取逐点数据 | 七个功率的查询向量重算通过。近邻编号、数据分组、标签、过滤掩码和缩放量一致 |
| 中英文图稿 | 每种语言各有 14 张图。用实验数据核验 29 个数值标签及柱高或标记位置、218 组曲线和散点的 8,345 个源数据点，以及 6 个梯度中位数。另核验 9 张矢量图的来源 |
| [从原始状态生成窗口](tools/check_restarts.py) | 287 对状态与后处理记录齐全。训练与验证使用的四份状态文件与验收后的轨迹逐字节一致 |
| 固定论文权重，实际运行 TORAX | 16 步上限下的 24 个完成状态和停止时刻、128 步上限下的两轮 48 条完整预测均通过严格比较。72 条有效区间内的剖面、42 个验证候选和 256,000 个逐点输出均通过核对 |
| 从头在 Linux CPU 上重新拟合 | 逐点选中第 975 步。逐点微调后的多步相对改善仍为 1.263849%。相同 128 步上限下的 24 项中有 15 项满足原容差，9 项超差，详情见下文 |
| [同机独立训练两次](provenance/cpu/repeats.json) | 两轮重新初始化并训练，42 对候选参数的校验值、42 对验证记录、8 个模型的选取步数及参数校验值，以及梯度检查均一致 |
| [原输运系数回放](provenance/reference/transport.csv) | 14 套粗细网格共 70,881 步。22 MW 细网格另外使用 4 次补算的边界通量，所有网格的 5 个剖面量最大相对 L2 差异为 9.22 × 10⁻⁸，低于 10⁻⁷ |
| [逐帧重新转换通量](tools/check_conversion.py) | 直接采用原始状态和通量，不推进时间。7 个工况 × 41 帧 × 4 个系数 × 26 个界面的 29,848 个数值全部与归档逐值相同 |
| [固定原始通量并连续推进](provenance/reference/flux.csv) | 14 套网格中 9 套符合 10⁻⁷ 容差。20 MW 细网格的电子密度偏差最大，在 59.88 秒达到 2.65%。这项检查关闭了通量对演化状态的反馈，结果仅用于分析敏感性 |
| [逐步实时调用 QuaLiKiz](provenance/reference/live.csv) | 每套网格复算起始 7 步。14 套中 13 套与原记录逐值一致。17 MW 细网格在 0.0008 秒的电子密度相对 L2 差异为 2.28 × 10⁻⁵，超过 10⁻⁷ 容差 |
| [按原调用顺序推进粗细网格](REPRODUCING.md#paired-start) | 额外保存了 17、20 MW 前 0.002 秒的成对结果和 17 MW 的两项对照。执行 `python tools/paired_start.py --suite` 可直接核查现成文件 |
| [从原始状态重算局部通量](provenance/independent_flux/comparison.csv) | 287 帧输入的 SHA-256 全部一致。通用编译版下，222 帧通量逐值一致，224 帧通过原数值容差。最大单通道相对 L2 差异为 1.99%，出现在 22 MW 第 70 秒 |
| 独立一维模型 | 重做参考轨迹、从头训练和成对续训，30 条剖面均满足预设容差 |

**如果目标是核对论文结果，建议先运行 `frozen`。** 重新训练会引入不同的数值路径。CPU 重训时，预训练直接做多步训练的平均评分从 0.17702337 变为 0.17702377。随机初始化的单步组选中了第 80 步，原实验在没有完整候选时采用第 120 步。随机单步、多步两组的评分也发生变化。这三条路径各涉及三个测试功率。原权重和新结果分别报告，比较脚本会将超出容差的项目列出。

**如果目标是验证相同环境下能否重训出相同模型，** 可按[复现指南](REPRODUCING.md#train)各自从头运行两次，再执行 `python tools/check_training_repeat.py ../fit ../another --strict`。该命令逐项比对精确值，比论文评分采用的数值容差更严格。原云端与本地 CPU 重训在 8 个最终模型中有 7 个选中了相同的训练步数，只有未经训练的原始模型参数逐位相同。

逐个工况核对可查看[原权重结果](provenance/cpu/frozen/comparison.csv)和[重训结果](provenance/cpu/retrain/comparison.csv)。`archived_score` 是论文对应的原评分，`score` 是本次复算值，`delta_score` 是复算值减原值。先看 `evaluation` 为 `fixed` 的行，再看重新选模的 `reselected` 行。两轮 CPU 的[原权重预测](provenance/cpu/frozen/predictions.npz)和[重训预测](provenance/cpu/retrain/predictions.npz)各含 72 组连续预测和 8 组逐点预测。运行 `python tools/check_receipts.py` 可以直接从数组重算评分并核对中断时刻。

**从新预测重做论文表格。** [原权重复算](provenance/cpu/frozen/paper-tables/differences.csv)生成的 6 张表共 55 行，除了机器耗时，所有字段在论文显示精度下都相同。[重新训练](provenance/cpu/retrain/paper-tables/differences.csv)后有 68 个非计时字段发生变化，其中 28 个来自随机初始化的复测表。[逐点微调后的分段差值](provenance/cpu/retrain/paper-tables/tables/feedback_20s.csv)仍与论文一致。一个提前中断的预测可以影响多个字段。

在自己的 `--diagnostics` 实验结束后，可用 `python tools/compare_diagnostics.py ../fit` 比较附加分析。结果按项目列出原来有而本次缺失的记录、新增记录，以及同一条记录中的数值差异。固定权重和重新训练两次检查中，初始梯度均有 349/351 个窗口符合原容差。两处例外都在随机初始化的 20 MW 工况，起点分别为 74 和 76 秒。主测试和[附加诊断](REPRODUCING.md#train)分别判定。

**通量差异对评分的影响。** 在 17、21、23 MW 上分别从头推进两次至 80 秒。两次都固定模型预测及非采样步的输运系数，只改变每 2 秒采样点的通量来源。逐点微调后的多步相对改善从 1.263849% 变为 1.263907%，相差 0.000058 个百分点。这个结果只适用于这次[采样点替换检查](REPRODUCING.md#sampled)。

**参考轨迹的复现范围。** 20 MW 粗网格按原版程序连续求解 7 个内部步，结果与原始记录逐值一致。新工具为每个不同的状态单独启动 MPI 进程，连续计算和分四段恢复得到的 1,008 个剖面数值也全部相同。该检查只覆盖最初 0.00333 秒。[首次续算的通量差异及后续对照](REPRODUCING.md#resume)单独保留。14 套网格的 70,881 步已用归档系数全部回放，尚未在本机逐步重新调用 QuaLiKiz 完成全程。

**一项旧网格分析有额外限制。** 17 MW 早期计算在 72 秒后未通过验收。旧网格 68、70、72 秒的逐模型评分和文件校验值有记录，这三帧的旧剖面原件尚未取回。正式 17 MW 轨迹及所有盲测所用的状态均完整。`tools/history17.py` 提供按历史网格独立复算的方法。

## 上游依赖与归档边界

- 预训练权重来自 [QLKNN-hyper](https://gitlab.com/qualikiz-group/qlknn-hyper/-/tree/de3c1cf04a6c3e7da3a9b752eda61b5c251ec9ff)，参见 [van de Plassche 等，2020](https://doi.org/10.1063/1.5134126)。[inputs/qlknn10d](inputs/qlknn10d) 提取了运行时使用的 8 个子网及原许可。
- [TORAX 2.0.0](https://github.com/google-deepmind/torax/tree/v2.0.0) 的两份原始接口与修改版一同保存，见 [TORAX 许可](provenance/TORAX-LICENSE)。几何使用随附的 ITER hybrid CHEASE 数据。
- 耦合参考采用 [QuaLiKiz 2.8.7](https://gitlab.com/qualikiz-group/QuaLiKiz/-/tree/c4c85108fbc9a39695e29f74b179e209e6cd034d)，Python 工具版本为 `0+untagged.1.g698a30b`。仓库保留实际使用的源码、构建配置、MPI 驱动和 Linux 二进制。同一提交中的[数值库源码](upstream/qualikiz/lib/src)也已补齐，使用 [build_qualikiz.py](tools/build_qualikiz.py) 即可在本机重新编译。
- Karel Lucas van de Plassche 与 Jonathan Citrin 于 2019 年在 Zenodo 发布的 [QLKNN10D training set](https://doi.org/10.5281/zenodo.3497066)采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可，使用 QuaLiKiz 2.4.0 生成。这里保留经过近邻匹配、筛选和分组的 13,900 个样本、索引及[原始下载校验信息](coursework/data/public/DOWNLOAD_COMPLETE.json)。只有从原始 netCDF 重新读取标签时才需要另取 12,584,525,386 字节的原始数据库。
- [筛选代码](coursework/vendor/qlknn_filtering.py)来自 [QLKNN-develop](https://gitlab.com/Karel-van-de-Plassche/QLKNN-develop)，随附[项目 MIT 许可](provenance/QLKNN-develop-LICENSE)。其他第三方源码和数据各自遵循所附许可。仓库省略了运行缓存、废弃试算和逐次求解的临时文件。

## 提交修改

欢迎通过 Fork 和 Pull Request 向 `main` 提交改动。请说明修改目的和核验方法。涉及实验结果时，请保留原始记录，另附新实验使用的配置与误差。所有路径的审核人均为 [@2023011182](https://github.com/2023011182)，提交新的代码改动后需要重新审核。
