# TORAX + QLKNN

**托卡马克等离子体输运模拟中基于可微物理求解器的神经网络多步训练研究**

在 ITER 电流爬升模拟中，QLKNN 预测湍流通量，TORAX 推进等离子体状态。单步和多步训练使用相同的 4 秒窗口，都在第 2 秒和第 4 秒计算损失。单步训练从第 2 秒的参考状态重新出发，多步训练将自己的预测传入下一个区间。每个 2 秒区间内，物理求解器可以走多个内部步。

## 复核论文结果

在仓库根目录运行下列命令。第一条只用 Python 3.10 及以上版本的标准库，第二条还需要 NumPy。两个命令都可以离线运行，不调用 GPU、训练程序或物理求解器，也不反序列化模型文件。

```sh
python tools/verify.py
python tools/audit_experiment.py
```

- [verify.py](tools/verify.py) 核对全部归档文件的 SHA-256、原始预训练网络、磁几何、论文证据路径和表格间的关系。[仓库校验清单](provenance/coursework.sha256)记录的是从云端取回时的字节内容。
- [audit_experiment.py](tools/audit_experiment.py) 另行核对论文记录的原始证据摘要、7 组工况的程序与配置、训练输入及权重选择。它从数值数组复算时间步加密差异、逐点误差和预测剖面误差，并核验 [6 张论文表](results/paper)及 11 份原始图件。原实验的 [证据清单](coursework/qlk_experiments/checks/paper_evidence.json)和 [论文引用索引](provenance/evidence.csv)保留了各项结果的出处。
- 有中英文论文源文件时，可运行 `python tools/extract_paper.py path/to/english/23.tex path/to/chinese/main.tex`。默认比较两份原稿和仓库表格，只有加上 `--write` 才会重建 CSV。

这些核验使用已保存的结果。复算指标与从头重训是两个不同的验证环节。

## 数据和程序在哪里

| 内容 | 路径与用途 |
| --- | --- |
| 参考轨迹 | [qlk_reference/deliverables](coursework/qlk_reference/deliverables) 下的 17 至 23 MW 子目录分别保存原始 TORAX 状态、物理通量、粗细步长结果、每 2 秒导出的剖面和收敛记录。可先看 [20 MW 的 CSV](coursework/qlk_reference/deliverables/20MW/profiles_2s.csv) |
| 求解和复核 | [qlk_reference/src](coursework/qlk_reference/src) 汇集中卫和山东的求解与复核程序。[17 MW 局部检查](coursework/qlk_gridcheck17)及[最终计算](coursework/qlk_gridfinal17)单独保留，便于按原目录追溯 |
| 逐点数据 | [data](coursework/data) 包含 6,653 个训练样本、3,247 个验证样本和 4,000 个测试样本，以及筛选索引和匹配记录。[prepare_points.py](coursework/src/prepare_points.py) 记录近邻选择与分组流程 |
| 原始训练程序 | [qlk_experiments/src](coursework/qlk_experiments/src) 中的 [train_offline.py](coursework/qlk_experiments/src/train_offline.py) 逐点微调，[paired_training.py](coursework/qlk_experiments/src/paired_training.py) 执行三对训练，[heldout.py](coursework/qlk_experiments/src/heldout.py) 做原始盲测 |
| 模型与检查点 | [weights](coursework/qlk_experiments/weights) 保存预训练子网、逐点权重和三种初值。[runs](coursework/qlk_experiments/runs) 保存六条训练路径的 42 个检查点、历史记录和恢复状态。各路径实际选用的文件见 [locked_models.json](coursework/qlk_experiments/checks/locked_models.json) |
| 预测与图表 | [metrics](coursework/qlk_experiments/metrics) 保存逐帧预测和误差，[validation](coursework/qlk_experiments/validation) 保存验证及重选结果，[figures_print](coursework/qlk_experiments/figures_print) 保存论文矢量图 |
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

逐点微调后，多步训练比单步训练的综合评分低 **1.26%**。改善集中在前 20 秒，后 60 秒的平均误差略高。120 个测试帧中，多步训练在 50 帧的评分更低。详见[分段差值](results/paper/feedback_20s.csv)，其中差值定义为单步减多步，按 10⁻³ 缩放。结论限于这一组模拟工况和训练预算。

- [原盲测](results/paper/test_16_by_power.csv)每个 2 秒区间最多走 16 个内部步，24 次预测中 4 次中断。归档保留中断点、[固定权重复测](results/paper/random_128_retest.csv)和[重新选择权重后的复测](coursework/qlk_experiments/validation/reselect128_ADYL01/retest/summary.json)，三者可以分别追溯。
- [步长核验](results/paper/reference_grid_checks.csv)采用 25 个单元的体积加权差异低于 1% 的判据。只看实际评分的 16 个单元，20、21、22 MW 的导出帧差异峰值为 1.094%、1.057% 和 1.130%。[22 MW 局部加密](coursework/qlk_reference/deliverables/diagnostics/local_grid_22)和[独立通量复核](coursework/qlk_reference/deliverables/diagnostics/independent_flux_reviews)保留了相关限制。参考数据来自 TORAX 与 QuaLiKiz 的耦合模拟，未用实验诊断数据验证。

## 从已保存的输入重新开始

**请在独立的 Linux 容器和新的 Python 环境中操作。** 原版 [trainable_qlknn.py](coursework/qlk_experiments/src/trainable_qlknn.py) 导入时会修改当前环境中 TORAX 的两个模块。原训练程序还会读取已有的恢复文件，因此请在新目录中运行，保留仓库原样。原始配置固定使用 `/root/shared-nvme/coursework`，可将独立工作目录挂载在该位置。只在确认归档来源可信后加载 Pickle 或运行存档二进制文件。

原实验使用 TORAX 2.0.0、JAX 0.12.1、NumPy 2.5.5 和 Optax 0.2.9。环境清单记录了 CUDA 12 依赖和一条指向云端本地 QuaLiKiz Python 工具的安装路径。仅使用现有参考轨迹训练时，可在独立环境中执行以下步骤。以下命令从仓库根目录运行，目标目录须尚未创建。

```sh
export RUN=/root/shared-nvme/coursework
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python tools/prepare_training.py "$RUN"
grep -v '^qualikiz_tools @ file:' coursework/configs/requirements.final.lock.txt > "$RUN/requirements-training.txt"
python -m pip install -r "$RUN/requirements-training.txt"
python "$RUN/qlk_experiments/src/train_offline.py"
python "$RUN/qlk_experiments/src/paired_training.py"
```

[准备程序](tools/prepare_training.py)仅复制输入、源代码和训练协议，排除原训练输出及测试标签。完成训练后，程序核验新选出的 8 份模型记录、三对训练的更新次数、梯度报告和输入摘要，随后才将测试数据放入工作目录。

```sh
python tools/prepare_training.py "$RUN" --evaluation
python "$RUN/qlk_experiments/src/heldout.py"
python "$RUN/qlk_experiments/src/recompute_metrics.py"
```

以上流程对应原始内部步上限 16 的实验。存档中的 [128 步复测程序](coursework/qlk_experiments/src/test_cap.py)绑定了原论文模型清单的哈希。新训练若产生不同的权重或记录，需为新实验另行建立复测记录，保留原始清单。不同设备、软件版本和浮点运算顺序可能改变重训结果。

## 上游依赖与归档边界

- 预训练权重来自 [QLKNN-hyper](https://gitlab.com/qualikiz-group/qlknn-hyper/-/tree/de3c1cf04a6c3e7da3a9b752eda61b5c251ec9ff)，参见 [van de Plassche 等，2020](https://doi.org/10.1063/1.5134126)。[inputs/qlknn10d](inputs/qlknn10d) 提取了运行时使用的 8 个子网及原许可。
- [TORAX 2.0.0](https://github.com/google-deepmind/torax/tree/v2.0.0) 的两份原始接口与修改版一同保存，见 [TORAX 许可](provenance/TORAX-LICENSE)。几何使用随附的 ITER hybrid CHEASE 数据。
- 耦合参考采用 [QuaLiKiz 2.8.7](https://gitlab.com/qualikiz-group/QuaLiKiz/-/tree/c4c85108fbc9a39695e29f74b179e209e6cd034d)，Python 工具版本为 `0+untagged.1.g698a30b`。仓库保留实际使用的源码、构建配置、MPI 驱动和 Linux 二进制。全量重建请从对应上游版本取得完整依赖。原路径 `vendor/QuaLiKiz/QuaLiKiz` 指向 `bin/QuaLiKiz-gcc-release-default-mpi.exe`，重建时需在隔离环境中设置执行权限并恢复此链接。
- Karel Lucas van de Plassche 与 Jonathan Citrin 于 2019 年在 Zenodo 发布的 [QLKNN10D training set](https://doi.org/10.5281/zenodo.3497066)采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可，使用 QuaLiKiz 2.4.0 生成。这里保留经过近邻匹配、筛选和分组的 13,900 个样本、索引及[原始下载校验信息](coursework/data/public/DOWNLOAD_COMPLETE.json)。只有从头筛选样本时才需要另取 12,584,525,386 字节的原始数据库。
- [筛选代码](coursework/vendor/qlknn_filtering.py)来自 [QLKNN-develop](https://gitlab.com/Karel-van-de-Plassche/QLKNN-develop)，随附[项目 MIT 许可](provenance/QLKNN-develop-LICENSE)。其他第三方源码和数据各自遵循所附许可。仓库省略了运行缓存、废弃试算和逐次求解的临时文件。

## 提交修改

欢迎通过 Fork 和 Pull Request 向 `main` 提交改动。请说明修改目的和核验方法。涉及实验结果时，请保留原始记录，另附新实验使用的配置与误差。所有路径的审核人均为 [@2023011182](https://github.com/2023011182)，提交新的代码改动后需要重新审核。
