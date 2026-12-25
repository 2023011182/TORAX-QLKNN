# 早期 TORAX 数值试验与逐点训练

本目录保留了正式方案形成前的 20 MW 数值试验、第一次逐点拟合以及接口校验，用来解释如何选取最终的求解和训练流程。这里的 [参考轨迹状态](results/reference_provenance.json) 是 `incomplete_quality_not_accepted`。正式实验只使用 [七个验收工况](../../coursework/qlk_reference/deliverables)。

## 核对旧记录

从仓库根目录执行以下命令，只需要 Python 和 NumPy。

```bash
python tools/check_development.py
```

脚本先核对 [63 份原始文件](SHA256SUMS)，再从 [82 条验证记录](results/B_training_history.csv) 中重新选出学习率和更新步。两次逐点训练都选择学习率 3 × 10⁻⁵、第 975 步，验证损失为 0.1398420245604695。脚本直接读取二进制数组，按原始顺序比对每份检查点中的 64 个张量，无需执行 Pickle。两次选中权重间最大的绝对差约为 4.44 × 10⁻¹⁶。第一次的 [权重](weights) 和 [最终的权重](../../coursework/qlk_experiments/weights) 分开保留。

## 回看非线性迭代在哪里停下

[文件对照表](iterations/sources.csv)把 41 个原始文件名映射到 34 个内容不同的检查点。重复保存和重用初值会产生多个同内容文件。每个检查点保留当时的四个变量、100 个残差分量和各次迭代的通道最大残差。后期的 31 个检查点还保存了 100 × 100 的矩阵。初期三个检查点没有记录目标时刻，表中相应位置留空。

程序只读取已核对过 SHA-256 的文件中的数值，不运行 Pickle 内的对象。它重建[233 行迭代记录](iterations/residuals.csv)，再从各检查点的残差向量核对末次迭代的最大绝对值、L2 范数和四项通道误差。筛选 `last=1` 可以看到 34 份记录的末次残差，其中 10 份低于 10⁻⁴。步长和目标时刻都为 0.0001 秒时，最大缩放残差为 3.84 × 10⁻⁵，与[原始诊断](results/reference_failure_diagnosis.json)一致。各次试算有重叠和重试，这里的 10 份记录不能相加为仿真时长，也不能据此认定整条轨迹收敛。

## 重新执行早期校准

在[正式实验的 Linux CPU 环境](../../REPRODUCING.md#environment)中，从仓库根目录运行下列命令。

```bash
python tools/replay_development.py ../development
```

程序使用相同的逐点训练脚本、学习率配置、训练集、验证集和 8 个子网的初值，重新选择两档学习率下的检查点。再把两个模型分别放到全部验证样本、近邻样本和阈值扫描样本上评估。后两组有交集。它们的样本数不能直接相加。

程序随后用 TORAX 和 QLKNN 重新运行 20、19 MW 基准，检查初始权重和微调权重能否推进到 80 秒。在 20 MW 的第一个 2 秒区间内，程序复算牛顿法残差、雅可比方向导数、Picard 迭代及 Anderson 加速的记录。取值与历史诊断的对照见 `../development/comparison.json`，各阶段日志保存在 `../development/logs/`。这部分使用神经网络给出的通量，不能作为 QuaLiKiz 参考求解已收敛的依据。

在这次 Linux CPU 复算中，六组验证记录的 54 个数值均通过核验，最大绝对差为 2.78 × 10⁻¹⁶。牛顿法残差为 5.68 × 10⁻⁸。Anderson 加速两次都未达到收敛要求，原实验调用 133 次，最终残差为 0.00475，复算调用 131 次，最终残差为 0.00531。可在[复算记录](../../provenance/reproduction.json)的 `preliminary_calibration` 中查看逐项结果。

## 如何读这些记录

| 目的 | 代码和证据 |
| --- | --- |
| 检查逐点数据和梯度 | [数据检查](results/POINT_DATA_READY.json)、[可训练接口](results/trainable_interface_check.json)、[梯度检查](results/interface_gradient_check.json)、[验证集误差](results/B_validation_audit.json) |
| 追溯求解器问题 | [20 MW 配置](configs/reference)、[初期收敛诊断](results/reference_failure_diagnosis.json)、[残差](results/reference_residual_diagnostic.json)、[重复求解](results/reference_full_contour_repeatability.json) |
| 检查不同积分方案的实现 | [Picard 迭代](src/reference_solver_picard.py)、[预测校正](src/reference_pc.py)、[自适应步长](src/reference_adaptive_transport.py)、[成对步长](src/reference_paired_transport.py)、[耦合推进](src/integrated_transport_step.py)、[步长检查](src/reference_refinement_audit.py) |
| 重做正式计算 | [从保存的输入和原始配置开始](../../REPRODUCING.md#reference)，[重新进行逐点微调和三对轨迹训练](../../REPRODUCING.md#train) |

旧脚本中的 `src`、`vendor` 和 `configs` 指向当时的实验根目录。共用模块在 [coursework/src](../../coursework/src)，历史脚本中保留了机器路径。这里只提供实现、数值诊断及已保存的拟合结果，不能用旧日志恢复未收敛试算时的全部中间迭代。早期路径的中断、判据及实验范围应结合原始记录解读。用主目录里的可移植入口运行正式实验。

The 20 MW development attempts did not produce the accepted reference. This archive supports inspection of the solver designs and numerical diagnostics plus a direct comparison of the two pointwise fits. For the accepted references, eight model paths and paper outputs, see the [reproduction guide](../../REPRODUCING.md).
