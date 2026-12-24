# TORAX + QLKNN

**托卡马克等离子体输运模拟中基于可微物理求解器的神经网络多步训练研究**

> **归档进度**　目前可核对预训练输入和论文表格。正式实验代码、7 条原始参考轨迹与训练后的权重尚待从云端取回。当前版本无法从头重跑论文实验。

在 ITER 电流爬升算例中，神经网络给出湍流通量，TORAX 推进温度、密度和电流。单步和多步训练都使用相同的 4 秒窗口，分别在第 2 秒、第 4 秒评分。二者的区别在于第二次推进从哪里开始。单步训练用第 2 秒的参考状态，多步训练沿用模型自己的预测。

## 先核对本地材料

在本目录运行以下命令，Python 3.10 以上即可，无须 GPU、网络或第三方包。

```sh
python tools/verify.py
```

核验包括原版 8 个子网的结构与 SHA-256、磁几何文件、实验分组、表中每种模型的测试覆盖、四次中断和复测结果、分时段误差差值。表格核对不能代替重新训练或从原始轨迹复算。

| 路径 | 用途 |
| --- | --- |
| [inputs/qlknn10d](inputs/qlknn10d) | TORAX 2.0.0 实际加载的 8 个预训练子网，共 275,464 个参数。微调后的权重需单独核对 |
| [inputs/geometry](inputs/geometry) | ITER hybrid 的 CHEASE 几何文件及随附许可 |
| [results/paper](results/paper) | 由中英文 LaTeX 表格交叉核对的 6 份 CSV，保留论文显示精度 |
| [provenance/study.json](provenance/study.json) | 论文记录的版本、样本划分与训练参数。运行时仍需原始配置 |
| [provenance/evidence.csv](provenance/evidence.csv) | 论文中 E010 至 E044 的证据位置。仅给出文件名的 3 条暂按同目录标注为 `inferred_sibling` |
| [tools](tools) | 离线核对和论文表格提取程序 |

## 对照实验

参考轨迹由 TORAX 与 QuaLiKiz 2.8.7 计算。训练集用 18、20、22 MW，验证集用 19 MW，测试集用 17、21、23 MW。各工况从 0 到 80 秒每 2 秒导出一帧，初始帧只用于初始化。三个训练工况共生成 117 个重叠窗口。每种初始化分别做单步与多步训练，使用相同批次顺序和 120 次更新。

| 训练路径 | 测试综合评分，越小越好 |
| --- | ---: |
| 预训练 | 0.219134 |
| 预训练 + 逐点 | 0.074877 |
| 预训练 + 逐点 + 单步 | 0.056725 |
| 预训练 + 逐点 + 多步 | 0.056008 |

[八组复测均值](results/paper/test_128_mean.csv)按三个测试功率等权平均。逐点微调后，多步相对单步的综合评分降低约 1.26%。[分段统计](results/paper/feedback_20s.csv)使用单步减多步的差值，表中数值乘以 10⁻³ 才是实际评分差。优势集中在前 20 秒。后 60 秒多步平均误差略高。结论只适用于这组工况和训练预算。

- [原盲测](results/paper/test_16_by_power.csv)每 2 秒最多 16 个内部步，24 次预测中 4 次中断。空白指标代表缺失。
- [随机初始化复测](results/paper/random_128_retest.csv)把内部步上限调至 128，保留原中断位置。正文均值采用 128 步上限复测。
- [19 MW 验证](results/paper/validation_19mw.csv)涵盖六条训练路径和 42 个检查点的汇总。

## 参考轨迹的精度

[七个工况的时间步核验](results/paper/reference_grid_checks.csv)区分了两个径向范围。论文以全部 25 个单元的体积加权差异小于 1% 为接受条件。仅看实际评分的 16 个单元，20、21、22 MW 的导出帧差异峰值分别达到 1.094%、1.057% 和 1.130%。不能将全域通过解释为所有局部误差都在 1% 以内。

## 从论文和归档复核

有两份论文源稿时，向提取器传入英文、中文主文件的路径，程序同时查找相邻的 `sections/`。默认只比对两份稿件及仓库中的 CSV。加 `--write` 才重建表格。

```sh
python tools/extract_paper.py path/to/english/23.tex path/to/chinese/main.tex
python tools/verify.py --archive path/to/coursework
```

第二条命令需要包含 `qlk_experiments/` 和 `qlk_reference/` 等目录的实验归档。它检查论文列出的路径及原版证据索引的哈希。数据缺失会报错。不能用早期独立输运模型的数据填补缺失的轨迹。

## 来源

- 预训练网络来自 [QLKNN-hyper](https://gitlab.com/qualikiz-group/qlknn-hyper/-/tree/de3c1cf04a6c3e7da3a9b752eda61b5c251ec9ff)，引用见 [van de Plassche 等，2020](https://doi.org/10.1063/1.5134126)。原始许可证与说明保存在权重目录。
- 磁几何来自 TORAX 2.0.0 随附的 [ITER hybrid 数据](https://github.com/google-deepmind/torax/tree/v2.0.0/torax/data/third_party/geo)，保留 PINT 的许可说明。
- 逐点微调的候选样本来自 [QLKNN10D v1.0 数据集](https://zenodo.org/records/3497066)，其生成程序使用 QuaLiKiz 2.4.0。完整公共数据集与实验实际使用的样本子集需区分。
