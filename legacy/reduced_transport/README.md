# 早期一维输运实验 · Reduced-model study

这是正式 TORAX + QLKNN 实验之前的独立研究。它以守恒形式的一维有限体积模型和解析输运闭合生成参考剖面，用小型网络研究训练窗口与初始化。这里的性能不能外推到 QuaLiKiz。正式论文数据在 [coursework](../../coursework)。

## 不训练，复核旧结果

从仓库根目录运行，仅需 NumPy。脚本逐个校验 [manifest.json](manifest.json) 中的 112 个文件，检查 7 个功率的参考状态，并从预测和体积权重复算 30 条轨迹的 RMSE。

```bash
python -X utf8 legacy/reduced_transport/verify_backup.py
```

## 重新运行早期实验

可沿用[正式实验的 Linux CPU 环境](../../REPRODUCING.md#environment)。单独建立环境时，可安装 [requirements-cpu.txt](environment/requirements-cpu.txt)。下列命令均在仓库根目录执行，使用一个尚不存在的外部目录。

```bash
python tools/reduced_study.py ../reduced
```

程序先独立运行 [20 MW 初版输运算例](src/standalone_transport.py)，再计算 17 至 23 MW 七条轨迹。它依次进行基准网络训练、逐点微调、单步和多步训练、离散误差与窗口诊断、从预训练权重直接做轨迹训练、随机初始化和配对续训。各阶段均运行保留的原始脚本。训练完成后，`../reduced/comparison.json` 列出各条轨迹的剖面最大差值和两份 RMSE。加 `--strict` 后，全部 30 条剖面都需满足 `rtol=1e-7`、`atol=1e-9`。

如果要分段执行，可用以下命令替代上面的整套运行。

```bash
python tools/reduced_study.py ../early-stages --stop reference
python tools/reduced_study.py ../early-stages --start train
```

| 目录 | 内容 |
| --- | --- |
| [standalone20](standalone20) | 最初的 20 MW 参考轨迹和收敛检查 |
| [coursework2](coursework2) | 7 条解析闭合参考轨迹及其验证 |
| [validated](coursework2/validated) | 预训练、逐点微调、逐点后单步和多步训练 |
| [A_direct_trajectory](coursework2/A_direct_trajectory) | 预训练权重直接进入单步、多步训练 |
| [random_initialization](coursework2/random_initialization) | 随机初始化对照 |
| [random_continued](coursework2/random_continued) | 相同预算继续训练和验证记录 |
| [src](src) | 仿真、训练、核验和早期报告程序 |

安装[分析和绘图依赖](../../REPRODUCING.md#environment)后，可以重新绘制 4 张早期论文插图。Linux 可使用文泉驿正黑，Windows 可使用 SimHei。指定其他字体文件时加 `--font`。

```bash
python tools/render_reduced.py --output ../early-plots
```

论文题目、正式测试结果和新版图表以[主项目](../../README.md)为准。此目录只用于复核研究过程。不要直接在存档目录内运行旧脚本，以免覆盖历史文件。
