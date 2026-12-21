# STDDN Task 1

[V22 四教师、DD 与 SPDiff 补充实验](docs/TASK1_V22_EXTENSION.md) · [协议与追加分析边界](docs/V22_EXTENSION_PROTOCOL.md) · [原始证据复核](docs/REPRODUCE_V22_EXT.md) · [全部补测结果表](docs/measured_results/v22ext/)

[历史增量校正及入场检验 V18–V21](docs/TASK1_V20.md) · [等价条件和边界](docs/THEORY_V20.md) · [创新复审](docs/REVIEW_V20.md) · [测量数据](docs/measured_results/v20/)

[统一推理基线与同周期对照](docs/TASK1_V17.md) · [方法键与实验设计](docs/V17_PROTOCOL.md) · [原始计时和表格](docs/measured_results/v17/)。

新增 [跨模型验证](docs/TASK1_V16.md) · [英文图](docs/figures/en/) · [英文图注](docs/FIGURE_LEGENDS_EN.md) · [逐次测量](docs/measured_results/v16/)。

STDDN 主实验见 [V15 研究总结](docs/TASK1_V15.md)、[方法与复现](docs/REPRODUCE_V15.md)、[相近研究](docs/PRIOR_ART_V15.md) 和 [测量记录](docs/measured_results/v15/)。


This repository tracks the recovery and deepening of the STDDN on-demand inference work.

## V14 ｜ 邻居属性的联合响应与空间免刷新

[实验和复评](docs/TASK1_V14.md) · [推导与复现](docs/REPRODUCE_V14.md) · [实验方案](docs/V14_PROTOCOL.md) · [原始记录](docs/measured_results/v14/) · [对照图](docs/figures/v14_evidence.png)

在完整 Git 仓库中执行 `python scripts/verify_v14.py` 可复核。免刷新降低耗时，部分片段的误差上升，旧路径仍可用。

## V12 | 复用帧也响应当前邻域变化

[方法、闭环结果与创新复评](docs/TASK1_V12.md) · [复核与复现](docs/REPRODUCE_V12.md) · [原始记录](docs/measured_results/v12/) · [误差反馈的负结果](docs/measured_results/v13/)

[2026-12-15 创新复评、TEC-RL 跨架构实测与换机恢复](docs/TRANSFER_DEC15.md) · [独立核验](scripts/verify_tecrl.py)

## V10–V11 | 跨帧图消息复用与个体运动响应

[论文准备报告](docs/TASK1_V10.md) · [方法与伪代码](docs/METHOD_V10.md) · [实验附表](docs/TABLES_V10.md) · [相关工作](docs/RELATED_WORK.md) · [复现与审计](docs/REPRODUCE_V10.md)

Run `python scripts/verify_v10.py` in a clone with Git history. Use `python scripts/tables_v10.py` and `python scripts/plot_v10.py` to rebuild tables and figures. The study measures closed-loop inference fidelity and time, with true trajectory errors reported separately.

## V7 inference experiments

- [任务一实验报告与图表](docs/TASK1_V7.md) · [原始配对结果](docs/measured_results/v7/) · [离线核验](scripts/verify_v7.py)
- Run `python scripts/verify_v7.py` from a checkout with Git history. State-based decisions and cache midpoint compensation are opt-in. The default inference and training paths are unchanged.

## V6 training and cross-model experiments

- [任务一实验报告与图表](docs/TASK1_V6.md) · [STDDN 计时和训练记录](docs/measured_results/v6/) · [SPDiff 跨模型对照](docs/measured_results/spdiff/)
- Run `python scripts/verify_v6.py` for the offline audit. Training optimizations are opt-in via `training_reuse` (`original`, `direct`, `grid`).
- [STDDN training reproduction](scripts/reproduce_training.sh) · [STDDN time budgets](scripts/check_tradeoff.sh) · [SPDiff reproduction](scripts/reproduce_spdiff.sh)

## Previous inference candidate

The `fast` variant retains the archived risk-budget schedule and trained weights. It replays the causal simulation step, reconstructs history at refresh time, skips unused terminal EGNN coordinate outputs and short-circuits decisions already determined by cache age. The original `risk` path remains available for paired verification.

- [研究进展与实验边界](docs/DEPTH_ROUTE.md)
- [四场景结果及消融](docs/measured_results/v5/RESULTS.md)
- [复现实验](scripts/reproduce_depth.sh) and [offline evidence checks](scripts/verify_depth.py)

## Repository layout

- `archive/original_source` contains the original source snapshot used for recovery.
- `src/stddn` contains the recovered risk-budget project source.
- `src/depth_exploration` contains the earlier edge interaction-state exploration.
- `docs` contains restoration notes, experiment protocols, and measured results.
- Large datasets, checkpoints, generated caches, and logs are intentionally excluded from Git.

## Evidence rules

Every performance claim must identify the method version, dataset, checkpoint, timing boundary, warmup, seed, and output artifact. Smoke tests and compilation checks are engineering evidence only.
